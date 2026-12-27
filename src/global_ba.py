"""Global Sim(3) multi-view point-to-plane + normal bundle optimizer and Manhattan floor/wall leveling."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import torch


def unify_intrinsics_median(scene: Dict) -> Tuple[Dict, Dict]:
    """Replace noisy per-frame focal/principal point jitter with shared median K."""
    Ks = scene["intrinsics"].copy()
    med_K = np.median(Ks, axis=0)
    fx_spread = float((Ks[:, 0, 0].max() - Ks[:, 0, 0].min()) / max(med_K[0, 0], 1.0))
    fy_spread = float((Ks[:, 1, 1].max() - Ks[:, 1, 1].min()) / max(med_K[1, 1], 1.0))
    Ks[:] = med_K
    scene["intrinsics"] = Ks
    return scene, {
        "fx_med": round(float(med_K[0, 0]), 2),
        "fy_med": round(float(med_K[1, 1]), 2),
        "fx_spread_pct": round(100.0 * fx_spread, 2),
        "fy_spread_pct": round(100.0 * fy_spread, 2),
    }


def _rodrigues_batch(rot_vec: torch.Tensor) -> torch.Tensor:
    """Batch axis-angle (N, 3) -> rotation matrices (N, 3, 3)."""
    theta = torch.linalg.norm(rot_vec, dim=-1, keepdim=True)  # (N, 1)
    small = theta < 1e-6
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    k = rot_vec / safe_theta
    zero = torch.zeros_like(k[:, 0])
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    K = torch.stack(
        [
            torch.stack([zero, -kz, ky], dim=-1),
            torch.stack([kz, zero, -kx], dim=-1),
            torch.stack([-ky, kx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=rot_vec.device, dtype=rot_vec.dtype).unsqueeze(0)
    s = torch.sin(theta).unsqueeze(-1)
    c = torch.cos(theta).unsqueeze(-1)
    R = eye + s * K + (1.0 - c) * (K @ K)
    return torch.where(small.unsqueeze(-1), eye + K * theta.unsqueeze(-1), R)


def _extract_frame_clouds(
    scene: Dict,
    conf_percentile: float = 30.0,
    max_pts_per_frame: int = 1800,
    stride: int = 3,
) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """Extract confident camera-frame 3D points and unit normals per frame."""
    depths = scene["depths"]
    confs = scene["confs"]
    Ks = scene["intrinsics"]
    n, h, w = depths.shape
    valid_all = depths[np.isfinite(depths) & (depths > 1e-4)]
    med_d = float(np.median(valid_all)) if valid_all.size else 1.0
    norm_rad = max(1e-3, med_d * 0.045)

    pts_list, nrm_list = [], []
    rng = np.random.default_rng(13)
    uu, vv = np.meshgrid(np.arange(0, w, stride, dtype=np.float64), np.arange(0, h, stride, dtype=np.float64))

    for i in range(n):
        d = depths[i, ::stride, ::stride]
        c = confs[i, ::stride, ::stride]
        fin = np.isfinite(c)
        thr = float(np.percentile(c[fin], conf_percentile)) if np.any(fin) else 0.0
        m = np.isfinite(d) & (d > 1e-4) & (c >= thr)
        if m.sum() < 40:
            pts_list.append(np.zeros((0, 3), dtype=np.float32))
            nrm_list.append(np.zeros((0, 3), dtype=np.float32))
            continue

        z = d[m].astype(np.float64)
        K = Ks[i]
        pc = np.stack([(uu[m] - K[0, 2]) * z / K[0, 0], (vv[m] - K[1, 2]) * z / K[1, 1], z], axis=-1)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pc)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=norm_rad, max_nn=20))
        # Orient normals toward camera origin
        pcd.orient_normals_towards_camera_location(np.zeros(3))
        p_arr = np.asarray(pcd.points, dtype=np.float32)
        n_arr = np.asarray(pcd.normals, dtype=np.float32)
        if len(p_arr) > max_pts_per_frame:
            idx = rng.choice(len(p_arr), size=max_pts_per_frame, replace=False)
            p_arr, n_arr = p_arr[idx], n_arr[idx]
        pts_list.append(p_arr)
        nrm_list.append(n_arr)

    return pts_list, nrm_list, med_d


def _find_overlap_pairs(
    exts: np.ndarray,
    extra_pairs: Optional[List[Tuple[int, int]]] = None,
    k_neighbors: int = 4,
) -> List[Tuple[int, int]]:
    n = exts.shape[0]
    c2ws = np.array([np.linalg.inv(e) for e in exts])
    centers = c2ws[:, :3, 3]
    forwards = c2ws[:, :3, 2]
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    med = max(float(np.median(dists[dists > 1e-6])), 1e-4) if np.any(dists > 1e-6) else 1.0
    ang = np.clip(forwards @ forwards.T, -1.0, 1.0)
    score = (dists / med) + 1.8 * (1.0 - ang)
    np.fill_diagonal(score, np.inf)

    pairs = set()
    for i in range(n - 1):
        pairs.add((i, i + 1))
    for i in range(n):
        for j in np.argsort(score[i])[: min(k_neighbors, max(0, n - 1))]:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            pairs.add((a, b))
    if extra_pairs:
        for a, b in extra_pairs:
            if a != b and 0 <= a < n and 0 <= b < n:
                pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def optimize_sim3_multiview(
    scene: Dict,
    extra_pairs: Optional[List[Tuple[int, int]]] = None,
    outer_iters: int = 4,
    inner_steps: int = 25,
    lr: float = 0.012,
    conf_percentile: float = 30.0,
    max_corr_ratio: float = 0.06,
    normal_weight: float = 0.04,
    scale_reg: float = 0.15,
    anchor_indices: Optional[List[int]] = None,
    anchor_weight: float = 2.0,
    gravity_weight: float = 0.0,
) -> Tuple[Dict, Dict]:
    """Jointly refine per-frame pose (SE3) + per-frame scale (Sim3) via point-to-plane & normal BA.

    Runs on CPU PyTorch (uses zero GPU VRAM!) and pulls parallel-shifted double walls together.
    """
    t0 = time.time()
    exts = scene["extrinsics"]
    n = exts.shape[0]
    if n < 2:
        return scene, {"applied": False, "reason": "fewer than 2 frames"}

    pts_cam, nrm_cam, med_d = _extract_frame_clouds(scene, conf_percentile=conf_percentile)
    pairs = _find_overlap_pairs(exts, extra_pairs=extra_pairs, k_neighbors=5)
    max_corr = max(1e-3, med_d * max_corr_ratio)
    huber_delta = max_corr * 0.35

    c2w_init = np.array([np.linalg.inv(e) for e in exts], dtype=np.float32)
    R0 = torch.tensor(c2w_init[:, :3, :3], dtype=torch.float32)
    t0_p = torch.tensor(c2w_init[:, :3, 3], dtype=torch.float32)

    pts_t = [torch.tensor(p, dtype=torch.float32) for p in pts_cam]
    nrm_t = [torch.tensor(nr, dtype=torch.float32) for nr in nrm_cam]

    anchor_set = set(anchor_indices or [0])
    # Mask locking anchored frames (e.g., gauge frame 0 or Session 1 frames during merge)
    free_mask = torch.tensor([0.0 if i in anchor_set else 1.0 for i in range(n)], dtype=torch.float32)

    d_rot = torch.zeros((n, 3), dtype=torch.float32, requires_grad=True)
    d_trans = torch.zeros((n, 3), dtype=torch.float32, requires_grad=True)
    log_s = torch.zeros((n,), dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam([d_rot, d_trans, log_s], lr=lr)
    cos_thresh = float(np.cos(np.deg2rad(38.0)))

    def _current_world(R_cur: torch.Tensor, t_cur: torch.Tensor, s_cur: torch.Tensor):
        ws_p, ws_n = [], []
        for i in range(n):
            if pts_t[i].shape[0] == 0:
                ws_p.append(np.zeros((0, 3), dtype=np.float32))
                ws_n.append(np.zeros((0, 3), dtype=np.float32))
            else:
                pw = (pts_t[i] * s_cur[i]) @ R_cur[i].T + t_cur[i]
                nw = nrm_t[i] @ R_cur[i].T
                ws_p.append(pw.detach().numpy())
                ws_n.append(nw.detach().numpy())
        return ws_p, ws_n

    p2p_before = None
    p2p_after = None

    for out_i in range(outer_iters):
        with torch.no_grad():
            dR = _rodrigues_batch(d_rot * free_mask[:, None])
            R_cur = dR @ R0
            t_cur = t0_p + d_trans * free_mask[:, None]
            s_cur = torch.exp(torch.clamp(log_s * free_mask, -0.22, 0.22))
            ws_p, ws_n = _current_world(R_cur, t_cur, s_cur)

        # Build KD-trees once per outer round
        trees = [cKDTree(ws_p[i]) if ws_p[i].shape[0] >= 40 else None for i in range(n)]
        corr_i, corr_j, idx_i, idx_j = [], [], [], []
        init_res = []

        # Shrink correspondence radius progressively for crisp final lock
        rad = max_corr * (1.0 - 0.15 * out_i)
        for a, b in pairs:
            if trees[a] is None or trees[b] is None:
                continue
            # Bidirectional query (subsample slightly for speed)
            for src, dst in ((a, b), (b, a)):
                sp = ws_p[src][::2]
                sn = ws_n[src][::2]
                dists, nn = trees[dst].query(sp, k=1, distance_upper_bound=rad, workers=-1)
                ok = np.isfinite(dists) & (nn < ws_p[dst].shape[0])
                if ok.sum() < 15:
                    continue
                n_dot = np.abs(np.sum(sn[ok] * ws_n[dst][nn[ok]], axis=1))
                ok_idx = np.where(ok)[0][n_dot >= cos_thresh]
                if ok_idx.size < 12:
                    continue
                if ok_idx.size > 220:
                    step = max(1, ok_idx.size // 220)
                    ok_idx = ok_idx[::step]
                si = ok_idx * 2
                di = nn[ok_idx]
                corr_i.append(np.full(si.shape, src, dtype=np.int64))
                corr_j.append(np.full(si.shape, dst, dtype=np.int64))
                idx_i.append(si.astype(np.int64))
                idx_j.append(di.astype(np.int64))
                r_p2p = np.abs(np.sum((ws_p[src][si] - ws_p[dst][di]) * ws_n[dst][di], axis=1))
                init_res.append(r_p2p)

        if not corr_i:
            break

        c_i_all = np.concatenate(corr_i)
        c_j_all = np.concatenate(corr_j)
        i_pts = torch.tensor(np.concatenate([pts_cam[int(ci[0])][ii] for ci, ii in zip(corr_i, idx_i)]), dtype=torch.float32)
        i_nrm = torch.tensor(np.concatenate([nrm_cam[int(ci[0])][ii] for ci, ii in zip(corr_i, idx_i)]), dtype=torch.float32)
        j_pts = torch.tensor(np.concatenate([pts_cam[int(cj[0])][jj] for cj, jj in zip(corr_j, idx_j)]), dtype=torch.float32)
        j_nrm = torch.tensor(np.concatenate([nrm_cam[int(cj[0])][jj] for cj, jj in zip(corr_j, idx_j)]), dtype=torch.float32)
        ti = torch.tensor(c_i_all, dtype=torch.long)
        tj = torch.tensor(c_j_all, dtype=torch.long)

        if p2p_before is None and init_res:
            p2p_before = float(np.median(np.concatenate(init_res)))

        for _ in range(inner_steps):
            opt.zero_grad()
            dR = _rodrigues_batch(d_rot * free_mask[:, None])
            R_all = dR @ R0
            t_all = t0_p + d_trans * free_mask[:, None]
            ls_all = torch.clamp(log_s * free_mask, -0.22, 0.22)
            s_all = torch.exp(ls_all)

            pi_w = torch.einsum("mij,mj->mi", R_all[ti], i_pts * s_all[ti, None]) + t_all[ti]
            pj_w = torch.einsum("mij,mj->mi", R_all[tj], j_pts * s_all[tj, None]) + t_all[tj]
            ni_w = torch.einsum("mij,mj->mi", R_all[ti], i_nrm)
            nj_w = torch.einsum("mij,mj->mi", R_all[tj], j_nrm)

            diff = pi_w - pj_w
            p2p = torch.sum(diff * nj_w, dim=-1)
            # Symmetric Huber point-to-plane loss
            abs_p = torch.abs(p2p)
            huber = torch.where(abs_p <= huber_delta, 0.5 * p2p * p2p, huber_delta * (abs_p - 0.5 * huber_delta))
            loss_p2p = torch.mean(huber)

            loss_nrm = torch.mean(1.0 - torch.abs(torch.sum(ni_w * nj_w, dim=-1)))
            loss_s_reg = torch.mean(ls_all * ls_all)
            if n > 2:
                loss_s_smooth = torch.mean((ls_all[1:] - ls_all[:-1]) ** 2)
            else:
                loss_s_smooth = 0.0
            # Keep anchored frames rigid
            loss_anchor = torch.tensor(0.0)
            if anchor_indices:
                a_idx = torch.tensor(anchor_indices, dtype=torch.long)
                loss_anchor = torch.mean(ls_all[a_idx] ** 2) * anchor_weight

            # Optional horizon / gravity prior (keeps long multi-room walks from drooping in pitch/roll)
            loss_grav = torch.tensor(0.0)
            if gravity_weight > 0.0:
                cam_ups = -R_all[:, :, 1]  # OpenCV -Y is camera up
                up_target = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
                loss_grav = torch.mean((cam_ups[:, 1] - up_target[1]) ** 2) * (gravity_weight * med_d * med_d)

            loss = (
                loss_p2p
                + (normal_weight * med_d * med_d) * loss_nrm
                + (scale_reg * med_d * med_d) * (loss_s_reg + 2.0 * loss_s_smooth)
                + loss_anchor
                + loss_grav
            )
            loss.backward()
            opt.step()

    with torch.no_grad():
        dR = _rodrigues_batch(d_rot * free_mask[:, None])
        R_fin = (dR @ R0).numpy().astype(np.float64)
        t_fin = (t0_p + d_trans * free_mask[:, None]).numpy().astype(np.float64)
        s_fin = torch.exp(torch.clamp(log_s * free_mask, -0.22, 0.22)).numpy().astype(np.float64)

        # Final residual check
        new_depths = scene["depths"].copy()
        new_exts = np.empty_like(exts, dtype=np.float64)
        for i in range(n):
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = R_fin[i]
            c2w[:3, 3] = t_fin[i]
            new_exts[i] = np.linalg.inv(c2w)
            new_depths[i] = (new_depths[i] * float(s_fin[i])).astype(np.float32)

        # Measure after-residual on last correspondence batch
        ws_p_after, ws_n_after = _current_world(
            torch.tensor(R_fin, dtype=torch.float32),
            torch.tensor(t_fin, dtype=torch.float32),
            torch.tensor(s_fin, dtype=torch.float32),
        )
        res_after = []
        for a, b in pairs[: min(len(pairs), 40)]:
            if ws_p_after[a].shape[0] < 40 or ws_p_after[b].shape[0] < 40:
                continue
            tr = cKDTree(ws_p_after[b])
            d_nn, nn = tr.query(ws_p_after[a][::4], k=1, distance_upper_bound=max_corr)
            ok = np.isfinite(d_nn) & (nn < ws_p_after[b].shape[0])
            if np.any(ok):
                rp = np.abs(np.sum((ws_p_after[a][::4][ok] - ws_p_after[b][nn[ok]]) * ws_n_after[b][nn[ok]], axis=1))
                res_after.append(rp)
        if res_after:
            p2p_after = float(np.median(np.concatenate(res_after)))

    shifts = [float(np.linalg.norm(t_fin[i] - c2w_init[i, :3, 3])) for i in range(n)]
    scene["depths"] = new_depths
    scene["extrinsics"] = new_exts
    stats = {
        "applied": True,
        "num_pairs": len(pairs),
        "p2p_median_before": round(p2p_before, 5) if p2p_before is not None else None,
        "p2p_median_after": round(p2p_after, 5) if p2p_after is not None else None,
        "scale_min": round(float(s_fin.min()), 4),
        "scale_max": round(float(s_fin.max()), 4),
        "median_cam_shift": round(float(np.median(shifts)), 5),
        "max_cam_shift": round(float(np.max(shifts)), 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return scene, stats


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-9:
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis) + 1e-12
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def level_to_floor_and_manhattan(scene: Dict, conf_percentile: float = 30.0) -> Tuple[Dict, Dict]:
    """Level world so RANSAC floor normal == +Y and dominant wall aligns with world X/Z axes."""
    depths = scene["depths"]
    confs = scene["confs"]
    exts = scene["extrinsics"]
    Ks = scene["intrinsics"]
    n, h, w = depths.shape

    # Collect coarse world cloud + approximate camera up
    pts_all = []
    cam_ups = []
    cam_centers = []
    for i in range(n):
        c2w = np.linalg.inv(exts[i])
        cam_ups.append(-c2w[:3, 1])
        cam_centers.append(c2w[:3, 3])
        d = depths[i, ::8, ::8]
        c = confs[i, ::8, ::8]
        fin = np.isfinite(c)
        thr = float(np.percentile(c[fin], conf_percentile)) if np.any(fin) else 0.0
        m = np.isfinite(d) & (d > 1e-4) & (c >= thr)
        if not np.any(m):
            continue
        ys, xs = np.mgrid[0:h:8, 0:w:8]
        z = d[m].astype(np.float64)
        K = Ks[i]
        pc = np.stack([(xs[m] - K[0, 2]) * z / K[0, 0], (ys[m] - K[1, 2]) * z / K[1, 1], z], axis=-1)
        pts_all.append(pc @ c2w[:3, :3].T + c2w[:3, 3])

    if not pts_all:
        return scene, {"applied": False}

    pts = np.concatenate(pts_all, axis=0)
    avg_up = np.mean(cam_ups, axis=0)
    avg_up /= np.linalg.norm(avg_up) + 1e-12
    cam_center = np.mean(cam_centers, axis=0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    diag = float(np.linalg.norm(np.percentile(pts, 98, axis=0) - np.percentile(pts, 2, axis=0)))
    dist_thr = max(1e-3, diag * 0.012)

    # Extract top planes to locate floor (aligned with avg_up) and dominant vertical wall
    rem = pcd.voxel_down_sample(voxel_size=max(1e-3, diag / 150.0))
    planes = []
    for _ in range(7):
        if len(rem.points) < 300:
            break
        pl, inliers = rem.segment_plane(distance_threshold=dist_thr, ransac_n=3, num_iterations=800)
        if len(inliers) < 250:
            break
        nrm = np.array(pl[:3], dtype=np.float64)
        nrm /= np.linalg.norm(nrm) + 1e-12
        in_pts = np.asarray(rem.points)[inliers]
        planes.append((len(inliers), nrm, in_pts.mean(axis=0)))
        rem = rem.select_by_index(inliers, invert=True)

    # Pick floor plane: closest normal to ±avg_up AND located below camera center
    floor_nrm = avg_up.copy()
    floor_found = False
    best_floor_score = -1.0
    for cnt, nrm, center in planes:
        if np.dot(nrm, avg_up) < 0:
            nrm = -nrm
        up_cos = float(np.dot(nrm, avg_up))
        is_below = float(np.dot(center - cam_center, avg_up)) < 0.0
        if up_cos > 0.85 and is_below:
            score = cnt * up_cos
            if score > best_floor_score:
                best_floor_score = score
                floor_nrm = nrm
                floor_found = True

    R_level = _rot_between(floor_nrm, np.array([0.0, 1.0, 0.0], dtype=np.float64))

    # Yaw-align dominant vertical wall normal to +X or +Z for clean axis-aligned room
    wall_yaw = 0.0
    wall_angles = []
    vert_normals = []
    for cnt, nrm, _ in planes:
        nl = R_level @ nrm
        if abs(nl[1]) < 0.25:
            h_n = np.array([nl[0], nl[2]], dtype=np.float64)
            h_n /= np.linalg.norm(h_n) + 1e-12
            vert_normals.append((cnt, h_n))

    if vert_normals:
        vert_normals.sort(key=lambda x: x[0], reverse=True)
        dom = vert_normals[0][1]
        ang = float(np.arctan2(dom[1], dom[0]))
        # Snap to nearest 90-degree axis
        target = round(ang / (np.pi / 2.0)) * (np.pi / 2.0)
        wall_yaw = target - ang
        for cnt, hn in vert_normals[1:]:
            d_ang = float(np.rad2deg(np.arccos(np.clip(abs(np.dot(dom, hn)), -1.0, 1.0))))
            wall_angles.append({"pts": int(cnt), "angle_to_dom_wall_deg": round(d_ang, 2)})

    cy, sy = np.cos(wall_yaw), np.sin(wall_yaw)
    R_yaw = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    R_total = R_yaw @ R_level

    new_exts = np.empty_like(exts, dtype=np.float64)
    for i in range(n):
        c2w = np.linalg.inv(exts[i])
        c2w_new = np.eye(4, dtype=np.float64)
        c2w_new[:3, :3] = R_total @ c2w[:3, :3]
        c2w_new[:3, 3] = R_total @ (c2w[:3, 3] - cam_center)
        new_exts[i] = np.linalg.inv(c2w_new)

    scene["extrinsics"] = new_exts
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(floor_nrm, avg_up), -1.0, 1.0))))
    return scene, {
        "applied": True,
        "floor_plane_found": floor_found,
        "floor_tilt_corrected_deg": round(tilt_deg, 2),
        "manhattan_yaw_deg": round(float(np.rad2deg(wall_yaw)), 2),
        "wall_angles": wall_angles[:4],
    }
