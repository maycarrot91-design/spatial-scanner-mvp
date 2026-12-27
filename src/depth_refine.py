"""Algorithmic upgrades for casual handheld video:
1. Flying-pixel / steep depth-edge masking
2. Multi-view geometric depth consistency + freespace-violation filtering
3. Lightweight Open3D PoseGraph point-to-plane ICP pose refinement
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import open3d as o3d


def filter_depth_edges(depths: np.ndarray, grad_rel_thresh: float = 0.08) -> np.ndarray:
    """Return boolean valid mask removing steep discontinuity 'flying pixels'."""
    valid = np.isfinite(depths) & (depths > 1e-4)
    out = valid.copy()
    for i in range(depths.shape[0]):
        d = np.where(valid[i], depths[i], 0.0).astype(np.float32)
        gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        gmag = np.sqrt(gx * gx + gy * gy)
        rel = gmag / np.maximum(d, 1e-4)
        # Dilate edge mask by 1 px to cleanly sever flying-pixel ribbons across object silhouettes
        bad_edge = (rel > grad_rel_thresh).astype(np.uint8)
        bad_edge = cv2.dilate(bad_edge, np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
        out[i] &= ~bad_edge
    return out


def _select_neighbors(extrinsics: np.ndarray, k: int = 6) -> List[List[int]]:
    """Select nearest neighboring views using camera position distance and viewing direction."""
    n = extrinsics.shape[0]
    c2ws = np.array([np.linalg.inv(e) for e in extrinsics])
    centers = c2ws[:, :3, 3]
    forwards = c2ws[:, :3, 2]
    # Normalize scale by median pairwise distance
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    med_dist = max(float(np.median(dists[dists > 1e-6])), 1e-4) if np.any(dists > 1e-6) else 1.0
    ang_cos = np.clip(forwards @ forwards.T, -1.0, 1.0)
    # Lower score = closer & looking in similar direction (captures loop closures too!)
    score = (dists / med_dist) + 1.5 * (1.0 - ang_cos)
    np.fill_diagonal(score, np.inf)
    neighbors = []
    for i in range(n):
        order = np.argsort(score[i])[: min(k, max(0, n - 1))]
        neighbors.append([int(j) for j in order])
    return neighbors


def refine_scene_depths(
    scene: Dict,
    grad_rel_thresh: float = 0.08,
    k_neighbors: int = 6,
    rel_tol: float = 0.08,
    min_support: int = 1,
    max_violation_ratio: float = 0.5,
) -> Tuple[Dict, Dict]:
    """Filter flying pixels and multi-view inconsistent / freespace-violating depths."""
    t0 = time.time()
    depths = scene["depths"].copy()
    confs = scene["confs"].copy()
    exts = scene["extrinsics"]
    Ks = scene["intrinsics"]
    n, h, w = depths.shape

    edge_valid = filter_depth_edges(depths, grad_rel_thresh=grad_rel_thresh)
    raw_valid_count = int(np.sum(np.isfinite(depths) & (depths > 1e-4)))
    edge_removed = raw_valid_count - int(edge_valid.sum())

    neighbors = _select_neighbors(exts, k=k_neighbors)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    c2ws = np.array([np.linalg.inv(e) for e in exts], dtype=np.float64)
    consistency_removed = 0
    keep_masks = edge_valid.copy()

    for i in range(n):
        di = depths[i]
        m_i = edge_valid[i]
        if not np.any(m_i):
            continue
        Ki = Ks[i]
        z_i = di
        xc = (uu - Ki[0, 2]) * z_i / Ki[0, 0]
        yc = (vv - Ki[1, 2]) * z_i / Ki[1, 1]
        pts_c = np.stack([xc, yc, z_i], axis=-1)
        pts_w = pts_c @ c2ws[i, :3, :3].T + c2ws[i, :3, 3]

        support = np.zeros((h, w), dtype=np.uint8)
        checked = np.zeros((h, w), dtype=np.uint8)
        violations = np.zeros((h, w), dtype=np.uint8)

        for j in neighbors[i]:
            ej = exts[j]
            Kj = Ks[j]
            dj = depths[j]
            pts_cj = pts_w @ ej[:3, :3].T + ej[:3, 3]
            zj = pts_cj[..., 2]
            in_front = m_i & (zj > 1e-3)
            uj = np.round(Kj[0, 0] * pts_cj[..., 0] / np.maximum(zj, 1e-6) + Kj[0, 2]).astype(np.int32)
            vj = np.round(Kj[1, 1] * pts_cj[..., 1] / np.maximum(zj, 1e-6) + Kj[1, 2]).astype(np.int32)
            in_img = in_front & (uj >= 0) & (uj < w) & (vj >= 0) & (vj < h)
            if not np.any(in_img):
                continue

            u_ok = uj[in_img]
            v_ok = vj[in_img]
            d_ref = dj[v_ok, u_ok]
            z_ok = zj[in_img]
            valid_ref = np.isfinite(d_ref) & (d_ref > 1e-4)

            rel_diff = (d_ref - z_ok) / np.maximum(np.maximum(d_ref, z_ok), 1e-6)
            is_agree = valid_ref & (np.abs(rel_diff) <= rel_tol)
            # Freespace violation: neighbor clearly sees THROUGH this point (surface shouldn't exist here)
            is_viol = valid_ref & (rel_diff > rel_tol * 1.5)
            is_checked = is_agree | is_viol

            support[in_img] += is_agree.astype(np.uint8)
            violations[in_img] += is_viol.astype(np.uint8)
            checked[in_img] += is_checked.astype(np.uint8)

        # Reject if checked by >= 2 neighbors and either violated freespace often OR lacks enough support
        bad_mv = m_i & (
            ((checked >= 2) & (violations > max_violation_ratio * checked))
            | ((checked >= max(2, min_support + 1)) & (support < min_support))
        )
        consistency_removed += int(bad_mv.sum())
        keep_masks[i] &= ~bad_mv

        # Softly boost confidence for multi-view verified pixels
        confs[i] = confs[i] * (0.5 + 0.5 * np.clip(support / 3.0, 0.0, 1.0))
        depths[i] = np.where(keep_masks[i], depths[i], 0.0).astype(np.float32)

    scene["depths"] = depths
    scene["confs"] = confs
    stats = {
        "raw_valid_pixels": raw_valid_count,
        "edge_removed_pixels": edge_removed,
        "edge_removed_pct": round(100.0 * edge_removed / max(1, raw_valid_count), 2),
        "mv_removed_pixels": consistency_removed,
        "mv_removed_pct": round(100.0 * consistency_removed / max(1, raw_valid_count), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return scene, stats


def refine_poses_icp(
    scene: Dict,
    conf_percentile: float = 35.0,
    max_corr_ratio: float = 0.04,
    voxel_div: float = 100.0,
) -> Tuple[Dict, Dict]:
    """Tighten camera alignment using Open3D multi-view point-to-plane ICP + PoseGraph optimization."""
    t0 = time.time()
    depths = scene["depths"]
    confs = scene["confs"]
    exts = scene["extrinsics"]
    Ks = scene["intrinsics"]
    n, h, w = depths.shape

    # Estimate scale for ICP voxel & correspondence threshold
    valid_d = depths[np.isfinite(depths) & (depths > 1e-4)]
    med_d = float(np.median(valid_d)) if valid_d.size else 1.0
    voxel = max(1e-4, med_d / voxel_div)
    max_corr = max(voxel * 2.0, med_d * max_corr_ratio)

    # Build local camera-frame point clouds with normals
    pcds_cam: List[o3d.geometry.PointCloud] = []
    uu, vv = np.meshgrid(np.arange(0, w, 2, dtype=np.float64), np.arange(0, h, 2, dtype=np.float64))
    for i in range(n):
        d = depths[i, ::2, ::2]
        c = confs[i, ::2, ::2]
        fin = np.isfinite(c)
        thr = float(np.percentile(c[fin], conf_percentile)) if np.any(fin) else 0.0
        m = np.isfinite(d) & (d > 1e-4) & (c >= thr)
        pcd = o3d.geometry.PointCloud()
        if np.any(m):
            z = d[m].astype(np.float64)
            K = Ks[i]
            pts = np.stack([(uu[m] - K[0, 2]) * z / K[0, 0], (vv[m] - K[1, 2]) * z / K[1, 1], z], axis=-1)
            pcd.points = o3d.utility.Vector3dVector(pts)
            pcd = pcd.voxel_down_sample(voxel_size=voxel)
            if len(pcd.points) >= 50:
                pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3.5, max_nn=24))
        pcds_cam.append(pcd)

    pose_graph = o3d.pipelines.registration.PoseGraph()
    c2ws = [np.linalg.inv(e) for e in exts]
    for i in range(n):
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(c2ws[i].copy()))

    # Build odometry + nearby loop-closure edges
    neighbors = _select_neighbors(exts, k=4)
    seen_edges = set()
    edge_pairs = []
    for i in range(n - 1):
        edge_pairs.append((i, i + 1, False))
        seen_edges.add((i, i + 1))
    for i in range(n):
        for j in neighbors[i]:
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in seen_edges:
                edge_pairs.append((a, b, True))
                seen_edges.add((a, b))

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25)
    loss = o3d.pipelines.registration.TukeyLoss(k=max_corr * 0.6)
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)

    accepted_edges = 0
    connected_odom = set()
    fitness_list = []
    for src, dst, uncertain in edge_pairs:
        init_T = np.linalg.inv(c2ws[dst]) @ c2ws[src]
        if len(pcds_cam[src].points) < 100 or len(pcds_cam[dst].points) < 100:
            continue
        reg = o3d.pipelines.registration.registration_icp(
            pcds_cam[src], pcds_cam[dst], max_corr, init_T, est, criteria
        )
        # Guard against bad jumps on low-texture frames
        rot_diff = np.arccos(np.clip((np.trace(reg.transformation[:3, :3] @ init_T[:3, :3].T) - 1.0) * 0.5, -1.0, 1.0))
        trans_diff = float(np.linalg.norm(reg.transformation[:3, 3] - init_T[:3, 3]))
        if reg.fitness < (0.45 if uncertain else 0.30) or rot_diff > np.deg2rad(8.0) or trans_diff > max_corr * 3.0:
            continue
        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            pcds_cam[src], pcds_cam[dst], max_corr, reg.transformation
        )
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                src, dst, reg.transformation, info, uncertain=uncertain
            )
        )
        if not uncertain:
            connected_odom.add((src, dst))
        accepted_edges += 1
        fitness_list.append(float(reg.fitness))

    # Guarantee PoseGraph connectivity using weak initial-pose odometry priors on skipped links
    fallback_edges = 0
    weak_info = np.eye(6, dtype=np.float64) * 1.0
    for i in range(n - 1):
        if (i, i + 1) not in connected_odom:
            init_T = np.linalg.inv(c2ws[i + 1]) @ c2ws[i]
            pose_graph.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    i, i + 1, init_T, weak_info, uncertain=False
                )
            )
            fallback_edges += 1

    if accepted_edges == 0:
        return scene, {"applied": False, "accepted_edges": 0, "elapsed_sec": round(time.time() - t0, 2)}

    opt = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=max_corr,
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        opt,
    )

    new_exts = np.stack([np.linalg.inv(node.pose) for node in pose_graph.nodes], axis=0)
    shifts = [
        float(np.linalg.norm(np.linalg.inv(new_exts[i])[:3, 3] - c2ws[i][:3, 3])) for i in range(n)
    ]
    scene["extrinsics"] = new_exts
    return scene, {
        "applied": True,
        "candidate_edges": len(edge_pairs),
        "accepted_edges": accepted_edges,
        "fallback_edges": fallback_edges,
        "mean_fitness": round(float(np.mean(fitness_list)), 4),
        "median_cam_shift": round(float(np.median(shifts)), 5),
        "max_cam_shift": round(float(np.max(shifts)), 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
