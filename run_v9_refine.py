#!/usr/bin/env python3
"""v9 Phase-2 Global Refinement Pipeline for ARCore Live Sessions.

1. Gravity-upright image & pose rectification (fixes 90-degree sideways Android sensor frames)
2. Self-calibrating PyCOLMAP global SfM + DA3-Large doorway bridging
3. ARCore local-step metric scale locking (keeps true centimeters while discarding long-range drift/jumps)
4. Pose-conditioned DA3-Large (window=12, overlap=3) + COLMAP 3D sparse-depth scale locking
5. Metric global TSDF re-fusion + 2K exposure-equalized UV texture bake
6. Side-by-side BEFORE (live) vs AFTER (v9) diagnostic comparison render
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch

from run_v8_hybrid import filter_depths_gentle_for_complete_rooms, render_dollhouse_verification
from src.fuse_mesh import fuse_scene_to_mesh
from src.sfm_da3_pipeline import (
    _load_da3_model,
    level_sparse_to_apartment_floor,
    predict_pose_conditioned_depths,
    run_calibrated_sfm_and_bridge,
)
from src.texture_bake import bake_uv_texture


def rectify_live_session(session_dir: Path, out_dir: Path) -> Tuple[Dict, Dict[str, np.ndarray], Dict]:
    """Rotate sideways sensor frames upright against ARCore world +Y and write manifest.json."""
    cams_path = session_dir / "mesh" / "cameras.json"
    cam_data = json.loads(cams_path.read_text(encoding="utf-8"))
    frames = cam_data["frames"]
    if not frames:
        raise RuntimeError(f"No frames in {cams_path}")

    c2ws = [np.asarray(f["c2w"], dtype=np.float64) for f in frames]
    med_x_y = float(np.median([c[1, 0] for c in c2ws]))  # cam +X dot world +Y
    med_y_y = float(np.median([c[1, 1] for c in c2ws]))  # cam +Y dot world +Y

    if med_x_y < -0.5:
        rot_deg = 90
        cv_rot = cv2.ROTATE_90_CLOCKWISE
        R_rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    elif med_x_y > 0.5:
        rot_deg = 270
        cv_rot = cv2.ROTATE_90_COUNTERCLOCKWISE
        R_rot = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    elif med_y_y > 0.5:
        rot_deg = 180
        cv_rot = cv2.ROTATE_180
        R_rot = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        rot_deg = 0
        cv_rot = None
        R_rot = np.eye(3, dtype=np.float64)

    R_rot_4 = np.eye(4, dtype=np.float64)
    R_rot_4[:3, :3] = R_rot.T

    rgb_dir = out_dir / "keyframes" / "rgb"
    hr_dir = out_dir / "keyframes" / "highres"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    hr_dir.mkdir(parents=True, exist_ok=True)

    t0_ts = float(frames[0].get("timestamp", 0.0))
    records: List[Dict] = []
    arcore_rect_c2w: Dict[str, np.ndarray] = {}

    for i, f in enumerate(frames):
        src = Path(f["rgb_path"])
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read frame: {src}")
        img_out = cv2.rotate(img, cv_rot) if cv_rot is not None else img
        h_out, w_out = img_out.shape[:2]

        name = f"v00_{i:04d}.jpg"
        dst_rgb = rgb_dir / name
        dst_hr = hr_dir / name
        cv2.imwrite(str(dst_rgb), img_out, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if dst_hr.exists() or dst_hr.is_symlink():
            dst_hr.unlink()
        try:
            dst_hr.symlink_to(dst_rgb.resolve())
        except Exception:
            shutil.copy2(dst_rgb, dst_hr)

        c2w_new = c2ws[i] @ R_rot_4
        arcore_rect_c2w[name] = c2w_new
        ts_rel = float(f.get("timestamp", i * 0.3)) - t0_ts
        records.append(
            {
                "index": i,
                "name": name,
                "video_index": 0,
                "video_name": session_dir.name,
                "video_frame": int(f.get("index", i)),
                "timestamp_sec": round(ts_rel, 3),
                "path": str(dst_rgb.resolve()),
                "highres_path": str(dst_hr.resolve()),
                "width": int(w_out),
                "height": int(h_out),
                "orig_width": int(w_out),
                "orig_height": int(h_out),
            }
        )

    rect_info = {
        "rotation_cw_deg": rot_deg,
        "med_cam_x_world_y": round(med_x_y, 3),
        "med_cam_y_world_y": round(med_y_y, 3),
        "output_res": [records[0]["width"], records[0]["height"]],
    }
    manifest = {
        "source_session": str(session_dir.resolve()),
        "source_type": "arcore_live_session",
        "num_keyframes": len(records),
        "rectification": rect_info,
        "frames": records,
    }
    (out_dir / "keyframes" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[1/6] Rectified {len(records)} frames: {rect_info}")
    return manifest, arcore_rect_c2w, rect_info


def lock_metric_scale_from_arcore_steps(
    manifest: Dict,
    leveled_c2w: Dict[str, np.ndarray],
    global_uvz: Dict[str, np.ndarray],
    global_pts3d: np.ndarray,
    arcore_c2w: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict]:
    """Scale SfM scene to true meters using median ratio of clean local ARCore translation steps."""
    names = [r["name"] for r in manifest["frames"] if r["name"] in leveled_c2w and r["name"] in arcore_c2w]
    ratios = []
    for i in range(len(names) - 1):
        n0, n1 = names[i], names[i + 1]
        d_ar = float(np.linalg.norm(arcore_c2w[n1][:3, 3] - arcore_c2w[n0][:3, 3]))
        d_sfm = float(np.linalg.norm(leveled_c2w[n1][:3, 3] - leveled_c2w[n0][:3, 3]))
        if 0.06 <= d_ar <= 0.45 and d_sfm > 1e-4:
            ratios.append(d_ar / d_sfm)

    if len(ratios) >= 5:
        s_metric = float(np.median(ratios))
        iqr = float(np.percentile(ratios, 75) - np.percentile(ratios, 25))
    else:
        s_metric = 1.0
        iqr = 0.0

    scaled_c2w: Dict[str, np.ndarray] = {}
    for nm, c in leveled_c2w.items():
        cn = c.copy()
        cn[:3, 3] = cn[:3, 3] * s_metric
        scaled_c2w[nm] = cn

    scaled_uvz: Dict[str, np.ndarray] = {}
    for nm, uvz in global_uvz.items():
        if uvz is not None and len(uvz):
            u = uvz.copy()
            u[:, 2] *= s_metric
            scaled_uvz[nm] = u
        else:
            scaled_uvz[nm] = uvz

    scaled_pts = global_pts3d * s_metric
    info = {
        "metric_scale": round(s_metric, 5),
        "clean_step_pairs": len(ratios),
        "step_ratio_iqr": round(iqr, 4),
    }
    print(f"[ScaleLock] ARCore local-step metric scale: {info}")
    return scaled_c2w, scaled_uvz, scaled_pts, info


def level_sfm_with_arcore_gravity(
    global_c2w: Dict[str, np.ndarray],
    global_pts3d: np.ndarray,
    arcore_rect_c2w: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Align SfM global frame to ARCore IMU gravity (+Y up) via trimmed SO(3) Procrustes."""
    shared = sorted(set(global_c2w) & set(arcore_rect_c2w))
    if len(shared) < 5:
        print("[Level-v9] <5 shared ARCore poses; falling back to RANSAC floor leveling")
        return level_sparse_to_apartment_floor(global_c2w, global_pts3d)

    def _fit_rot(names_sub: List[str]) -> np.ndarray:
        M = np.zeros((3, 3), dtype=np.float64)
        for nm in names_sub:
            M += arcore_rect_c2w[nm][:3, :3] @ global_c2w[nm][:3, :3].T
        U, _, Vt = np.linalg.svd(M)
        D = np.eye(3, dtype=np.float64)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            D[2, 2] = -1.0
        return U @ D @ Vt

    R0 = _fit_rot(shared)
    errs = []
    for nm in shared:
        R_res = (R0 @ global_c2w[nm][:3, :3]).T @ arcore_rect_c2w[nm][:3, :3]
        ang = float(np.rad2deg(np.arccos(np.clip((np.trace(R_res) - 1.0) * 0.5, -1.0, 1.0))))
        errs.append((ang, nm))
    errs.sort()
    keep_n = max(5, int(round(0.8 * len(errs))))
    kept = [nm for _, nm in errs[:keep_n]]
    R_grav = _fit_rot(kept)

    # Verify post-alignment median residual against ARCore IMU orientation
    med_err = float(np.median([a for a, _ in errs[:keep_n]]))
    pts_rot = global_pts3d @ R_grav.T if len(global_pts3d) else global_pts3d
    centers_rot = np.array([R_grav @ global_c2w[nm][:3, 3] for nm in shared])
    floor_y = float(np.percentile(pts_rot[:, 1], 3)) if len(pts_rot) else float(centers_rot[:, 1].min() - 1.3)
    cx = float(np.median(centers_rot[:, 0]))
    cz = float(np.median(centers_rot[:, 2]))
    shift = np.array([cx, floor_y, cz], dtype=np.float64)

    leveled_c2w: Dict[str, np.ndarray] = {}
    for nm, c in global_c2w.items():
        cn = np.eye(4, dtype=np.float64)
        cn[:3, :3] = R_grav @ c[:3, :3]
        cn[:3, 3] = (R_grav @ c[:3, 3]) - shift
        leveled_c2w[nm] = cn

    pts_out = pts_rot - shift if len(pts_rot) else pts_rot
    info = {
        "mode": "arcore_imu_gravity",
        "shared_frames": len(shared),
        "trimmed_inliers": keep_n,
        "median_rot_resid_deg": round(med_err, 2),
    }
    print(f"[Level-v9] {info}")
    return leveled_c2w, pts_out, info


def render_before_after_comparison(
    live_session_dir: Path,
    v9_dir: Path,
    v9_meta: Dict,
    out_png: Path,
) -> None:
    """Plot 2x2 side-by-side BEFORE (live real-time) vs AFTER (v9 refined) comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _load(d: Path):
        pcd = o3d.io.read_point_cloud(str(d / "mesh" / "pointcloud.ply"))
        pts = np.asarray(pcd.points)
        cols = np.asarray(pcd.colors) if pcd.has_colors() else np.full_like(pts, 0.7)
        cams = json.loads((d / "mesh" / "cameras.json").read_text(encoding="utf-8"))["frames"]
        centers = np.array([np.asarray(f["c2w"], dtype=np.float64)[:3, 3] for f in cams])
        return pts, cols, centers

    pts_b, cols_b, cen_b = _load(live_session_dir)
    pts_a, cols_a, cen_a = _load(v9_dir)

    y_span_b = float(np.percentile(pts_b[:, 1], 99) - np.percentile(pts_b[:, 1], 1))
    y_span_a = float(np.percentile(pts_a[:, 1], 99) - np.percentile(pts_a[:, 1], 1))
    y_full_b = float(pts_b[:, 1].max() - pts_b[:, 1].min())
    y_full_a = float(pts_a[:, 1].max() - pts_a[:, 1].min())

    sb = max(1, len(pts_b) // 85000)
    sa = max(1, len(pts_a) // 85000)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), dpi=135)

    # Row 1: Top-down XZ
    axes[0, 0].scatter(pts_b[::sb, 0], pts_b[::sb, 2], c=cols_b[::sb], s=0.45, alpha=0.65)
    axes[0, 0].plot(cen_b[:, 0], cen_b[:, 2], "r-", lw=1.2, label=f"Live traj ({len(cen_b)}f)")
    axes[0, 0].set_aspect("equal", adjustable="datalim")
    axes[0, 0].set_title(f"BEFORE (Live ARCore + win=4)\nTop-Down XZ | {len(cen_b)}f | height span={y_full_b:.2f}m (p1-99={y_span_b:.2f}m)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.25)

    iqr = v9_meta.get("sparse_scale_iqr", 0.0)
    m_tag = str(v9_meta.get("model_name", "da3")).split("/")[-1]
    w_tag = v9_meta.get("window_size", 8)
    axes[0, 1].scatter(pts_a[::sa, 0], pts_a[::sa, 2], c=cols_a[::sa], s=0.45, alpha=0.65)
    axes[0, 1].plot(cen_a[:, 0], cen_a[:, 2], "r-", lw=1.2, label=f"v9 traj ({len(cen_a)}f)")
    axes[0, 1].set_aspect("equal", adjustable="datalim")
    axes[0, 1].set_title(f"AFTER (v9 Upright + BA + ARCore Gravity + {m_tag} win={w_tag})\nTop-Down XZ | {len(cen_a)}f | scale IQR={iqr:.4f}")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.25)

    # Row 2: Side elevation XY
    axes[1, 0].scatter(pts_b[::sb, 0], pts_b[::sb, 1], c=cols_b[::sb], s=0.45, alpha=0.65)
    axes[1, 0].plot(cen_b[:, 0], cen_b[:, 1], "r-", lw=1.2)
    axes[1, 0].set_aspect("equal", adjustable="datalim")
    axes[1, 0].set_title(f"BEFORE Side View (X-Y, stacked ghost floors = {y_full_b:.2f}m)")
    axes[1, 0].grid(True, alpha=0.25)

    axes[1, 1].scatter(pts_a[::sa, 0], pts_a[::sa, 1], c=cols_a[::sa], s=0.45, alpha=0.65)
    axes[1, 1].plot(cen_a[:, 0], cen_a[:, 1], "r-", lw=1.2)
    axes[1, 1].set_aspect("equal", adjustable="datalim")
    axes[1, 1].set_title(f"AFTER Side View (X-Y, coherent height = {y_full_a:.2f}m, p1-99={y_span_a:.2f}m)")
    axes[1, 1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(str(out_png))
    plt.close(fig)
    print(f"[Compare] Saved before/after figure: {out_png}")


def load_and_bridge_sfm_without_false_spike_drop(
    manifest: Dict,
    out_dir: Path,
    da3_model,
    device: torch.device,
    process_res: int = 448,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict]:
    """Load calibrated PyCOLMAP pass2 submodels without false stationary-to-walking spike drops.

    Merges overlapping submodels via robust Sim(3) on shared cameras, then bridges
    separated rooms across doorway gaps with anchored DA3 windows.
    """
    import pycolmap
    from src.geometry_backends import robust_umeyama_sim3
    from src.sfm_da3_pipeline import _align_window_to_anchors

    records = manifest["frames"]
    sp2 = out_dir / "colmap" / "pass2"
    submodels = sorted(
        [pycolmap.Reconstruction(str(d)) for d in sp2.iterdir() if d.is_dir()],
        key=lambda r: r.num_reg_images(),
        reverse=True,
    )
    submodels = [r for r in submodels if r.num_reg_images() >= 10 and r.compute_mean_reprojection_error() < 1.2]
    if not submodels:
        raise RuntimeError(f"No valid PyCOLMAP pass2 submodels in {sp2}")

    def _extract_raw(rec):
        cam = next(iter(rec.cameras.values()))
        fx = fy = float(cam.params[0])
        cx, cy = float(cam.params[1]), float(cam.params[2])
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        c2w_d: Dict[str, np.ndarray] = {}
        uvz_d: Dict[str, np.ndarray] = {}
        for im in rec.images.values():
            cfw = im.cam_from_world()
            R = cfw.rotation.matrix()
            t = cfw.translation
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :3] = R
            w2c[:3, 3] = t
            c2w_d[im.name] = np.linalg.inv(w2c)
            uvz = []
            for p2 in im.points2D:
                if p2.has_point3D():
                    p3 = rec.points3D[p2.point3D_id]
                    if p3.error < 2.2:
                        zc = float((R @ p3.xyz + t)[2])
                        if zc > 0.05:
                            uvz.append((p2.xy[0] / cam.width, p2.xy[1] / cam.height, zc))
            uvz_d[im.name] = np.array(uvz, dtype=np.float64) if uvz else np.zeros((0, 3), dtype=np.float64)
        pts = np.array([pt.xyz for pt in rec.points3D.values() if pt.error < 2.0], dtype=np.float64)
        return c2w_d, uvz_d, K, pts

    # Merge largest overlapping cluster first (e.g., sm1 + sm2 sharing 20 cameras!)
    extracted = [_extract_raw(r) for r in submodels]
    K_sfm = extracted[0][2]
    print(f"[SfM-v9] Loaded {len(extracted)} clean submodel(s): {[len(e[0]) for e in extracted]}")

    global_c2w, global_uvz, _, global_pts = extracted[0]
    remaining = list(range(1, len(extracted)))
    bridge_logs = []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    while remaining:
        progressed = False
        # First pass: try shared-camera Sim(3) merges
        for idx_pos, sm_i in enumerate(list(remaining)):
            sm_c2w, sm_uvz, _, sm_pts = extracted[sm_i]
            shared = sorted(set(global_c2w) & set(sm_c2w))
            if len(shared) >= 5:
                c_src = np.array([sm_c2w[n][:3, 3] for n in shared])
                c_dst = np.array([global_c2w[n][:3, 3] for n in shared])
                s_m, R_m, t_m, _ = robust_umeyama_sim3(c_src, c_dst)
                med_err = float(np.median(np.linalg.norm(s_m * (c_src @ R_m.T) + t_m - c_dst, axis=1)))
                extent = max(float(np.linalg.norm(np.ptp(c_dst, axis=0))), 1e-3)
                if med_err / extent < 0.05:
                    for nm, c in sm_c2w.items():
                        if nm in global_c2w:
                            continue
                        cn = np.eye(4, dtype=np.float64)
                        cn[:3, :3] = R_m @ c[:3, :3]
                        cn[:3, 3] = s_m * (R_m @ c[:3, 3]) + t_m
                        global_c2w[nm] = cn
                        u = sm_uvz.get(nm)
                        if u is not None and len(u):
                            us = u.copy(); us[:, 2] *= s_m
                            global_uvz[nm] = us
                    if len(sm_pts):
                        global_pts = np.concatenate([global_pts, s_m * (sm_pts @ R_m.T) + t_m], axis=0)
                    bridge_logs.append({"sm": sm_i, "mode": "shared_cams", "shared": len(shared), "rel_err": round(med_err / extent, 4)})
                    print(f"  [merge] submodel {sm_i} merged via {len(shared)} shared cameras (rel_err={med_err/extent:.4f})")
                    remaining.remove(sm_i)
                    progressed = True
                    break
        if progressed:
            continue

        # Second pass: DA3 doorway bridge between nearest temporal boundary of global & remaining
        best = None
        for sm_i in remaining:
            sm_c2w, sm_uvz, _, sm_pts = extracted[sm_i]
            for ra in records:
                if ra["name"] not in sm_c2w:
                    continue
                for rb in records:
                    if rb["name"] not in global_c2w:
                        continue
                    dt = abs(ra["timestamp_sec"] - rb["timestamp_sec"])
                    if dt <= 4.5:
                        if best is None or dt < best[0]:
                            best = (dt, 0.5 * (ra["timestamp_sec"] + rb["timestamp_sec"]), sm_i)
        if best is None:
            print("  [bridge] no temporal boundary found for remaining submodels:", remaining)
            break

        dt, t_mid, sm_i = best
        sm_c2w, sm_uvz, _, sm_pts = extracted[sm_i]
        vid_sm = sorted([r for r in records if r["name"] in sm_c2w and abs(r["timestamp_sec"] - t_mid) <= 4.5], key=lambda r: abs(r["timestamp_sec"] - t_mid))[:4]
        vid_gl = sorted([r for r in records if r["name"] in global_c2w and abs(r["timestamp_sec"] - t_mid) <= 4.5], key=lambda r: abs(r["timestamp_sec"] - t_mid))[:4]
        t_lo = min(r["timestamp_sec"] for r in vid_sm + vid_gl)
        t_hi = max(r["timestamp_sec"] for r in vid_sm + vid_gl)
        chosen = {r["name"] for r in vid_sm + vid_gl}
        mid_gap = [r for r in records if t_lo < r["timestamp_sec"] < t_hi and r["name"] not in chosen][:4]
        b_recs = sorted(vid_sm + vid_gl + mid_gap, key=lambda r: r["timestamp_sec"])

        with torch.inference_mode():
            with torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else torch.no_grad():
                b_pred = da3_model.inference([r["path"] for r in b_recs], process_res=process_res)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        sm_slots = [i for i, r in enumerate(b_recs) if r["name"] in {x["name"] for x in vid_sm}]
        gl_slots = [i for i, r in enumerate(b_recs) if r["name"] in {x["name"] for x in vid_gl}]
        s0, R0, t0_b, info0 = _align_window_to_anchors(
            b_pred.extrinsics, b_pred.depth, sm_slots,
            [sm_c2w[b_recs[i]["name"]] for i in sm_slots],
            [sm_uvz[b_recs[i]["name"]] for i in sm_slots],
        )
        s1, R1, t1_b, info1 = _align_window_to_anchors(
            b_pred.extrinsics, b_pred.depth, gl_slots,
            [global_c2w[b_recs[i]["name"]] for i in gl_slots],
            [global_uvz[b_recs[i]["name"]] for i in gl_slots],
        )
        s_m = s1 / s0
        R_m = R1 @ R0.T
        t_m = t1_b - s_m * (R_m @ t0_b)
        max_rot_err = max(info0["med_rot_err_deg"], info1["med_rot_err_deg"])
        print(f"  [bridge] submodel {sm_i} bridged via DA3 (dt={dt:.2f}s, {len(b_recs)}f): scale={s_m:.4f}, rot_err=({info0['med_rot_err_deg']}°, {info1['med_rot_err_deg']}°)")
        if max_rot_err <= 8.0:
            for nm, c in sm_c2w.items():
                if nm in global_c2w:
                    continue
                cn = np.eye(4, dtype=np.float64)
                cn[:3, :3] = R_m @ c[:3, :3]
                cn[:3, 3] = s_m * (R_m @ c[:3, 3]) + t_m
                global_c2w[nm] = cn
                u = sm_uvz.get(nm)
                if u is not None and len(u):
                    us = u.copy(); us[:, 2] *= s_m
                    global_uvz[nm] = us
            if len(sm_pts):
                global_pts = np.concatenate([global_pts, s_m * (sm_pts @ R_m.T) + t_m], axis=0)
            bridge_logs.append({"sm": sm_i, "mode": "da3_bridge", "dt": round(dt, 2), "rot_err": round(max_rot_err, 3), "scale": round(s_m, 4)})
            remaining.remove(sm_i)
        else:
            print(f"  [bridge] rejected submodel {sm_i} (rot_err={max_rot_err:.2f}° > 8.0°)")
            break

    meta = {"total_frames": len(records), "registered_frames": len(global_c2w), "bridges": bridge_logs}
    print(f"[SfM-v9] Final registered: {len(global_c2w)}/{len(records)} frames")
    return global_c2w, global_uvz, K_sfm, global_pts, meta


def _run_pycolmap_two_pass(manifest: Dict, out_dir: Path) -> None:
    """Run two-pass self-calibrating PyCOLMAP into `out_dir/colmap/pass2`."""
    import pycolmap
    import sqlite3

    img_dir = out_dir / "keyframes" / "rgb"
    sfm_dir = out_dir / "colmap"
    if sfm_dir.exists():
        shutil.rmtree(sfm_dir)
    sfm_dir.mkdir(parents=True, exist_ok=True)
    db_path = sfm_dir / "database.db"

    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    print(f"[SfM-v9] Extracting SIFT features on {manifest['num_keyframes']} upright frames ...")
    pycolmap.extract_features(str(db_path), str(img_dir), camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro)
    print("[SfM-v9] Running exhaustive feature matching ...")
    pycolmap.match_exhaustive(str(db_path))

    sp1 = sfm_dir / "pass1"
    sp1.mkdir()
    maps1 = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sp1))
    if not maps1:
        raise RuntimeError("PyCOLMAP Pass 1 could not initialize any room submodel")
    best_rec1 = max(maps1.values(), key=lambda r: r.num_reg_images())
    calib_cam = next(iter(best_rec1.cameras.values()))
    calib_params = np.array(calib_cam.params, dtype=np.float64)
    print(
        f"[SfM-v9] Pass 1 calibrated lens: f={calib_params[0]:.2f}px, "
        f"k1={calib_params[3]:.4f} (reproj={best_rec1.compute_mean_reprojection_error():.3f}px)"
    )

    con = sqlite3.connect(str(db_path))
    con.execute("UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=1", (calib_params.tobytes(),))
    con.commit()
    con.close()

    sp2 = sfm_dir / "pass2"
    sp2.mkdir()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.min_num_matches = 12
    opts.mapper.abs_pose_min_num_inliers = 20
    opts.mapper.abs_pose_min_inlier_ratio = 0.18
    opts.mapper.filter_min_tri_angle = 1.2
    pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sp2), options=opts)


def _select_model_by_vram(requested: str, window_size: int, overlap: int, process_res: int) -> Tuple[str, int, int, int]:
    if requested != "auto":
        return requested, window_size, overlap, process_res
    free_gb = 0.0
    if torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024 ** 3)
    if free_gb >= 4.2:
        chosen = ("depth-anything/da3-large", 12, 3, 504)
    else:
        chosen = ("depth-anything/da3-base", 8, 2, 448)
    print(f"[AutoVRAM] free_vram={free_gb:.2f} GB -> selected {chosen[0]} (win={chosen[1]}, ov={chosen[2]}, res={chosen[3]})")
    return chosen


def main() -> int:
    t_start = time.time()
    p = argparse.ArgumentParser(description="v9 Phase-2 Global Refinement for ARCore Live Sessions")
    p.add_argument("--session-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-name", type=str, default="auto")
    p.add_argument("--window-size", type=int, default=12)
    p.add_argument("--overlap", type=int, default=3)
    p.add_argument("--process-res", type=int, default=504)
    p.add_argument("--voxel-size", type=float, default=0.025)
    p.add_argument("--tex-size", type=int, default=2048)
    p.add_argument("--bake-triangles", type=int, default=120000)
    p.add_argument("--reuse-sfm", action="store_true")
    args = p.parse_args()

    session_dir = args.session_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name, win_sz, ov_sz, proc_res = _select_model_by_vram(
        args.model_name, args.window_size, args.overlap, args.process_res
    )

    # 1. Gravity-upright rectification
    manifest, arcore_rect_c2w, rect_info = rectify_live_session(session_dir, out_dir)
    mf_path = out_dir / "keyframes" / "manifest.json"

    # 2. Load DA3 model
    print(f"[2/6] Loading {model_name} (backbone-bf16) ...")
    da3_model, device = _load_da3_model(model_name, weight_bf16=True)

    # 3. Calibrated global PyCOLMAP + shared-cam merge + DA3 doorway bridging
    sp2 = out_dir / "colmap" / "pass2"
    if not (args.reuse_sfm and sp2.is_dir() and any(sp2.iterdir())):
        print("[3/6] Running two-pass self-calibrating PyCOLMAP global SfM ...")
        _run_pycolmap_two_pass(manifest, out_dir)
    else:
        print(f"[3/6] Reusing PyCOLMAP pass2 submodels from {sp2}")
    global_c2w, global_uvz, K_sfm, global_pts3d, sfm_meta = load_and_bridge_sfm_without_false_spike_drop(
        manifest, out_dir, da3_model, device, process_res=proc_res
    )
    leveled_c2w, leveled_pts3d, lvl_info = level_sfm_with_arcore_gravity(
        global_c2w, global_pts3d, arcore_rect_c2w
    )

    # 3b. Lock metric scale from clean local ARCore translation steps
    scaled_c2w, scaled_uvz, _, scale_info = lock_metric_scale_from_arcore_steps(
        manifest, leveled_c2w, global_uvz, leveled_pts3d, arcore_rect_c2w
    )

    # 4. Pose-conditioned DA3 + per-frame COLMAP 3D sparse-depth scale locking
    print(f"[4/6] Predicting pose-conditioned {model_name} depths (win={win_sz}, res={proc_res}) ...")
    scene = predict_pose_conditioned_depths(
        manifest,
        scaled_c2w,
        scaled_uvz,
        K_sfm,
        da3_model,
        device,
        window_size=win_sz,
        overlap=ov_sz,
        process_res=proc_res,
    )
    del da3_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scene["meta"]["model_name"] = model_name
    scene["meta"]["scale_unit"] = "meters"
    scene["meta"]["rectification"] = rect_info
    scene["meta"]["sfm"] = sfm_meta
    scene["meta"]["level"] = lvl_info
    scene["meta"]["metric_scale_lock"] = scale_info
    scene = filter_depths_gentle_for_complete_rooms(scene, min_true_conf=0.08)

    valid_d = scene["depths"][scene["depths"] > 1e-3]
    med_d = float(np.median(valid_d))
    d_p99 = float(np.percentile(valid_d, 99))
    depth_trunc = min(max(d_p99 * 1.25, 4.0), 6.0)

    # 5. Metric global TSDF re-fusion + dollhouse verification
    print(
        f"[5/6] Fusing metric global TSDF (voxel={args.voxel_size:.3f}m, med_depth={med_d:.2f}m, "
        f"depth_trunc={depth_trunc:.2f}m) ..."
    )
    report = fuse_scene_to_mesh(
        scene,
        out_dir / "mesh",
        preset="room",
        conf_percentile=0.0,
        voxel_size=args.voxel_size,
        sdf_trunc=args.voxel_size * 4.5,
        depth_trunc=depth_trunc,
        target_triangles=300000,
        smooth_iters=2,
        min_cluster_ratio=0.0015,
    )
    print(json.dumps(report["mesh"], indent=2, ensure_ascii=False))

    dollhouse_png = out_dir / "dollhouse_verify.png"
    compare_png = out_dir / "compare_live_vs_v9.png"
    render_dollhouse_verification(Path(report["outputs"]["ply"]), scene, dollhouse_png)
    render_before_after_comparison(session_dir, out_dir, scene["meta"], compare_png)

    # 6. Exposure-equalized UV texture bake
    print(f"[6/6] Baking {args.tex_size}x{args.tex_size} exposure-equalized UV texture ...")
    mesh_for_bake = Path(report["outputs"]["ply"])
    if report["mesh"]["clean_triangles"] > args.bake_triangles:
        m = o3d.io.read_triangle_mesh(str(mesh_for_bake))
        m = m.simplify_quadric_decimation(target_number_of_triangles=int(args.bake_triangles))
        m.remove_degenerate_triangles()
        m.remove_unreferenced_vertices()
        m.compute_vertex_normals()
        mesh_for_bake = out_dir / "mesh" / "mesh_bake_base.ply"
        o3d.io.write_triangle_mesh(str(mesh_for_bake), m)
        print(f"  -> Decimated for UV unwrap: {len(m.triangles)} tris")

    bake_stats = bake_uv_texture(
        mesh_for_bake,
        scene,
        out_dir / "mesh",
        manifest_paths=[mf_path],
        tex_size=args.tex_size,
        exposure_eq=True,
        depth_occ_tol=0.10,
    )
    elapsed_sec = round(time.time() - t_start, 1)
    v9_report = {
        "session_dir": str(session_dir),
        "output_dir": str(out_dir),
        "model_used": model_name,
        "window_size": win_sz,
        "process_res": proc_res,
        "registered_frames": sfm_meta["registered_frames"],
        "total_frames": sfm_meta["total_frames"],
        "sparse_scale_iqr": scene["meta"].get("sparse_scale_iqr"),
        "metric_scale": scale_info["metric_scale"],
        "level_info": lvl_info,
        "bbox_extent_m": [round(x, 3) for x in report["mesh"]["bbox_extent"]],
        "mesh_triangles": report["mesh"]["clean_triangles"],
        "bake_triangles": bake_stats["triangles"],
        "observed_texel_pct": bake_stats["observed_texel_pct"],
        "glb_path": bake_stats["outputs"]["glb"],
        "dollhouse_png": str(dollhouse_png),
        "compare_png": str(compare_png),
        "elapsed_sec": elapsed_sec,
    }
    (out_dir / "v9_report.json").write_text(
        json.dumps(v9_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  -> Bake stats:", json.dumps(bake_stats, indent=2, ensure_ascii=False))
    print(f"TOTAL v9 REFINE ELAPSED: {elapsed_sec}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
