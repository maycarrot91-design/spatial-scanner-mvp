"""v8 Hybrid Multi-Room Pipeline:
1. Motion-adaptive dense sharp keyframing (2x density on fast turns/doorways, zero temporal blackouts)
2. Two-pass self-calibrating single-camera PyCOLMAP global SfM + trajectory spike rejection
3. DA3-Large SO(3) + COLMAP-Sparse-Depth Sim(3) doorway submodel bridging & white-wall gap interpolation
4. RANSAC apartment floor leveling + Manhattan X/Z wall alignment
5. Pose-conditioned DA3-Large dense depth + per-frame COLMAP 3D sparse-depth scale locking
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import torch


def extract_dense_multi_video(
    video_paths: List[Path],
    out_dir: Path,
    base_interval_sec: float = 0.52,
    min_interval_sec: float = 0.18,
    turn_flow_thresh: float = 0.11,
    sfm_width: int = 960,
    sfm_height: int = 540,
) -> Dict:
    """Extract sharp, motion-adaptive keyframes across 1 or more videos (plus 1080p highres)."""
    t0 = time.time()
    sfm_dir = out_dir / "keyframes" / "rgb"
    hr_dir = out_dir / "keyframes" / "highres"
    sfm_dir.mkdir(parents=True, exist_ok=True)
    hr_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    global_idx = 0

    for vid_i, vpath in enumerate(video_paths):
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vpath}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        base_win = max(3, int(round(fps * base_interval_sec)))
        min_win = max(2, int(round(fps * min_interval_sec)))

        buf = []
        prev_small = None
        f_idx = 0
        vid_kept = 0

        def _emit_best():
            nonlocal prev_small, global_idx, vid_kept
            if not buf:
                return
            best = max(buf, key=lambda item: item[0])
            score, sharp, overexp, src_f, ts, frame, small_gray = best
            sfm_img = cv2.resize(frame, (sfm_width, sfm_height), interpolation=cv2.INTER_AREA)
            fname = f"v{vid_i:02d}_{vid_kept:04d}.jpg"
            sfm_path = sfm_dir / fname
            hr_path = hr_dir / fname
            cv2.imwrite(str(sfm_path), sfm_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            cv2.imwrite(str(hr_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            records.append(
                {
                    "index": global_idx,
                    "name": fname,
                    "video_index": vid_i,
                    "video_name": vpath.name,
                    "video_frame": int(src_f),
                    "timestamp_sec": round(float(ts), 3),
                    "sharpness": round(float(sharp), 2),
                    "overexp_ratio": round(float(overexp), 4),
                    "path": str(sfm_path.resolve()),
                    "highres_path": str(hr_path.resolve()),
                    "width": sfm_width,
                    "height": sfm_height,
                    "orig_width": int(frame.shape[1]),
                    "orig_height": int(frame.shape[0]),
                }
            )
            prev_small = small_gray
            global_idx += 1
            vid_kept += 1
            buf.clear()

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            overexp = float(np.mean(gray >= 245))
            score = sharp * max(0.08, 1.0 - overexp)
            buf.append((score, sharp, overexp, f_idx, f_idx / fps, frame, gray))

            early_turn = False
            if prev_small is not None and len(buf) >= min_win:
                pts = cv2.goodFeaturesToTrack(prev_small, maxCorners=160, qualityLevel=0.01, minDistance=8)
                if pts is not None and len(pts) >= 10:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                        prev_small, gray, pts, None, winSize=(17, 17), maxLevel=2
                    )
                    m = st.ravel() == 1 if st is not None else np.zeros(0, dtype=bool)
                    if m.sum() < 7:
                        early_turn = True
                    else:
                        disp = float(np.median(np.linalg.norm(nxt[m] - pts[m], axis=-1)) / 480.0)
                        if disp >= turn_flow_thresh:
                            early_turn = True
                else:
                    early_turn = True

            if len(buf) >= base_win or early_turn:
                _emit_best()
            f_idx += 1

        cap.release()
        if buf:
            _emit_best()
        print(f"  [keyframes] {vpath.name}: kept {vid_kept} frames over {f_idx / fps:.1f}s")

    manifest = {
        "source_videos": [str(p.resolve()) for p in video_paths],
        "source_type": "multi_video",
        "num_keyframes": len(records),
        "median_sharpness": round(float(np.median([r["sharpness"] for r in records])), 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "frames": records,
    }
    (out_dir / "keyframes" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _load_da3_model(model_name: str = "depth-anything/da3-large", weight_bf16: bool = True):
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **kw: fn
    from depth_anything_3.api import DepthAnything3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DepthAnything3.from_pretrained(model_name).to(device=device).eval()
    if weight_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported():
        model.model.backbone.to(dtype=torch.bfloat16)

        def _cast_fp32(_mod, args):
            def _f(x):
                if torch.is_tensor(x) and x.is_floating_point():
                    return x.float()
                if isinstance(x, (list, tuple)):
                    return type(x)(_f(v) for v in x)
                return x

            return _f(args)

        for attr in ("head", "cam_enc", "cam_dec"):
            sub = getattr(model.model, attr, None)
            if sub is not None:
                sub.register_forward_pre_hook(_cast_fp32)
        orig_prep = model._prepare_model_inputs

        def _prep_bf16(ic, ex, it):
            imgs, ex_t, in_t = orig_prep(ic, ex, it)
            return imgs.to(torch.bfloat16), ex_t, in_t

        model._prepare_model_inputs = _prep_bf16
        torch.cuda.empty_cache()

    # Guard _align_to_input_extrinsics_intrinsics against collinear/in-place camera chunks
    # where evo's 3D Umeyama raises Degenerate covariance rank.
    orig_align = model._align_to_input_extrinsics_intrinsics

    def _safe_align(extrinsics, intrinsics, prediction, align_to_input_ext_scale=True, ransac_view_thresh=10):
        if extrinsics is None:
            return prediction
        try:
            return orig_align(extrinsics, intrinsics, prediction, align_to_input_ext_scale, ransac_view_thresh)
        except Exception:
            prediction.intrinsics = intrinsics.numpy()
            if align_to_input_ext_scale:
                ex_in = extrinsics.numpy()
                c_in = np.array([np.linalg.inv(e)[:3, 3] for e in ex_in])
                c_pr = []
                for e_p in prediction.extrinsics:
                    m4 = np.eye(4, dtype=np.float64)
                    m4[:3, :4] = e_p
                    c_pr.append(np.linalg.inv(m4)[:3, 3])
                c_pr = np.array(c_pr)
                r_in = float(np.median(np.linalg.norm(c_in - c_in.mean(0), axis=1)))
                r_pr = float(np.median(np.linalg.norm(c_pr - c_pr.mean(0), axis=1)))
                if r_in > 1e-3 and r_pr > 1e-4:
                    scale = r_pr / r_in  # matches align_poses_umeyama convention (pred / ref)
                    prediction.depth = prediction.depth / float(scale)
                prediction.extrinsics = ex_in[..., :3, :]
            return prediction

    model._align_to_input_extrinsics_intrinsics = _safe_align
    return model, device


def _rec_to_poses_and_sparse(
    rec: pycolmap.Reconstruction,
    records_by_name: Dict[str, Dict],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Extract c2w dict, per-image normalized sparse (u_norm, v_norm, z_cam), K_sfm, and 3D cloud."""
    cam = next(iter(rec.cameras.values()))
    p = cam.params
    # SIMPLE_RADIAL: [f, cx, cy, k1]
    fx = fy = float(p[0])
    cx, cy = float(p[1]), float(p[2])
    K_sfm = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    c2w_raw: Dict[str, np.ndarray] = {}
    sparse_uvz: Dict[str, np.ndarray] = {}
    for im in rec.images.values():
        cfw = im.cam_from_world()
        R = cfw.rotation.matrix()
        t = cfw.translation
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w_raw[im.name] = np.linalg.inv(w2c)

        uvz = []
        for p2 in im.points2D:
            if p2.has_point3D():
                p3 = rec.points3D[p2.point3D_id]
                if p3.error < 2.2:
                    zc = float((R @ p3.xyz + t)[2])
                    if zc > 0.05:
                        uvz.append((p2.xy[0] / cam.width, p2.xy[1] / cam.height, zc))
        sparse_uvz[im.name] = np.array(uvz, dtype=np.float64) if uvz else np.zeros((0, 3), dtype=np.float64)

    # Filter isolated PnP outlier spikes by checking velocity within each video stream
    by_vid: Dict[int, List[Tuple[float, str]]] = {}
    for nm in c2w_raw:
        if nm in records_by_name:
            r = records_by_name[nm]
            by_vid.setdefault(r["video_index"], []).append((r["timestamp_sec"], nm))

    bad_spikes = set()
    for vid_i, items in by_vid.items():
        items.sort()
        if len(items) < 5:
            continue
        centers = np.array([c2w_raw[nm][:3, 3] for _, nm in items])
        dts = np.maximum(np.diff([t for t, _ in items]), 0.1)
        speeds = np.linalg.norm(np.diff(centers, axis=0), axis=1) / dts
        med_speed = max(float(np.median(speeds)), 1e-3)
        for k in range(len(items)):
            d_prev = np.linalg.norm(centers[k] - centers[k - 1]) / max(items[k][0] - items[k - 1][0], 0.1) if k > 0 else 0.0
            d_next = np.linalg.norm(centers[k + 1] - centers[k]) / max(items[k + 1][0] - items[k][0], 0.1) if k < len(items) - 1 else 0.0
            if k == 0 and d_next > 6.5 * med_speed:
                bad_spikes.add(items[k][1])
            elif k == len(items) - 1 and d_prev > 6.5 * med_speed:
                bad_spikes.add(items[k][1])
            elif 0 < k < len(items) - 1 and d_prev > 5.5 * med_speed and d_next > 5.5 * med_speed:
                bad_spikes.add(items[k][1])

    if bad_spikes:
        print(f"  [spike filter] rejected {len(bad_spikes)} outlier PnP camera(s): {sorted(bad_spikes)}")
        for nm in bad_spikes:
            c2w_raw.pop(nm, None)
            sparse_uvz.pop(nm, None)

    pts3d = np.array([pt.xyz for pt in rec.points3D.values() if pt.error < 2.0], dtype=np.float64)
    cols3d = np.array([pt.color for pt in rec.points3D.values() if pt.error < 2.0], dtype=np.float64) / 255.0
    return c2w_raw, sparse_uvz, K_sfm, pts3d, cols3d


def _align_window_to_anchors(
    pred_exts: np.ndarray,
    pred_depths: np.ndarray,
    anchor_slots: List[int],
    anchor_c2ws: List[np.ndarray],
    anchor_uvzs: List[np.ndarray],
) -> Tuple[float, np.ndarray, np.ndarray, Dict]:
    """Align a local DA3 prediction window to global COLMAP anchor cameras via SO(3) + sparse depth."""
    da3_c2ws = []
    for k in range(pred_exts.shape[0]):
        e = np.eye(4, dtype=np.float64)
        e[:3, :4] = pred_exts[k]
        da3_c2ws.append(np.linalg.inv(e))
    hd, wd = pred_depths.shape[1], pred_depths.shape[2]

    # 1. Scale from COLMAP triangulated 3D sparse points vs DA3 depth (exact even at zero baseline)
    ratios = []
    for slot, uvz in zip(anchor_slots, anchor_uvzs):
        if uvz is None or len(uvz) == 0:
            continue
        xs = np.clip((uvz[:, 0] * wd).astype(int), 0, wd - 1)
        ys = np.clip((uvz[:, 1] * hd).astype(int), 0, hd - 1)
        zd = pred_depths[slot, ys, xs]
        ok = np.isfinite(zd) & (zd > 1e-3)
        if np.any(ok):
            ratios.append(uvz[ok, 2] / zd[ok])

    if ratios:
        all_r = np.concatenate(ratios)
        scale = float(np.median(all_r))
    else:
        # Fallback: camera trajectory arc-length ratio
        c_loc = np.array([da3_c2ws[s][:3, 3] for s in anchor_slots])
        c_glb = np.array([c[:3, 3] for c in anchor_c2ws])
        d_loc = np.linalg.norm(c_loc - np.median(c_loc, axis=0), axis=1)
        d_glb = np.linalg.norm(c_glb - np.median(c_glb, axis=0), axis=1)
        scale = float(np.median(d_glb) / max(float(np.median(d_loc)), 1e-4))

    # 2. Rotation via exact SO(3) camera orientation averaging
    M = np.zeros((3, 3), dtype=np.float64)
    for slot, c_glb in zip(anchor_slots, anchor_c2ws):
        M += c_glb[:3, :3] @ da3_c2ws[slot][:3, :3].T
    U, _, Vt = np.linalg.svd(M)
    S_det = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S_det[2, 2] = -1.0
    R_align = U @ S_det @ Vt

    # 3. Translation via median camera center offset
    ts = [
        c_glb[:3, 3] - scale * (R_align @ da3_c2ws[slot][:3, 3])
        for slot, c_glb in zip(anchor_slots, anchor_c2ws)
    ]
    t_align = np.median(np.stack(ts, axis=0), axis=0)

    ang_errs = [
        float(
            np.rad2deg(
                np.arccos(
                    np.clip((np.trace((R_align @ da3_c2ws[slot][:3, :3]).T @ c_glb[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
                )
            )
        )
        for slot, c_glb in zip(anchor_slots, anchor_c2ws)
    ]
    pos_errs = [
        float(np.linalg.norm(scale * (R_align @ da3_c2ws[slot][:3, 3]) + t_align - c_glb[:3, 3]))
        for slot, c_glb in zip(anchor_slots, anchor_c2ws)
    ]
    info = {
        "scale": round(scale, 5),
        "med_rot_err_deg": round(float(np.median(ang_errs)), 3),
        "med_pos_err": round(float(np.median(pos_errs)), 5),
    }
    return scale, R_align, t_align, info


def run_calibrated_sfm_and_bridge(
    manifest: Dict,
    work_dir: Path,
    da3_model,
    device: torch.device,
    process_res: int = 504,
    reuse_sfm: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict]:
    """Run two-pass self-calibrating PyCOLMAP + DA3-Large submodel doorway bridging & gap filling."""
    t0 = time.time()
    img_dir = work_dir / "keyframes" / "rgb"
    sfm_dir = work_dir / "colmap"
    sp2 = sfm_dir / "pass2"

    records = manifest["frames"]
    records_by_name = {r["name"]: r for r in records}

    if reuse_sfm and sp2.is_dir() and any(sp2.iterdir()):
        print(f"[SfM] Reusing existing calibrated PyCOLMAP reconstructions from {sp2}")
        submodels = sorted(
            [
                pycolmap.Reconstruction(str(d))
                for d in sp2.iterdir()
                if d.is_dir()
            ],
            key=lambda r: r.num_reg_images(),
            reverse=True,
        )
        submodels = [r for r in submodels if r.num_reg_images() >= 10 and r.compute_mean_reprojection_error() < 1.2]
    else:
        if sfm_dir.exists():
            shutil.rmtree(sfm_dir)
        sfm_dir.mkdir(parents=True, exist_ok=True)
        db_path = sfm_dir / "database.db"

        ro = pycolmap.ImageReaderOptions()
        ro.camera_model = "SIMPLE_RADIAL"
        print(f"[SfM] Extracting SIFT features on {len(records)} frames ...")
        pycolmap.extract_features(
            str(db_path), str(img_dir), camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro
        )
        print("[SfM] Running exhaustive feature matching (catches all cross-video & revisit loops) ...")
        pycolmap.match_exhaustive(str(db_path))

        # Pass 1: auto-calibrate exact focal length & k1 from strongest room
        sp1 = sfm_dir / "pass1"
        sp1.mkdir()
        maps1 = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sp1))
        if not maps1:
            raise RuntimeError("PyCOLMAP Pass 1 could not initialize any room submodel")

        best_rec1 = max(maps1.values(), key=lambda r: r.num_reg_images())
        calib_cam = next(iter(best_rec1.cameras.values()))
        calib_params = np.array(calib_cam.params, dtype=np.float64)
        print(
            f"[SfM] Pass 1 auto-calibrated lens: f={calib_params[0]:.2f}px, "
            f"cx={calib_params[1]:.1f}, cy={calib_params[2]:.1f}, k1={calib_params[3]:.4f} "
            f"(from {best_rec1.num_reg_images()} imgs, reproj={best_rec1.compute_mean_reprojection_error():.3f}px)"
        )

        # Write calibrated focal prior back to database for Pass 2 global mapping
        con = sqlite3.connect(str(db_path))
        con.execute("UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=1", (calib_params.tobytes(),))
        con.commit()
        con.close()

        sp2.mkdir()
        opts = pycolmap.IncrementalPipelineOptions()
        opts.min_num_matches = 12
        opts.mapper.abs_pose_min_num_inliers = 20
        opts.mapper.abs_pose_min_inlier_ratio = 0.18
        opts.mapper.filter_min_tri_angle = 1.2
        maps2 = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sp2), options=opts)

        submodels = sorted(
            [r for r in maps2.values() if r.num_reg_images() >= 10 and r.compute_mean_reprojection_error() < 1.2],
            key=lambda r: r.num_reg_images(),
            reverse=True,
        )
        if not submodels:
            submodels = [best_rec1]

    print(f"[SfM] Pass 2 produced {len(submodels)} clean submodel(s): {[r.num_reg_images() for r in submodels]}")

    # Extract main anchor submodel
    global_c2w, global_uvz, K_sfm, global_pts3d, global_cols3d = _rec_to_poses_and_sparse(
        submodels[0], records_by_name
    )

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    bridge_logs = []

    # Merge any secondary submodels (e.g. Bedroom 1 separated by white doorway) into submodel[0]
    for sm_idx, sm in enumerate(submodels[1:], start=1):
        sm_c2w, sm_uvz, _, sm_pts, sm_cols = _rec_to_poses_and_sparse(sm, records_by_name)
        shared_names = sorted(set(global_c2w) & set(sm_c2w))
        merged_ok = False

        if len(shared_names) >= 5:
            from src.geometry_backends import robust_umeyama_sim3

            c_src = np.array([sm_c2w[n][:3, 3] for n in shared_names])
            c_dst = np.array([global_c2w[n][:3, 3] for n in shared_names])
            s_m, R_m, t_m, _ = robust_umeyama_sim3(c_src, c_dst)
            med_err = float(np.median(np.linalg.norm(s_m * (c_src @ R_m.T) + t_m - c_dst, axis=1)))
            extent = max(float(np.linalg.norm(np.ptp(c_dst, axis=0))), 1e-3)
            if med_err / extent < 0.04:
                merged_ok = True
                bridge_logs.append({"submodel": sm_idx, "mode": "shared_cams", "shared": len(shared_names), "scale": round(s_m, 4), "med_err": round(med_err, 5)})

        if not merged_ok:
            # Evaluate all local temporal boundaries where BOTH submodel and global have >= 3 contiguous
            # frames within a tight +-3.5s doorway neighborhood (prevents grabbing stray frames 30s away!),
            # AND include intermediate gap frames so DA3 tracks continuously across the doorway.
            cand_boundaries = []
            for r_a in records:
                na = r_a["name"]
                if na not in sm_c2w:
                    continue
                for r_b in records:
                    nb = r_b["name"]
                    if nb not in global_c2w or r_a["video_index"] != r_b["video_index"]:
                        continue
                    dt = abs(r_a["timestamp_sec"] - r_b["timestamp_sec"])
                    if dt <= 4.0:
                        t_mid = 0.5 * (r_a["timestamp_sec"] + r_b["timestamp_sec"])
                        vk = r_a["video_index"]
                        loc_sm = [
                            r for r in records
                            if r["video_index"] == vk and r["name"] in sm_c2w and abs(r["timestamp_sec"] - t_mid) <= 3.5
                        ]
                        loc_gl = [
                            r for r in records
                            if r["video_index"] == vk and r["name"] in global_c2w and abs(r["timestamp_sec"] - t_mid) <= 3.5
                        ]
                        if len(loc_sm) >= 3 and len(loc_gl) >= 3:
                            cand_boundaries.append((dt, t_mid, vk))

            if not cand_boundaries:
                print(f"  [bridge] submodel {sm_idx} has no contiguous local temporal boundary; skipping")
                continue

            cand_boundaries.sort(key=lambda x: x[0])
            # Deduplicate candidate t_mids separated by >= 2.0s and test up to 3 distinct doorway transitions
            tested_t = []
            best_bridge = None
            for _, t_mid, vid_k in cand_boundaries:
                if any(abs(t_mid - prev_t) < 2.0 for prev_t in tested_t):
                    continue
                tested_t.append(t_mid)
                if len(tested_t) > 3:
                    break

                vid_sm = sorted(
                    [r for r in records if r["video_index"] == vid_k and r["name"] in sm_c2w and abs(r["timestamp_sec"] - t_mid) <= 3.5],
                    key=lambda r: abs(r["timestamp_sec"] - t_mid),
                )[:4]
                vid_gl = sorted(
                    [r for r in records if r["video_index"] == vid_k and r["name"] in global_c2w and abs(r["timestamp_sec"] - t_mid) <= 3.5],
                    key=lambda r: abs(r["timestamp_sec"] - t_mid),
                )[:4]
                t_lo = min(r["timestamp_sec"] for r in vid_sm + vid_gl)
                t_hi = max(r["timestamp_sec"] for r in vid_sm + vid_gl)
                chosen_names = {r["name"] for r in vid_sm + vid_gl}
                mid_gap = [
                    r for r in records
                    if r["video_index"] == vid_k
                    and t_lo < r["timestamp_sec"] < t_hi
                    and r["name"] not in chosen_names
                ][:4]
                b_recs = sorted(vid_sm + vid_gl + mid_gap, key=lambda r: r["timestamp_sec"])
                b_paths = [r["path"] for r in b_recs]

                with torch.inference_mode():
                    with torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else torch.no_grad():
                        b_pred = da3_model.inference(b_paths, process_res=process_res)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                sm_slots = [i for i, r in enumerate(b_recs) if r["name"] in {x["name"] for x in vid_sm}]
                gl_slots = [i for i, r in enumerate(b_recs) if r["name"] in {x["name"] for x in vid_gl}]
                s0, R0, t0_b, info0 = _align_window_to_anchors(
                    b_pred.extrinsics,
                    b_pred.depth,
                    sm_slots,
                    [sm_c2w[b_recs[i]["name"]] for i in sm_slots],
                    [sm_uvz[b_recs[i]["name"]] for i in sm_slots],
                )
                s1, R1, t1_b, info1 = _align_window_to_anchors(
                    b_pred.extrinsics,
                    b_pred.depth,
                    gl_slots,
                    [global_c2w[b_recs[i]["name"]] for i in gl_slots],
                    [global_uvz[b_recs[i]["name"]] for i in gl_slots],
                )
                max_rot_err = max(info0["med_rot_err_deg"], info1["med_rot_err_deg"])
                if best_bridge is None or max_rot_err < best_bridge[0]:
                    s_cand = s1 / s0
                    R_cand = R1 @ R0.T
                    t_cand = t1_b - s_cand * (R_cand @ t0_b)
                    best_bridge = (max_rot_err, s_cand, R_cand, t_cand, info0, info1, vid_sm, vid_gl)
                if max_rot_err < 1.5:
                    break

            if best_bridge is not None and best_bridge[0] <= 4.0:
                max_rot_err, s_m, R_m, t_m, info0, info1, vid_sm, vid_gl = best_bridge
                merged_ok = True
                bridge_logs.append(
                    {
                        "submodel": sm_idx,
                        "mode": "da3_doorway_bridge",
                        "sm_frames": [r["name"] for r in vid_sm],
                        "glb_frames": [r["name"] for r in vid_gl],
                        "scale": round(s_m, 4),
                        "sm_align": info0,
                        "glb_align": info1,
                    }
                )
                print(
                    f"  [bridge] submodel {sm_idx} bridged via DA3: scale={s_m:.4f}, "
                    f"rot_err=({info0['med_rot_err_deg']}°, {info1['med_rot_err_deg']}°)"
                )
            else:
                print(
                    f"  [bridge] rejected submodel {sm_idx} bridge (min rot_err={best_bridge[0] if best_bridge else -1:.2f}° > 4.0°)"
                )

        if merged_ok:
            for nm, c2w in sm_c2w.items():
                if nm in global_c2w:
                    continue
                c_new = np.eye(4, dtype=np.float64)
                c_new[:3, :3] = R_m @ c2w[:3, :3]
                c_new[:3, 3] = s_m * (R_m @ c2w[:3, 3]) + t_m
                global_c2w[nm] = c_new
                uvz = sm_uvz.get(nm)
                if uvz is not None and len(uvz):
                    uvz_scaled = uvz.copy()
                    uvz_scaled[:, 2] *= s_m
                    global_uvz[nm] = uvz_scaled
            if len(sm_pts):
                pts_tr = s_m * (sm_pts @ R_m.T) + t_m
                global_pts3d = np.concatenate([global_pts3d, pts_tr], axis=0)
                global_cols3d = np.concatenate([global_cols3d, sm_cols], axis=0)

    # Interpolate any remaining unregistered white-wall gap frames via anchored DA3 windows
    interpolated_count = 0
    for vid_i in sorted({r["video_index"] for r in records}):
        v_recs = [r for r in records if r["video_index"] == vid_i]
        unreg_runs: List[List[int]] = []
        cur_run: List[int] = []
        for li, r in enumerate(v_recs):
            if r["name"] not in global_c2w:
                cur_run.append(li)
            else:
                if cur_run:
                    unreg_runs.append(cur_run)
                    cur_run = []
        if cur_run:
            unreg_runs.append(cur_run)

        for run in unreg_runs:
            # Process long unregistered runs in chunks of <= 4 frames flanked by <= 4 registered anchors
            for chunk_start in range(0, len(run), 4):
                sub_unreg = run[chunk_start : chunk_start + 4]
                lo_i, hi_i = sub_unreg[0], sub_unreg[-1]
                left_anc = [k for k in range(lo_i - 1, -1, -1) if v_recs[k]["name"] in global_c2w][:2][::-1]
                right_anc = [k for k in range(hi_i + 1, len(v_recs)) if v_recs[k]["name"] in global_c2w][:2]
                anchors = left_anc + right_anc
                if len(anchors) < 2:
                    continue
                win_local = sorted(set(anchors + sub_unreg))
                w_paths = [v_recs[k]["path"] for k in win_local]
                with torch.inference_mode():
                    with torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else torch.no_grad():
                        w_pred = da3_model.inference(w_paths, process_res=process_res)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                anc_slots = [win_local.index(k) for k in anchors]
                s_w, R_w, t_w, _ = _align_window_to_anchors(
                    w_pred.extrinsics,
                    w_pred.depth,
                    anc_slots,
                    [global_c2w[v_recs[k]["name"]] for k in anchors],
                    [global_uvz.get(v_recs[k]["name"]) for k in anchors],
                )
                for k in sub_unreg:
                    slot = win_local.index(k)
                    e_loc = np.eye(4, dtype=np.float64)
                    e_loc[:3, :4] = w_pred.extrinsics[slot]
                    c_loc = np.linalg.inv(e_loc)
                    c_glb = np.eye(4, dtype=np.float64)
                    c_glb[:3, :3] = R_w @ c_loc[:3, :3]
                    c_glb[:3, 3] = s_w * (R_w @ c_loc[:3, 3]) + t_w
                    global_c2w[v_recs[k]["name"]] = c_glb
                    global_uvz[v_recs[k]["name"]] = np.zeros((0, 3), dtype=np.float64)
                    interpolated_count += 1

    sfm_meta = {
        "total_keyframes": len(records),
        "sfm_direct_registered": len(global_c2w) - interpolated_count,
        "da3_gap_interpolated": interpolated_count,
        "final_registered": len(global_c2w),
        "calibrated_K_960x540": K_sfm.tolist(),
        "bridges": bridge_logs,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"[SfM+Bridge] Final posed frames: {len(global_c2w)}/{len(records)} (interpolated={interpolated_count})")
    return global_c2w, global_uvz, K_sfm, global_pts3d, sfm_meta


def level_sparse_to_apartment_floor(
    global_c2w: Dict[str, np.ndarray],
    global_pts3d: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Level apartment strictly to RANSAC floor plane of lowest 25% sparse 3D points + Manhattan X/Z walls."""
    from src.global_ba import _rot_between

    cam_centers = np.array([c[:3, 3] for c in global_c2w.values()])
    cam_ups = np.array([-c[:3, 1] for c in global_c2w.values()])
    # Initial approximate vertical direction (note handheld cameras pitch down ~25°, so refine via RANSAC floor!)
    approx_up = cam_ups.mean(axis=0)
    approx_up /= np.linalg.norm(approx_up) + 1e-12
    origin = np.median(cam_centers, axis=0)

    # Filter extreme 2% sparse point outliers
    lo, hi = np.percentile(global_pts3d, 2, axis=0), np.percentile(global_pts3d, 98, axis=0)
    keep = np.all((global_pts3d >= lo - 0.2 * (hi - lo)) & (global_pts3d <= hi + 0.2 * (hi - lo)), axis=1)
    pts = global_pts3d[keep]
    diag = max(float(np.linalg.norm(hi - lo)), 1e-3)

    # Candidate floor points: points situated BELOW the median camera height along approx_up
    cam_h = float(np.median((cam_centers - origin) @ approx_up))
    pt_h = (pts - origin) @ approx_up
    low_pts = pts[pt_h < cam_h - 0.08 * diag]
    if len(low_pts) < 300:
        low_pts = pts

    pcd_low = o3d.geometry.PointCloud()
    pcd_low.points = o3d.utility.Vector3dVector(low_pts)
    pcd_low = pcd_low.voxel_down_sample(voxel_size=max(1e-3, diag / 200.0))

    floor_nrm = approx_up.copy()
    floor_found = False
    rem = pcd_low
    for _ in range(5):
        if len(rem.points) < 150:
            break
        pl, inl = rem.segment_plane(distance_threshold=diag * 0.01, ransac_n=3, num_iterations=1000)
        nrm = np.array(pl[:3], dtype=np.float64)
        nrm /= np.linalg.norm(nrm) + 1e-12
        if np.dot(nrm, approx_up) < 0:
            nrm = -nrm
        # Handheld camera typically pitches down up to 40 deg, so cos >= 0.70 captures true horizontal floor
        if np.dot(nrm, approx_up) >= 0.70 and len(inl) >= 150:
            floor_nrm = nrm
            floor_found = True
            break
        rem = rem.select_by_index(inl, invert=True)

    R_level = _rot_between(floor_nrm, np.array([0.0, 1.0, 0.0], dtype=np.float64))

    # Find dominant vertical wall normal in leveled cloud to snap apartment to Blender X/Z axes
    pts_lvl = (pts - origin) @ R_level.T
    pcd_all = o3d.geometry.PointCloud()
    pcd_all.points = o3d.utility.Vector3dVector(pts_lvl)
    rem_w = pcd_all.voxel_down_sample(voxel_size=max(1e-3, diag / 180.0))
    wall_yaw = 0.0
    for _ in range(8):
        if len(rem_w.points) < 200:
            break
        pl, inl = rem_w.segment_plane(distance_threshold=diag * 0.01, ransac_n=3, num_iterations=800)
        nrm = np.array(pl[:3], dtype=np.float64)
        nrm /= np.linalg.norm(nrm) + 1e-12
        if abs(nrm[1]) < 0.20 and len(inl) >= 180:
            ang = float(np.arctan2(nrm[2], nrm[0]))
            target = round(ang / (np.pi / 2.0)) * (np.pi / 2.0)
            wall_yaw = target - ang
            break
        rem_w = rem_w.select_by_index(inl, invert=True)

    cy, sy = np.cos(wall_yaw), np.sin(wall_yaw)
    R_yaw = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    R_tot = R_yaw @ R_level

    leveled_c2w: Dict[str, np.ndarray] = {}
    for nm, c2w in global_c2w.items():
        cn = np.eye(4, dtype=np.float64)
        cn[:3, :3] = R_tot @ c2w[:3, :3]
        cn[:3, 3] = R_tot @ (c2w[:3, 3] - origin)
        leveled_c2w[nm] = cn

    pts_final = (global_pts3d - origin) @ R_tot.T
    pitch_diff = float(np.rad2deg(np.arccos(np.clip(np.dot(floor_nrm, approx_up), -1.0, 1.0))))
    info = {
        "floor_found": floor_found,
        "camera_downward_pitch_corrected_deg": round(pitch_diff, 2),
        "manhattan_yaw_deg": round(float(np.rad2deg(wall_yaw)), 2),
    }
    print(f"[Level] {info}")
    return leveled_c2w, pts_final, info


def predict_pose_conditioned_depths(
    manifest: Dict,
    leveled_c2w: Dict[str, np.ndarray],
    global_uvz: Dict[str, np.ndarray],
    K_sfm: np.ndarray,
    da3_model,
    device: torch.device,
    window_size: int = 8,
    overlap: int = 2,
    process_res: int = 504,
) -> Dict:
    """Predict dense multi-view depths conditioned on global poses + lock scale to COLMAP sparse 3D points."""
    from src.geometry_backends import build_windows

    t0 = time.time()
    posed_recs = [r for r in manifest["frames"] if r["name"] in leveled_c2w]
    n = len(posed_recs)
    paths = [r["path"] for r in posed_recs]
    w2cs = np.stack([np.linalg.inv(leveled_c2w[r["name"]]) for r in posed_recs], axis=0)
    Ks_in = np.repeat(K_sfm[None, :, :], n, axis=0)

    windows = build_windows(n, window_size=window_size, overlap=overlap)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    depths_out: Dict[int, np.ndarray] = {}
    confs_out: Dict[int, np.ndarray] = {}
    Ks_out: Dict[int, np.ndarray] = {}
    rgbs_out: Dict[int, np.ndarray] = {}
    sparse_scales: List[float] = []

    print(f"[DA3-Posed] Running {len(windows)} pose-conditioned windows (size={window_size}, overlap={overlap}) over {n} frames ...")
    for w_i, idxs in enumerate(windows):
        sub_paths = [paths[i] for i in idxs]
        sub_ext = w2cs[idxs].copy()
        sub_K = Ks_in[idxs].copy()
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=amp_dtype):
                    pred = da3_model.inference(
                        sub_paths,
                        extrinsics=sub_ext,
                        intrinsics=sub_K,
                        align_to_input_ext_scale=True,
                        process_res=process_res,
                    )
            else:
                pred = da3_model.inference(
                    sub_paths,
                    extrinsics=sub_ext,
                    intrinsics=sub_K,
                    align_to_input_ext_scale=True,
                    process_res=process_res,
                )

        d_batch = np.asarray(pred.depth, dtype=np.float32)
        # True DA3 confidence starts at 1.0 (see da3_streaming.py:293)
        c_batch = np.maximum(np.asarray(pred.conf, dtype=np.float32) - 1.0, 0.0)
        K_batch = np.asarray(pred.intrinsics, dtype=np.float64)
        proc_imgs = np.asarray(pred.processed_images, dtype=np.uint8)
        hd, wd = d_batch.shape[1], d_batch.shape[2]

        # Refine per-frame depth scale directly against COLMAP triangulated 3D sparse points!
        win_ratios = []
        frame_scales = np.ones(len(idxs), dtype=np.float32)
        has_sparse = np.zeros(len(idxs), dtype=bool)
        for loc_k, g_idx in enumerate(idxs):
            nm = posed_recs[g_idx]["name"]
            uvz = global_uvz.get(nm)
            if uvz is not None and len(uvz) >= 20:
                xs = np.clip((uvz[:, 0] * wd).astype(int), 0, wd - 1)
                ys = np.clip((uvz[:, 1] * hd).astype(int), 0, hd - 1)
                zd = d_batch[loc_k, ys, xs]
                ok = np.isfinite(zd) & (zd > 1e-3) & (c_batch[loc_k, ys, xs] > 0.05)
                if ok.sum() >= 15:
                    r_med = float(np.median(uvz[ok, 2] / zd[ok]))
                    if 0.4 < r_med < 2.5:
                        frame_scales[loc_k] = r_med
                        has_sparse[loc_k] = True
                        win_ratios.append(r_med)
                        sparse_scales.append(r_med)

        fallback_s = float(np.median(win_ratios)) if win_ratios else 1.0
        for loc_k in range(len(idxs)):
            if not has_sparse[loc_k]:
                frame_scales[loc_k] = fallback_s

        mid = (len(idxs) - 1) * 0.5
        for loc_k, g_idx in enumerate(idxs):
            d_scaled = d_batch[loc_k] * frame_scales[loc_k]
            # For overlap frames not anchored by sparse 3D points, match pixelwise ratio to existing global depth
            if not has_sparse[loc_k] and g_idx in depths_out:
                prev_d = depths_out[g_idx]
                ok_ov = (prev_d > 1e-3) & (d_scaled > 1e-3) & (c_batch[loc_k] > 0.1)
                if ok_ov.sum() > 500:
                    ov_s = float(np.median(prev_d[ok_ov] / d_scaled[ok_ov]))
                    if 0.6 < ov_s < 1.6:
                        d_scaled = d_scaled * ov_s

            prefer = (g_idx not in depths_out) or (abs(loc_k - mid) < 0.35 * len(idxs))
            if prefer:
                depths_out[g_idx] = d_scaled
                confs_out[g_idx] = c_batch[loc_k]
                Ks_out[g_idx] = K_batch[loc_k]
                rgbs_out[g_idx] = proc_imgs[loc_k]

        if device.type == "cuda":
            torch.cuda.empty_cache()
        if (w_i + 1) % 6 == 0 or w_i == len(windows) - 1:
            print(f"  - window {w_i + 1}/{len(windows)} done (frames {idxs[0]}..{idxs[-1]})")

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
    order = list(range(n))
    scene = {
        "depths": np.stack([depths_out[i] for i in order], axis=0).astype(np.float32),
        "confs": np.stack([confs_out[i] for i in order], axis=0).astype(np.float32),
        "extrinsics": w2cs.astype(np.float64),
        "intrinsics": np.stack([Ks_out[i] for i in order], axis=0).astype(np.float64),
        "rgbs": np.stack([rgbs_out[i] for i in order], axis=0).astype(np.uint8),
        "rgb_paths": paths,
        "meta": {
            "backend": "sfm_pose_conditioned_da3",
            "num_frames": n,
            "window_size": window_size,
            "overlap": overlap,
            "process_res": process_res,
            "peak_vram_gb": round(peak_vram, 3),
            "sparse_scale_median": round(float(np.median(sparse_scales)), 4) if sparse_scales else 1.0,
            "sparse_scale_iqr": round(float(np.percentile(sparse_scales, 75) - np.percentile(sparse_scales, 25)), 4)
            if len(sparse_scales) >= 4
            else 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
        },
    }
    print(f"[DA3-Posed] Done in {scene['meta']['elapsed_sec']}s (peak VRAM={peak_vram:.2f} GB, sparse_scale_iqr={scene['meta']['sparse_scale_iqr']})")
    return scene
