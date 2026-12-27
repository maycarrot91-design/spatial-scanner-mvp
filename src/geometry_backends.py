"""Stage 2: Feed-forward geometry backends (Depth Anything 3 / VGGT) with sliding-window Sim(3) alignment."""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _to_4x4(ext: np.ndarray) -> np.ndarray:
    ext = np.asarray(ext, dtype=np.float64)
    if ext.shape == (4, 4):
        return ext
    if ext.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = ext
        return out
    raise ValueError(f"Expected extrinsic shape (3,4) or (4,4), got {ext.shape}")


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closed-form similarity transform: dst ≈ s * (R @ src) + t."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 3:
        raise ValueError("Need at least 3 point correspondences for Umeyama Sim(3)")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
    if var_src < 1e-12:
        raise ValueError("Degenerate source point cloud variance")

    cov = (dst_c.T @ src_c) / src.shape[0]
    u, d, vt = np.linalg.svd(cov)

    s_mat = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[2, 2] = -1.0

    rot = u @ s_mat @ vt
    scale = float(np.sum(d * np.diag(s_mat)) / var_src)
    scale = max(scale, 1e-6)
    trans = mu_dst - scale * (rot @ mu_src)
    return scale, rot, trans


def robust_umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    max_samples: int = 8000,
    iters: int = 160,
    seed: int = 42,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    """RANSAC-guarded Umeyama Sim(3). Returns (scale, R, t, inlier_ratio)."""
    rng = np.random.default_rng(seed)
    n = src.shape[0]
    if n < 6:
        s, r, t = umeyama_sim3(src, dst)
        return s, r, t, 1.0

    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
        src_s, dst_s = src[idx], dst[idx]
    else:
        src_s, dst_s = src, dst

    # Scale-aware tolerance anchored on target cloud spread
    spread = float(np.median(np.linalg.norm(dst_s - np.median(dst_s, axis=0), axis=1)))
    thresh = max(1e-4, 0.06 * spread)

    best_inliers = None
    best_count = -1
    m = src_s.shape[0]
    sample_k = min(12, m)

    for _ in range(iters):
        pick = rng.choice(m, size=sample_k, replace=False)
        try:
            s, r, t = umeyama_sim3(src_s[pick], dst_s[pick])
        except ValueError:
            continue
        pred = s * (src_s @ r.T) + t
        err = np.linalg.norm(pred - dst_s, axis=1)
        inliers = err < thresh
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < 6:
        # Fallback: direct fit with single median trimming pass
        s, r, t = umeyama_sim3(src_s, dst_s)
        pred = s * (src_s @ r.T) + t
        err = np.linalg.norm(pred - dst_s, axis=1)
        keep = err <= np.percentile(err, 75)
        if keep.sum() >= 6:
            s, r, t = umeyama_sim3(src_s[keep], dst_s[keep])
            return s, r, t, float(keep.mean())
        return s, r, t, 1.0

    # Refit on RANSAC inliers, then trim top 10% residual tail
    s, r, t = umeyama_sim3(src_s[best_inliers], dst_s[best_inliers])
    pred = s * (src_s[best_inliers] @ r.T) + t
    err = np.linalg.norm(pred - dst_s[best_inliers], axis=1)
    keep = err <= np.percentile(err, 90)
    if keep.sum() >= 6:
        s, r, t = umeyama_sim3(src_s[best_inliers][keep], dst_s[best_inliers][keep])
    return s, r, t, float(best_count / m)


def apply_sim3_to_frame(
    depth: np.ndarray,
    w2c: np.ndarray,
    scale: float,
    rot_a: np.ndarray,
    trans_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform (depth, w2c) under world Sim(3): X_g = s * R_a @ X_l + t_a."""
    c2w_l = np.linalg.inv(_to_4x4(w2c))
    r_cg = rot_a @ c2w_l[:3, :3]
    c_g = scale * (rot_a @ c2w_l[:3, 3]) + trans_a
    c2w_g = np.eye(4, dtype=np.float64)
    c2w_g[:3, :3] = r_cg
    c2w_g[:3, 3] = c_g
    w2c_g = np.linalg.inv(c2w_g)
    depth_g = np.asarray(depth, dtype=np.float32) * float(scale)
    return depth_g, w2c_g


def backproject_frame(
    depth: np.ndarray,
    K: np.ndarray,
    w2c: np.ndarray,
    mask: np.ndarray,
    stride: int = 4,
) -> np.ndarray:
    """Backproject masked pixels to 3D world coordinates."""
    h, w = depth.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[0:h:stride, 0:w:stride]
    m = mask[0:h:stride, 0:w:stride] & np.isfinite(d) & (d > 1e-4)
    if not np.any(m):
        return np.zeros((0, 3), dtype=np.float64)
    z = d[m].astype(np.float64)
    u = xs[m].astype(np.float64)
    v = ys[m].astype(np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x_c = (u - cx) * z / fx
    y_c = (v - cy) * z / fy
    pts_c = np.stack([x_c, y_c, z], axis=-1)
    c2w = np.linalg.inv(_to_4x4(w2c))
    pts_w = pts_c @ c2w[:3, :3].T + c2w[:3, 3]
    return pts_w


def build_windows(num_frames: int, window_size: int, overlap: int) -> List[List[int]]:
    """Build overlapping frame index windows covering [0, num_frames). window_size<=0 uses single global window."""
    if window_size <= 0 or num_frames <= window_size:
        return [list(range(num_frames))]
    stride = max(1, window_size - overlap)
    windows: List[List[int]] = []
    start = 0
    while start < num_frames:
        end = min(num_frames, start + window_size)
        win = list(range(start, end))
        if windows and len(win) < max(2, overlap + 1):
            # Merge tiny trailing tail into previous window
            merged_start = max(0, num_frames - window_size)
            win = list(range(merged_start, num_frames))
            if win != windows[-1]:
                windows.append(win)
            break
        windows.append(win)
        if end == num_frames:
            break
        start += stride
    return windows


def stitch_windows(
    window_results: List[Dict],
    total_frames: int,
    conf_percentile: float = 30.0,
) -> Dict:
    """Align overlapping sliding-window predictions into one global frame via Sim(3)."""
    global_depths: Dict[int, np.ndarray] = {}
    global_confs: Dict[int, np.ndarray] = {}
    global_w2c: Dict[int, np.ndarray] = {}
    global_K: Dict[int, np.ndarray] = {}
    global_rgb: Dict[int, np.ndarray] = {}
    global_rgb_paths: Dict[int, str] = {}
    align_stats: List[Dict] = []

    def _store_frame(g_idx: int, depth, conf, w2c, K, rgb, rgb_path, is_center_better: bool):
        if g_idx not in global_depths or is_center_better:
            global_depths[g_idx] = depth.astype(np.float32)
            global_confs[g_idx] = conf.astype(np.float32)
            global_w2c[g_idx] = w2c.astype(np.float64)
            global_K[g_idx] = K.astype(np.float64)
            global_rgb[g_idx] = rgb
            global_rgb_paths[g_idx] = rgb_path

    # Seed with window 0
    w0 = window_results[0]
    for l_pos, g_idx in enumerate(w0["indices"]):
        _store_frame(
            g_idx,
            w0["depths"][l_pos],
            w0["confs"][l_pos],
            _to_4x4(w0["extrinsics"][l_pos]),
            w0["intrinsics"][l_pos],
            w0["rgbs"][l_pos],
            w0["rgb_paths"][l_pos],
            True,
        )

    for w_num in range(1, len(window_results)):
        wr = window_results[w_num]
        indices = wr["indices"]
        overlap_pairs = [(l_pos, g_idx) for l_pos, g_idx in enumerate(indices) if g_idx in global_depths]
        if not overlap_pairs:
            raise RuntimeError(f"Window {w_num} has no overlap with previously aligned frames")

        src_chunks, dst_chunks = [], []
        for l_pos, g_idx in overlap_pairs:
            loc_d = wr["depths"][l_pos]
            glb_d = global_depths[g_idx]
            if loc_d.shape != glb_d.shape:
                loc_d = cv2.resize(loc_d, (glb_d.shape[1], glb_d.shape[0]), interpolation=cv2.INTER_NEAREST)
            loc_c = wr["confs"][l_pos]
            glb_c = global_confs[g_idx]
            if loc_c.shape != glb_c.shape:
                loc_c = cv2.resize(loc_c, (glb_c.shape[1], glb_c.shape[0]), interpolation=cv2.INTER_NEAREST)

            loc_thr = np.percentile(loc_c[np.isfinite(loc_c)], conf_percentile)
            glb_thr = np.percentile(glb_c[np.isfinite(glb_c)], conf_percentile)
            valid = (
                np.isfinite(loc_d)
                & np.isfinite(glb_d)
                & (loc_d > 1e-4)
                & (glb_d > 1e-4)
                & (loc_c >= loc_thr)
                & (glb_c >= glb_thr)
            )
            pts_loc = backproject_frame(loc_d, wr["intrinsics"][l_pos], wr["extrinsics"][l_pos], valid, stride=6)
            pts_glb = backproject_frame(glb_d, global_K[g_idx], global_w2c[g_idx], valid, stride=6)
            if pts_loc.shape[0] >= 10 and pts_loc.shape[0] == pts_glb.shape[0]:
                src_chunks.append(pts_loc)
                dst_chunks.append(pts_glb)

        if src_chunks:
            src_all = np.concatenate(src_chunks, axis=0)
            dst_all = np.concatenate(dst_chunks, axis=0)
            scale, rot_a, trans_a, inlier_ratio = robust_umeyama_sim3(src_all, dst_all)
        else:
            # Fallback: align using overlapping camera centers only
            c_loc = np.array(
                [np.linalg.inv(_to_4x4(wr["extrinsics"][l_pos]))[:3, 3] for l_pos, _ in overlap_pairs]
            )
            c_glb = np.array(
                [np.linalg.inv(global_w2c[g_idx])[:3, 3] for _, g_idx in overlap_pairs]
            )
            scale, rot_a, trans_a = umeyama_sim3(c_loc, c_glb)
            inlier_ratio = 1.0

        align_stats.append(
            {
                "window": w_num,
                "overlap_frames": [g for _, g in overlap_pairs],
                "scale": round(scale, 5),
                "inlier_ratio": round(inlier_ratio, 4),
            }
        )

        mid = (len(indices) - 1) / 2.0
        for l_pos, g_idx in enumerate(indices):
            d_g, w2c_g = apply_sim3_to_frame(
                wr["depths"][l_pos], wr["extrinsics"][l_pos], scale, rot_a, trans_a
            )
            # Prefer frames closer to window center (less boundary drift)
            prefer_new = abs(l_pos - mid) < 0.35 * len(indices)
            _store_frame(
                g_idx,
                d_g,
                wr["confs"][l_pos],
                w2c_g,
                wr["intrinsics"][l_pos],
                wr["rgbs"][l_pos],
                wr["rgb_paths"][l_pos],
                prefer_new,
            )

    order = sorted(global_depths.keys())
    if len(order) != total_frames:
        missing = set(range(total_frames)) - set(order)
        raise RuntimeError(f"Missing aligned frames: {sorted(missing)}")

    # Ensure consistent spatial shape across frames
    target_h, target_w = global_depths[order[0]].shape
    depths, confs, extrinsics, intrinsics, rgbs, rgb_paths = [], [], [], [], [], []
    for i in order:
        d = global_depths[i]
        c = global_confs[i]
        K = global_K[i].copy()
        rgb = global_rgb[i]
        if d.shape != (target_h, target_w):
            sy = target_h / d.shape[0]
            sx = target_w / d.shape[1]
            d = cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            c = cv2.resize(c, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            K[0, :] *= sx
            K[1, :] *= sy
        if rgb.shape[:2] != (target_h, target_w):
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        depths.append(d)
        confs.append(c)
        extrinsics.append(global_w2c[i])
        intrinsics.append(K)
        rgbs.append(rgb)
        rgb_paths.append(global_rgb_paths[i])

    return {
        "depths": np.stack(depths, axis=0).astype(np.float32),
        "confs": np.stack(confs, axis=0).astype(np.float32),
        "extrinsics": np.stack(extrinsics, axis=0).astype(np.float64),
        "intrinsics": np.stack(intrinsics, axis=0).astype(np.float64),
        "rgbs": np.stack(rgbs, axis=0).astype(np.uint8),
        "rgb_paths": rgb_paths,
        "align_stats": align_stats,
    }


def _check_cuda_free_gb() -> float:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        free_bytes, _ = torch.cuda.mem_get_info()
        return free_bytes / (1024 ** 3)
    except Exception:
        return 0.0


def _pick_auto_da3_model(requested: str, auto_vram: bool) -> Tuple[str, Optional[float]]:
    free_gb = _check_cuda_free_gb()
    if not auto_vram or free_gb <= 0:
        return requested, free_gb if free_gb > 0 else None
    if "giant" in requested.lower() and free_gb < 9.0:
        print(f"[VRAM guard] Free VRAM={free_gb:.2f} GB < 9.0 GB; downgrading {requested} -> depth-anything/da3-base")
        return "depth-anything/da3-base", free_gb
    if "large" in requested.lower() and free_gb < 5.0:
        print(f"[VRAM guard] Free VRAM={free_gb:.2f} GB < 5.0 GB; downgrading {requested} -> depth-anything/da3-base")
        return "depth-anything/da3-base", free_gb
    if "base" in requested.lower() and free_gb < 1.8:
        print(f"[VRAM guard] Free VRAM={free_gb:.2f} GB < 1.8 GB; downgrading {requested} -> depth-anything/da3-small")
        return "depth-anything/da3-small", free_gb
    return requested, free_gb


def _load_rgb_uint8(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_da3_backend(
    image_paths: List[str],
    model_name: str = "depth-anything/da3-base",
    window_size: int = 0,
    overlap: int = 3,
    process_res: int = 504,
    auto_vram: bool = True,
    weight_bf16: bool = False,
    use_ray_pose: bool = False,
) -> Dict:
    """Run Depth Anything 3 with automatic bf16/fp16 autocast and sliding-window alignment."""
    import torch

    # PyTorch 2.16+ removed torch.jit.script, which DA3 utils/geometry.py decorates with.
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **kw: fn

    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise RuntimeError(
            "Depth Anything 3 is not installed in this venv.\n"
            "Install it with:\n"
            "  pip install --no-deps --no-build-isolation -e third_party/Depth-Anything-3"
        ) from exc

    t0 = time.time()
    chosen_model, free_gb = _pick_auto_da3_model(model_name, auto_vram)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(
        f"[DA3] Loading {chosen_model} on {device} "
        f"(free VRAM={free_gb or 0:.2f} GB, amp={amp_dtype}, weight_bf16={weight_bf16}, ray_pose={use_ray_pose})"
    )
    model = DepthAnything3.from_pretrained(chosen_model).to(device=device).eval()
    if weight_bf16 and device.type == "cuda" and use_bf16:
        # Cast heavy DINOv2 backbone to bf16 while keeping DPT/camera heads in fp32
        # with automatic fp32 cast hooks at module boundaries (saves ~570MB on da3-large).
        model.model.backbone.to(dtype=torch.bfloat16)

        def _cast_to_fp32(_mod, args):
            def _to_f32(x):
                if torch.is_tensor(x) and x.is_floating_point():
                    return x.float()
                if isinstance(x, (list, tuple)):
                    return type(x)(_to_f32(v) for v in x)
                return x
            return _to_f32(args)

        for attr in ("head", "cam_enc", "cam_dec"):
            sub = getattr(model.model, attr, None)
            if sub is not None:
                sub.register_forward_pre_hook(_cast_to_fp32)

        orig_prepare = model._prepare_model_inputs

        def _prepare_bf16(imgs_cpu, extrinsics, intrinsics):
            imgs, ex_t, in_t = orig_prepare(imgs_cpu, extrinsics, intrinsics)
            imgs = imgs.to(torch.bfloat16)
            return imgs, ex_t, in_t

        model._prepare_model_inputs = _prepare_bf16
        torch.cuda.empty_cache()

    windows = build_windows(len(image_paths), window_size=window_size, overlap=overlap)
    print(
        f"[DA3] Running {len(windows)} window(s) "
        f"(size={'global' if window_size <= 0 else window_size}, overlap={overlap}, process_res={process_res}) "
        f"over {len(image_paths)} frames"
    )

    window_results = []
    for w_i, idxs in enumerate(windows):
        sub_paths = [image_paths[i] for i in idxs]
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=amp_dtype):
                    pred = model.inference(sub_paths, process_res=process_res, use_ray_pose=use_ray_pose)
            else:
                pred = model.inference(sub_paths, process_res=process_res, use_ray_pose=use_ray_pose)

        depths = np.asarray(pred.depth, dtype=np.float32)
        if getattr(pred, "conf", None) is not None:
            confs = np.asarray(pred.conf, dtype=np.float32)
        else:
            confs = np.ones_like(depths, dtype=np.float32)
        extrinsics = np.asarray(pred.extrinsics, dtype=np.float64)
        intrinsics = np.asarray(pred.intrinsics, dtype=np.float64)

        proc_imgs = getattr(pred, "processed_images", None)
        rgbs = []
        for k, p in enumerate(sub_paths):
            if proc_imgs is not None:
                arr = np.asarray(proc_imgs[k])
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
                if arr.shape[:2] != depths[k].shape:
                    arr = cv2.resize(arr, (depths[k].shape[1], depths[k].shape[0]), interpolation=cv2.INTER_AREA)
                rgbs.append(arr)
            else:
                rgb = _load_rgb_uint8(p)
                if rgb.shape[:2] != depths[k].shape:
                    rgb = cv2.resize(rgb, (depths[k].shape[1], depths[k].shape[0]), interpolation=cv2.INTER_AREA)
                rgbs.append(rgb)

        window_results.append(
            {
                "indices": idxs,
                "depths": depths,
                "confs": confs,
                "extrinsics": extrinsics,
                "intrinsics": intrinsics,
                "rgbs": rgbs,
                "rgb_paths": sub_paths,
            }
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  - window {w_i + 1}/{len(windows)} done (frames {idxs[0]}..{idxs[-1]}, shape={depths.shape})")

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
    )
    stitched = stitch_windows(window_results, total_frames=len(image_paths))
    stitched["meta"] = {
        "backend": "da3",
        "model_name": chosen_model,
        "window_size": window_size,
        "overlap": overlap,
        "process_res": process_res,
        "weight_bf16": weight_bf16,
        "use_ray_pose": use_ray_pose,
        "num_windows": len(windows),
        "scale_unit": "relative",
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "align_stats": stitched.pop("align_stats"),
    }
    return stitched


def run_vggt_backend(
    image_paths: List[str],
    model_name: str = "facebook/VGGT-1B",
    window_size: int = 6,
    overlap: int = 2,
) -> Dict:
    """Optional VGGT-1B backend (needs ~5.5GB+ free VRAM in bf16 with small windows)."""
    import torch

    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    except ImportError as exc:
        raise RuntimeError(
            "VGGT is not installed in this venv.\n"
            "Install it with:\n"
            "  pip install --no-deps git+https://github.com/facebookresearch/vggt.git"
        ) from exc

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[VGGT] Loading {model_name} on {device} (dtype={dtype})")
    model = VGGT.from_pretrained(model_name).to(device=device, dtype=dtype).eval()
    windows = build_windows(len(image_paths), window_size=window_size, overlap=overlap)

    window_results = []
    for w_i, idxs in enumerate(windows):
        sub_paths = [image_paths[i] for i in idxs]
        imgs = load_and_preprocess_images(sub_paths).to(device=device, dtype=dtype)
        with torch.inference_mode():
            with (torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else contextlib.nullcontext()):
                preds = model(imgs)
        pose_enc = preds["pose_enc"]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, imgs.shape[-2:])
        depths = preds["depth"].squeeze(0).squeeze(-1).float().cpu().numpy()
        confs = preds.get("depth_conf")
        confs_np = (
            confs.squeeze(0).float().cpu().numpy()
            if confs is not None
            else np.ones_like(depths, dtype=np.float32)
        )
        ext_np = extrinsic.squeeze(0).float().cpu().numpy()
        int_np = intrinsic.squeeze(0).float().cpu().numpy()
        rgbs = [
            np.clip(
                (imgs[k].float().cpu().numpy().transpose(1, 2, 0) * 255.0), 0, 255
            ).astype(np.uint8)
            for k in range(len(sub_paths))
        ]
        window_results.append(
            {
                "indices": idxs,
                "depths": depths,
                "confs": confs_np,
                "extrinsics": ext_np,
                "intrinsics": int_np,
                "rgbs": rgbs,
                "rgb_paths": sub_paths,
            }
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  - window {w_i + 1}/{len(windows)} done (frames {idxs[0]}..{idxs[-1]})")

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
    )
    stitched = stitch_windows(window_results, total_frames=len(image_paths))
    stitched["meta"] = {
        "backend": "vggt",
        "model_name": model_name,
        "window_size": window_size,
        "overlap": overlap,
        "num_windows": len(windows),
        "scale_unit": "relative",
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "align_stats": stitched.pop("align_stats"),
    }
    return stitched


def save_scene_npz(scene: Dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        depths=scene["depths"].astype(np.float32),
        confs=scene["confs"].astype(np.float32),
        extrinsics=scene["extrinsics"].astype(np.float64),
        intrinsics=scene["intrinsics"].astype(np.float64),
        rgbs=scene["rgbs"].astype(np.uint8),
        rgb_paths=np.array(scene["rgb_paths"], dtype=object),
        meta_json=np.array([json.dumps(scene.get("meta", {}), ensure_ascii=False)], dtype=object),
    )


def load_scene_npz(npz_path: Path) -> Dict:
    data = np.load(str(npz_path), allow_pickle=True)
    meta = json.loads(str(data["meta_json"][0])) if "meta_json" in data else {}
    return {
        "depths": data["depths"].astype(np.float32),
        "confs": data["confs"].astype(np.float32),
        "extrinsics": data["extrinsics"].astype(np.float64),
        "intrinsics": data["intrinsics"].astype(np.float64),
        "rgbs": data["rgbs"].astype(np.uint8),
        "rgb_paths": [str(x) for x in data["rgb_paths"].tolist()],
        "meta": meta,
    }
