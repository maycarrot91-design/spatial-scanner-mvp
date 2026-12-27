"""Cross-session / multi-room registration & merging using 2D-3D ORB/AKAZE matching + RANSAC Sim(3)."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.depth_refine import filter_depth_edges
from src.geometry_backends import apply_sim3_to_frame, robust_umeyama_sim3


def _backproject_pts(
    uvs: np.ndarray, depth: np.ndarray, K: np.ndarray, w2c: np.ndarray, edge_mask: np.ndarray | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Backproject float pixel coords (M, 2) to 3D world points, skipping depth-edge pixels."""
    h, w = depth.shape
    m_cnt = uvs.shape[0]
    pts_w = np.zeros((m_cnt, 3), dtype=np.float64)
    valid = np.zeros((m_cnt,), dtype=bool)
    c2w = np.linalg.inv(w2c)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for k in range(m_cnt):
        ui, vi = int(round(uvs[k, 0])), int(round(uvs[k, 1]))
        if ui < 1 or vi < 1 or ui >= w - 1 or vi >= h - 1:
            continue
        if edge_mask is not None and not bool(edge_mask[vi, ui]):
            continue
        patch = depth[vi - 1 : vi + 2, ui - 1 : ui + 2]
        good = patch[np.isfinite(patch) & (patch > 1e-4)]
        if good.size == 0:
            continue
        z = float(np.median(good))
        pc = np.array([(uvs[k, 0] - cx) * z / fx, (uvs[k, 1] - cy) * z / fy, z], dtype=np.float64)
        pts_w[k] = c2w[:3, :3] @ pc + c2w[:3, 3]
        valid[k] = True
    return pts_w, valid


def _resize_scene_to(scene: Dict, target_h: int, target_w: int) -> Dict:
    n, h, w = scene["depths"].shape
    if (h, w) == (target_h, target_w):
        return scene
    sy = target_h / float(h)
    sx = target_w / float(w)
    depths = np.stack([cv2.resize(scene["depths"][i], (target_w, target_h), interpolation=cv2.INTER_NEAREST) for i in range(n)])
    confs = np.stack([cv2.resize(scene["confs"][i], (target_w, target_h), interpolation=cv2.INTER_LINEAR) for i in range(n)])
    rgbs = np.stack([cv2.resize(scene["rgbs"][i], (target_w, target_h), interpolation=cv2.INTER_AREA) for i in range(n)])
    Ks = scene["intrinsics"].copy()
    Ks[:, 0, :] *= sx
    Ks[:, 1, :] *= sy
    out = dict(scene)
    out["depths"] = depths
    out["confs"] = confs
    out["rgbs"] = rgbs
    out["intrinsics"] = Ks
    return out


def align_and_merge_sessions(
    ref_scene: Dict,
    new_scene: Dict,
    max_new_probe_frames: int = 24,
    ratio_thresh: float = 0.78,
) -> Tuple[Dict, Dict, List[Tuple[int, int]]]:
    """Register new_scene into ref_scene coordinate frame via 2D feature matches lifted to 3D Sim(3).

    Returns (merged_scene, merge_stats, overlap_pairs_in_merged).
    """
    t0 = time.time()
    n_ref = ref_scene["rgbs"].shape[0]
    n_new = new_scene["rgbs"].shape[0]

    # SIFT gives far better scale/viewpoint invariance than ORB for cross-session room overlap
    det = cv2.SIFT_create(nfeatures=1500)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ref_edges = filter_depth_edges(ref_scene["depths"], grad_rel_thresh=0.055)
    new_edges = filter_depth_edges(new_scene["depths"], grad_rel_thresh=0.055)

    ref_feats = []
    for i in range(n_ref):
        g = cv2.cvtColor(ref_scene["rgbs"][i], cv2.COLOR_RGB2GRAY)
        kp, des = det.detectAndCompute(g, None)
        ref_feats.append((kp, des))

    probe_count = min(n_new, max_new_probe_frames)
    src_pts_all, dst_pts_all = [], []
    matched_pairs: List[Tuple[int, int, int]] = []

    for i_new in range(probe_count):
        g_new = cv2.cvtColor(new_scene["rgbs"][i_new], cv2.COLOR_RGB2GRAY)
        kp_new, des_new = det.detectAndCompute(g_new, None)
        if des_new is None or len(kp_new) < 20:
            continue

        best_inliers = 0
        best_j = -1
        best_s, best_d = None, None
        for j_ref in range(n_ref):
            kp_ref, des_ref = ref_feats[j_ref]
            if des_ref is None or len(kp_ref) < 20:
                continue
            matches = bf.knnMatch(des_new, des_ref, k=2)
            good = [m[0] for m in matches if len(m) == 2 and m[0].distance < ratio_thresh * m[1].distance]
            if len(good) < 18:
                continue
            uv_new = np.array([kp_new[m.queryIdx].pt for m in good], dtype=np.float64)
            uv_ref = np.array([kp_ref[m.trainIdx].pt for m in good], dtype=np.float64)
            # Geometric 2D check with Fundamental matrix RANSAC
            _, f_mask = cv2.findFundamentalMat(uv_new, uv_ref, cv2.FM_RANSAC, 2.5, 0.99)
            if f_mask is None:
                continue
            keep = f_mask.ravel() == 1
            if keep.sum() < 16:
                continue
            p_new, v_new = _backproject_pts(uv_new[keep], new_scene["depths"][i_new], new_scene["intrinsics"][i_new], new_scene["extrinsics"][i_new], edge_mask=new_edges[i_new])
            p_ref, v_ref = _backproject_pts(uv_ref[keep], ref_scene["depths"][j_ref], ref_scene["intrinsics"][j_ref], ref_scene["extrinsics"][j_ref], edge_mask=ref_edges[j_ref])
            ok = v_new & v_ref
            if ok.sum() > best_inliers:
                best_inliers = int(ok.sum())
                best_j = j_ref
                best_s = p_new[ok]
                best_d = p_ref[ok]

        if best_j >= 0 and best_inliers >= 35:
            src_pts_all.append(best_s)
            dst_pts_all.append(best_d)
            matched_pairs.append((best_j, i_new, best_inliers))

    if not src_pts_all:
        raise RuntimeError(
            "Could not find sufficient high-confidence visual overlap (>=35 inliers) between previous room and new video."
        )

    # Sort matches by count and prioritize strongest overlapping frame pairs
    src_cat = np.concatenate(src_pts_all, axis=0)
    dst_cat = np.concatenate(dst_pts_all, axis=0)
    scale, rot_a, trans_a, inlier_ratio = robust_umeyama_sim3(src_cat, dst_cat, iters=400)

    # Transform entire new_scene into ref_scene coordinate frame
    new_depths = np.empty_like(new_scene["depths"], dtype=np.float32)
    new_exts = np.empty_like(new_scene["extrinsics"], dtype=np.float64)
    for i in range(n_new):
        d_g, e_g = apply_sim3_to_frame(
            new_scene["depths"][i], new_scene["extrinsics"][i], scale, rot_a, trans_a
        )
        new_depths[i] = d_g
        new_exts[i] = e_g

    aligned_new = dict(new_scene)
    aligned_new["depths"] = new_depths
    aligned_new["extrinsics"] = new_exts

    # Match resolution to ref_scene before concatenating
    th, tw = ref_scene["depths"].shape[1], ref_scene["depths"].shape[2]
    aligned_new = _resize_scene_to(aligned_new, th, tw)

    merged = {
        "depths": np.concatenate([ref_scene["depths"], aligned_new["depths"]], axis=0),
        "confs": np.concatenate([ref_scene["confs"], aligned_new["confs"]], axis=0),
        "extrinsics": np.concatenate([ref_scene["extrinsics"], aligned_new["extrinsics"]], axis=0),
        "intrinsics": np.concatenate([ref_scene["intrinsics"], aligned_new["intrinsics"]], axis=0),
        "rgbs": np.concatenate([ref_scene["rgbs"], aligned_new["rgbs"]], axis=0),
        "rgb_paths": list(ref_scene["rgb_paths"]) + list(aligned_new["rgb_paths"]),
        "meta": {
            "backend": "merged_multi_session",
            "ref_frames": n_ref,
            "new_frames": n_new,
            "scale_unit": ref_scene.get("meta", {}).get("scale_unit", "relative"),
        },
    }
    overlap_pairs_merged = [(j_ref, n_ref + i_new) for j_ref, i_new, _ in matched_pairs]
    stats = {
        "matched_frame_pairs": len(matched_pairs),
        "top_matches": matched_pairs[:8],
        "total_3d_corrs": int(src_cat.shape[0]),
        "sim3_scale": round(scale, 5),
        "sim3_inlier_ratio": round(inlier_ratio, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    merged["meta"]["merge_stats"] = stats
    return merged, stats, overlap_pairs_merged
