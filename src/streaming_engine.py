"""Real-time incremental 3D reconstruction engine (Route A: Phone Capture + PC Streaming).

Reuses `_load_da3_model` (bf16 backbone + fp32 head + _safe_align) from
`src/sfm_da3_pipeline.py` and Open3D tensor `VoxelBlockGrid` TSDF fusion +
`_clean_mesh` / `_save_glb` from `src/fuse_mesh.py`.
"""

from __future__ import annotations

import gc
import json
import struct
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import open3d as o3d
import torch

from src.fuse_mesh import _clean_mesh, _save_glb
from src.sfm_da3_pipeline import _load_da3_model

_GL_TO_CV_DIAG = np.diag([1.0, -1.0, -1.0, 1.0])


def normalize_pose_to_w2c(pose_4x4: np.ndarray, convention: str) -> np.ndarray:
    """Convert an incoming 4x4 camera pose into OpenCV world-to-camera (w2c)."""
    m = np.asarray(pose_4x4, dtype=np.float64).reshape(4, 4)
    conv = (convention or "opencv_w2c").lower().strip()
    if conv == "opencv_w2c":
        return m.copy()
    if conv == "opencv_c2w":
        return np.linalg.inv(m)
    if conv == "opengl_c2w":
        # OpenGL/WebXR/ARCore camera (+X right, +Y up, -Z forward) -> OpenCV (+X right, +Y down, +Z forward)
        c2w_cv = m @ _GL_TO_CV_DIAG
        return np.linalg.inv(c2w_cv)
    raise ValueError(f"Unsupported pose_convention: {convention}")


def _to_4x4(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr.copy()
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    raise ValueError(f"Expected (3,4) or (4,4) matrix, got {arr.shape}")


def _flying_pixel_mask(depth: np.ndarray, grad_thresh: float = 0.14) -> np.ndarray:
    """Return True for stable interior depth pixels (reject depth discontinuity edges)."""
    log_d = np.log(np.maximum(np.nan_to_num(depth, nan=1e-4, posinf=1e-4, neginf=1e-4), 1e-4)).astype(
        np.float32
    )
    gx = cv2.Sobel(log_d, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(log_d, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    mag = np.sqrt(gx * gx + gy * gy)
    return mag < float(grad_thresh)


class StreamingReconstructor:
    """Incremental DA3 + Open3D VoxelBlockGrid TSDF reconstructor."""

    def __init__(
        self,
        model_name: str = "depth-anything/da3-base",
        process_res: int = 392,
        voxel_size: float = 0.025,
        depth_trunc: float = 5.0,
        window_size: int = 4,
        conf_thresh: float = 0.08,
        out_root: Path = Path("data/live_sessions"),
    ) -> None:
        self.model_name = model_name
        self.process_res = int(process_res)
        self.voxel_size = float(voxel_size)
        self.depth_trunc = float(depth_trunc)
        self.window_size = max(2, int(window_size))
        self.conf_thresh = float(conf_thresh)
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        print(f"[StreamingEngine] Loading {model_name} (bf16 backbone, fp32 head) ...")
        t0 = time.time()
        self.da3_model, self.device = _load_da3_model(model_name, weight_bf16=True)
        self.amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        print(f"[StreamingEngine] Model ready on {self.device} in {time.time() - t0:.2f}s")

        self.session_id: str = ""
        self.session_dir: Path = self.out_root
        self.frames_dir: Path = self.out_root
        self.mesh_dir: Path = self.out_root
        self.vbg: Optional[o3d.t.geometry.VoxelBlockGrid] = None
        self.frames: List[Dict] = []
        self.latencies_ms: List[float] = []
        self.last_point_count: int = 0
        self.last_vram_gb: float = 0.0
        self.last_mode: str = "idle"
        self.reset_session()

    def release_gpu(self) -> None:
        """Temporarily free DA3 model VRAM so Phase-2 v9 refinement gets maximum GPU memory."""
        with self._lock:
            if self.da3_model is not None:
                del self.da3_model
                self.da3_model = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            print("[StreamingEngine] Released DA3 GPU memory for Phase-2 refinement")

    def _ensure_model(self) -> None:
        if self.da3_model is None:
            print(f"[StreamingEngine] Reloading {self.model_name} ...")
            self.da3_model, self.device = _load_da3_model(self.model_name, weight_bf16=True)

    def _anchor_scale_depth(
        self,
        pred_depth: np.ndarray,
        pred_conf: np.ndarray,
        anchors: Optional[List[List[float]]],
        prev_depth: Optional[np.ndarray] = None,
        prev_pred_depth: Optional[np.ndarray] = None,
        prev_pred_conf: Optional[np.ndarray] = None,
    ) -> tuple[float, str]:
        """Stabilize posed-mode live depth scale via ARCore metric anchors or overlap continuity."""
        hd, wd = pred_depth.shape
        # Priority 1: ARCore Depth API / sparse point cloud metric anchors
        if anchors is not None and len(anchors) >= 10:
            arr = np.asarray(anchors, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 3:
                u = np.clip((arr[:, 0] * wd).astype(int), 0, wd - 1)
                v = np.clip((arr[:, 1] * hd).astype(int), 0, hd - 1)
                z_gt = arr[:, 2]
                z_pr = pred_depth[v, u]
                c_pr = pred_conf[v, u]
                ok = (
                    np.isfinite(z_gt)
                    & (z_gt > 0.20)
                    & (z_gt < self.depth_trunc)
                    & np.isfinite(z_pr)
                    & (z_pr > 0.05)
                    & (c_pr > 0.05)
                )
                if int(ok.sum()) >= 8:
                    s = float(np.clip(np.median(z_gt[ok] / z_pr[ok]), 0.2, 5.0))
                    return s, "arcore_anchors"

        # Priority 2: Inter-frame overlap depth continuity (prevents 0.2x~2.0x pure-rotation jitter!)
        if (
            prev_depth is not None
            and prev_pred_depth is not None
            and prev_pred_conf is not None
            and prev_depth.shape == prev_pred_depth.shape
        ):
            ok = (
                np.isfinite(prev_depth)
                & np.isfinite(prev_pred_depth)
                & (prev_depth > 0.20)
                & (prev_pred_depth > 0.20)
                & (prev_pred_conf > 0.10)
            )
            if int(ok.sum()) >= 200:
                s = float(np.clip(np.median(prev_depth[ok] / prev_pred_depth[ok]), 0.35, 2.8))
                return s, "overlap_cont"

        return 1.0, "raw"

    def _new_vbg(self) -> o3d.t.geometry.VoxelBlockGrid:
        # block_resolution=8 keeps thin indoor walls packed tightly (~1.23 GB max RAM on CPU)
        return o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
            attr_channels=((1,), (1,), (3,)),
            voxel_size=float(self.voxel_size),
            block_resolution=8,
            block_count=120000,
            device=o3d.core.Device("CPU:0"),
        )

    def reset_session(self) -> Dict:
        with self._lock:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            self.session_id = f"scan_{ts}"
            self.session_dir = self.out_root / self.session_id
            self.frames_dir = self.session_dir / "frames"
            self.mesh_dir = self.session_dir / "mesh"
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            self.mesh_dir.mkdir(parents=True, exist_ok=True)

            self.vbg = self._new_vbg()
            self.frames = []
            self.latencies_ms = []
            self.last_point_count = 0
            self.last_mode = "idle"
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return {"session_id": self.session_id, "status": "reset"}

    def _integrate_single(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        rgb: np.ndarray,
        K: np.ndarray,
        w2c: np.ndarray,
    ) -> None:
        d = np.asarray(depth, dtype=np.float32).copy()
        c = np.asarray(conf, dtype=np.float32)
        h, w = d.shape
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

        edge_ok = _flying_pixel_mask(d, grad_thresh=0.14)
        bad = (~np.isfinite(d)) | (d < 0.15) | (d > self.depth_trunc) | (c < self.conf_thresh) | (~edge_ok)
        d[bad] = 0.0
        if not np.any(d > 0.0):
            return

        depth_t = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(d, dtype=np.float32)))
        color_t = o3d.t.geometry.Image(
            o3d.core.Tensor(np.ascontiguousarray(rgb.astype(np.float32) / 255.0))
        )
        K_tensor = o3d.core.Tensor(np.ascontiguousarray(K, dtype=np.float64))
        ext_tensor = o3d.core.Tensor(np.ascontiguousarray(w2c, dtype=np.float64))
        trunc_voxel_mult = 4.0
        frustum = self.vbg.compute_unique_block_coordinates(
            depth_t, K_tensor, ext_tensor, 1.0, float(self.depth_trunc), trunc_voxel_mult
        )
        self.vbg.integrate(
            frustum, depth_t, color_t, K_tensor, ext_tensor, 1.0, float(self.depth_trunc), trunc_voxel_mult
        )

    def _run_da3(
        self,
        paths: List[str],
        extrinsics: Optional[np.ndarray] = None,
        intrinsics: Optional[np.ndarray] = None,
    ):
        self._ensure_model()
        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=self.amp_dtype):
                    return self.da3_model.inference(
                        paths,
                        extrinsics=extrinsics,
                        intrinsics=intrinsics,
                        align_to_input_ext_scale=extrinsics is not None,
                        process_res=self.process_res,
                    )
            return self.da3_model.inference(
                paths,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                align_to_input_ext_scale=extrinsics is not None,
                process_res=self.process_res,
            )

    def _align_unposed_window(
        self,
        pred_exts: np.ndarray,
        pred_depths: np.ndarray,
        pred_confs: np.ndarray,
        sub_frames: List[Dict],
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Align unposed window overlap frames (sub_frames[:-1]) to stored global poses."""
        overlap_n = len(sub_frames) - 1
        loc_c2ws = [np.linalg.inv(_to_4x4(pred_exts[k])) for k in range(len(sub_frames))]

        # 1. Rotation via SO(3) Procrustes/SVD averaging over camera orientations
        M = np.zeros((3, 3), dtype=np.float64)
        for k in range(overlap_n):
            c_glb = sub_frames[k]["c2w"]
            c_loc = loc_c2ws[k]
            M += c_glb[:3, :3] @ c_loc[:3, :3].T
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1.0
            R = U @ Vt

        # 2. Scale via median pixelwise depth ratio on the last overlap frame
        ref = sub_frames[overlap_n - 1]
        prev_d = ref.get("depth")
        cur_d = pred_depths[overlap_n - 1]
        cur_c = pred_confs[overlap_n - 1]
        scale = None
        if prev_d is not None and prev_d.shape == cur_d.shape:
            ok = (prev_d > 0.15) & (cur_d > 0.15) & (cur_c > 0.10) & np.isfinite(prev_d) & np.isfinite(cur_d)
            if int(ok.sum()) >= 200:
                raw_s = float(np.median(prev_d[ok] / cur_d[ok]))
                if np.isfinite(raw_s) and raw_s > 1e-4:
                    scale = float(np.clip(raw_s, 0.3, 3.0))

        if scale is None:
            if overlap_n >= 2:
                c_loc_pts = np.array([loc_c2ws[k][:3, 3] for k in range(overlap_n)])
                c_glb_pts = np.array([sub_frames[k]["c2w"][:3, 3] for k in range(overlap_n)])
                d_loc = float(np.median(np.linalg.norm(c_loc_pts - c_loc_pts.mean(0), axis=1)))
                d_glb = float(np.median(np.linalg.norm(c_glb_pts - c_glb_pts.mean(0), axis=1)))
                if d_loc > 1e-4 and d_glb > 1e-4:
                    scale = float(np.clip(d_glb / d_loc, 0.3, 3.0))
            if scale is None:
                scale = 1.0

        # 3. Translation matching overlap camera centers
        ts = [
            sub_frames[k]["c2w"][:3, 3] - scale * (R @ loc_c2ws[k][:3, 3])
            for k in range(overlap_n)
        ]
        t = np.mean(np.stack(ts, axis=0), axis=0)
        return scale, R, t

    def ingest_frame(
        self,
        jpeg_bytes: bytes,
        pose: Optional[np.ndarray],
        K: Optional[np.ndarray],
        pose_convention: str = "none",
        timestamp: float = 0.0,
        depth_anchors: Optional[List[List[float]]] = None,
    ) -> Dict:
        """Process one incoming JPEG frame (+ optional 6DoF pose, K, and metric depth anchors)."""
        t0 = time.time()
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid JPEG frame bytes")
        h_img, w_img = bgr.shape[:2]

        with self._lock:
            frame_id = len(self.frames)
            frame_path = self.frames_dir / f"frame_{frame_id:05d}.jpg"
            frame_path.write_bytes(jpeg_bytes)

            is_posed = pose is not None and K is not None and pose_convention != "none"
            w2c_in = normalize_pose_to_w2c(pose, pose_convention) if is_posed else None
            c2w_in = np.linalg.inv(w2c_in) if w2c_in is not None else None
            K_in = np.asarray(K, dtype=np.float64).reshape(3, 3).copy() if is_posed else None

            # Relocalization jump guard: keep frame & pose on disk for v9 offline BA, skip live TSDF smear
            is_jump = False
            if is_posed and len(self.frames) > 0:
                prev_good = next((pf for pf in reversed(self.frames) if pf.get("c2w") is not None), None)
                if prev_good is not None:
                    step_dist = float(np.linalg.norm(c2w_in[:3, 3] - prev_good["c2w"][:3, 3]))
                    if step_dist > 0.60:
                        is_jump = True

            rec: Dict = {
                "id": frame_id,
                "path": str(frame_path.resolve()),
                "timestamp": float(timestamp),
                "width": int(w_img),
                "height": int(h_img),
                "posed": bool(is_posed),
                "jump": bool(is_jump),
                "w2c": w2c_in,
                "c2w": c2w_in,
                "K": K_in,
                "depth_anchors": depth_anchors,
                "depth": None,
                "conf": None,
            }
            self.frames.append(rec)
            total = len(self.frames)

            if is_jump:
                return {
                    "status": "jump_skipped",
                    "frame_id": frame_id,
                    "total_frames": total,
                    "latency_ms": round((time.time() - t0) * 1000.0, 1),
                    "mode": "posed",
                    "vram_gb": round(self.last_vram_gb, 3),
                }

            if total == 1:
                self.last_mode = "posed" if is_posed else "unposed"
                return {
                    "status": "buffered",
                    "frame_id": frame_id,
                    "total_frames": total,
                    "latency_ms": round((time.time() - t0) * 1000.0, 1),
                    "mode": self.last_mode,
                    "vram_gb": round(self.last_vram_gb, 3),
                }

            clean_frames = [f for f in self.frames if not f.get("jump")]
            if len(clean_frames) < 2:
                return {
                    "status": "buffered",
                    "frame_id": frame_id,
                    "total_frames": total,
                    "latency_ms": round((time.time() - t0) * 1000.0, 1),
                    "mode": self.last_mode,
                    "vram_gb": round(self.last_vram_gb, 3),
                }

            sub_frames = clean_frames[-self.window_size :]
            sub_paths = [f["path"] for f in sub_frames]

            # Decide posed vs unposed for this window (requires all frames in window to have poses)
            window_posed = all(f["posed"] and f["w2c"] is not None and f["K"] is not None for f in sub_frames)
            scale_src = "raw"

            if window_posed:
                mode = "posed"
                sub_w2cs = np.stack([f["w2c"] for f in sub_frames], axis=0)
                sub_Ks = np.stack([f["K"] for f in sub_frames], axis=0)
                pred = self._run_da3(sub_paths, extrinsics=sub_w2cs, intrinsics=sub_Ks)
                depths = np.asarray(pred.depth, dtype=np.float32)
                # True DA3 confidence starts at 1.0 (see da3_streaming.py:293)
                confs = np.maximum(np.asarray(pred.conf, dtype=np.float32) - 1.0, 0.0)
                Ks_out = np.asarray(pred.intrinsics, dtype=np.float64)
                rgbs_out = np.asarray(pred.processed_images, dtype=np.uint8)

                if len(clean_frames) == 2:
                    s0, src0 = self._anchor_scale_depth(depths[0], confs[0], sub_frames[0].get("depth_anchors"))
                    s1, src1 = self._anchor_scale_depth(
                        depths[1], confs[1], sub_frames[1].get("depth_anchors"),
                        prev_depth=depths[0] * s0, prev_pred_depth=depths[0], prev_pred_conf=confs[0],
                    )
                    scale_src = src1 if src1 != "raw" else src0
                    for k, sk in ((0, s0), (1, s1)):
                        f = sub_frames[k]
                        d_s = depths[k] * float(sk)
                        f["depth"] = d_s
                        f["conf"] = confs[k]
                        f["K_proc"] = Ks_out[k]
                        self._integrate_single(d_s, confs[k], rgbs_out[k], Ks_out[k], f["w2c"])
                else:
                    new_k = len(sub_frames) - 1
                    prev_f = sub_frames[new_k - 1]
                    s_new, scale_src = self._anchor_scale_depth(
                        depths[new_k],
                        confs[new_k],
                        sub_frames[new_k].get("depth_anchors"),
                        prev_depth=prev_f.get("depth"),
                        prev_pred_depth=depths[new_k - 1],
                        prev_pred_conf=confs[new_k - 1],
                    )
                    f_new = sub_frames[new_k]
                    d_s = depths[new_k] * float(s_new)
                    f_new["depth"] = d_s
                    f_new["conf"] = confs[new_k]
                    f_new["K_proc"] = Ks_out[new_k]
                    self._integrate_single(d_s, confs[new_k], rgbs_out[new_k], Ks_out[new_k], f_new["w2c"])
            else:
                mode = "unposed"
                pred = self._run_da3(sub_paths)
                depths = np.asarray(pred.depth, dtype=np.float32)
                confs = np.maximum(np.asarray(pred.conf, dtype=np.float32) - 1.0, 0.0)
                Ks_out = np.asarray(pred.intrinsics, dtype=np.float64)
                exts_out = np.asarray(pred.extrinsics, dtype=np.float64)
                rgbs_out = np.asarray(pred.processed_images, dtype=np.uint8)

                if total == 2:
                    for k in range(2):
                        w2c_k = _to_4x4(exts_out[k])
                        c2w_k = np.linalg.inv(w2c_k)
                        sub_frames[k]["w2c"] = w2c_k
                        sub_frames[k]["c2w"] = c2w_k
                        sub_frames[k]["K_proc"] = Ks_out[k]
                        sub_frames[k]["depth"] = depths[k]
                        sub_frames[k]["conf"] = confs[k]
                        self._integrate_single(depths[k], confs[k], rgbs_out[k], Ks_out[k], w2c_k)
                else:
                    scale, R, t = self._align_unposed_window(exts_out, depths, confs, sub_frames)
                    new_k = len(sub_frames) - 1
                    loc_c2w = np.linalg.inv(_to_4x4(exts_out[new_k]))
                    glb_c2w = np.eye(4, dtype=np.float64)
                    glb_c2w[:3, :3] = R @ loc_c2w[:3, :3]
                    glb_c2w[:3, 3] = scale * (R @ loc_c2w[:3, 3]) + t
                    glb_w2c = np.linalg.inv(glb_c2w)
                    d_scaled = depths[new_k] * float(scale)

                    f_new = sub_frames[new_k]
                    f_new["w2c"] = glb_w2c
                    f_new["c2w"] = glb_c2w
                    f_new["K_proc"] = Ks_out[new_k]
                    f_new["depth"] = d_scaled
                    f_new["conf"] = confs[new_k]
                    self._integrate_single(d_scaled, confs[new_k], rgbs_out[new_k], Ks_out[new_k], glb_w2c)

            # Free older depth arrays beyond window_size to keep RAM low during long scans
            if total > self.window_size + 2:
                old = self.frames[total - self.window_size - 3]
                old["depth"] = None
                old["conf"] = None

            if self.device.type == "cuda":
                vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                self.last_vram_gb = max(vram_gb, peak_gb)
            else:
                self.last_vram_gb = 0.0

            latency_ms = (time.time() - t0) * 1000.0
            self.latencies_ms.append(latency_ms)
            self.last_mode = mode
            return {
                "status": "integrated",
                "frame_id": frame_id,
                "total_frames": total,
                "latency_ms": round(latency_ms, 1),
                "mode": mode,
                "scale_src": scale_src,
                "vram_gb": round(self.last_vram_gb, 3),
            }

    @staticmethod
    def _pack_sp3d(
        pts_raw: np.ndarray,
        cols_raw: Optional[np.ndarray],
        cam_arr: np.ndarray,
        max_points: int,
    ) -> bytes:
        """Subsample (pts, cols) uniformly to <= max_points and pack binary SP3D packet."""
        if pts_raw.shape[0] > max_points and max_points > 0:
            idx = np.linspace(0, pts_raw.shape[0] - 1, max_points, dtype=np.int64)
            pts_sel = pts_raw[idx]
            cols_sel = cols_raw[idx] if cols_raw is not None else None
        else:
            pts_sel = pts_raw
            cols_sel = cols_raw
        pts = np.ascontiguousarray(pts_sel, dtype=np.float32)
        if cols_sel is not None and cols_sel.shape[0] == pts.shape[0]:
            cols = np.ascontiguousarray(np.clip(cols_sel * 255.0, 0, 255).astype(np.uint8))
        else:
            cols = np.full((pts.shape[0], 3), 210, dtype=np.uint8)

        n_pts = int(pts.shape[0])
        n_cams = int(cam_arr.shape[0])
        if n_pts > 0:
            p_lo = np.percentile(pts, 2, axis=0)
            p_hi = np.percentile(pts, 98, axis=0)
            center = ((p_lo + p_hi) * 0.5).astype(np.float32)
            radius = float(max(np.linalg.norm(p_hi - p_lo) * 0.5, 0.5))
        elif n_cams > 0:
            center = cam_arr.mean(axis=0).astype(np.float32)
            radius = 2.0
        else:
            center = np.zeros(3, dtype=np.float32)
            radius = 2.0

        header = struct.pack(
            "<4sII4f",
            b"SP3D",
            n_pts,
            n_cams,
            float(center[0]),
            float(center[1]),
            float(center[2]),
            float(radius),
        )
        return header + pts.tobytes() + cols.tobytes() + cam_arr.tobytes()

    def _extract_raw_preview(self) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        cams = [f["c2w"][:3, 3] for f in self.frames if f.get("c2w") is not None]
        cam_arr = np.asarray(cams, dtype=np.float32) if cams else np.zeros((0, 3), dtype=np.float32)
        pts_raw = np.zeros((0, 3), dtype=np.float32)
        cols_raw: Optional[np.ndarray] = None
        try:
            pcd = self.vbg.extract_point_cloud(weight_threshold=1.0).to_legacy()
            pts_raw = np.asarray(pcd.points, dtype=np.float32)
            cols_raw = np.asarray(pcd.colors) if pcd.has_colors() else None
        except Exception:
            pass
        return pts_raw, cols_raw, cam_arr

    def get_preview_binaries(
        self, desktop_max: int = 45000, mobile_max: int = 16000
    ) -> tuple[bytes, bytes]:
        """Single-pass TSDF point cloud extraction returning (desktop_sp3d, mobile_sp3d)."""
        with self._lock:
            pts_raw, cols_raw, cam_arr = self._extract_raw_preview()
            self.last_point_count = int(pts_raw.shape[0])
            desktop_pkt = self._pack_sp3d(pts_raw, cols_raw, cam_arr, desktop_max)
            mobile_pkt = self._pack_sp3d(pts_raw, cols_raw, cam_arr, mobile_max)
            return desktop_pkt, mobile_pkt

    def get_preview_binary(self, max_points: int = 45000) -> bytes:
        """Pack live TSDF point cloud + camera trajectory into binary SP3D packet."""
        with self._lock:
            pts_raw, cols_raw, cam_arr = self._extract_raw_preview()
            pkt = self._pack_sp3d(pts_raw, cols_raw, cam_arr, max_points)
            self.last_point_count = min(int(pts_raw.shape[0]), max_points)
            return pkt

    def get_status(self) -> Dict:
        with self._lock:
            avg_ms = float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0
            return {
                "model": self.model_name,
                "process_res": self.process_res,
                "voxel_size": self.voxel_size,
                "depth_trunc": self.depth_trunc,
                "window_size": self.window_size,
                "session_id": self.session_id,
                "total_frames": len(self.frames),
                "avg_latency_ms": round(avg_ms, 1),
                "num_points": self.last_point_count,
                "vram_gb": round(self.last_vram_gb, 3),
                "mode": self.last_mode,
            }

    def save_snapshot_for_refine(self) -> Path:
        """Persist cameras.json (original-res K) and live pointcloud.ply so v9 refine can run anytime."""
        with self._lock:
            self.mesh_dir.mkdir(parents=True, exist_ok=True)
            cameras_json = self.mesh_dir / "cameras.json"
            cam_entries = []
            for f in self.frames:
                if f.get("c2w") is None or f.get("w2c") is None:
                    continue
                K_save = f.get("K") if f.get("K") is not None else f.get("K_proc")
                cam_entries.append(
                    {
                        "index": f["id"],
                        "rgb_path": f["path"],
                        "width": f["width"],
                        "height": f["height"],
                        "K": K_save.tolist() if K_save is not None else None,
                        "w2c": f["w2c"].tolist(),
                        "c2w": f["c2w"].tolist(),
                        "timestamp": f["timestamp"],
                        "jump": bool(f.get("jump", False)),
                    }
                )
            cameras_json.write_text(json.dumps({"frames": cam_entries}, indent=2), encoding="utf-8")

            pcd_ply = self.mesh_dir / "pointcloud.ply"
            try:
                pcd = self.vbg.extract_point_cloud(weight_threshold=1.0).to_legacy()
                if len(pcd.points) > 0:
                    o3d.io.write_point_cloud(str(pcd_ply), pcd)
            except Exception:
                pass
            return self.session_dir

    def finish_session(self, target_triangles: int = 180000) -> Dict:
        """Extract final cleaned TSDF mesh and export GLB, PLY, pointcloud, and cameras.json."""
        t0 = time.time()
        with self._lock:
            mesh = self.vbg.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
            if len(mesh.triangles) == 0:
                raise RuntimeError("No triangles extracted yet — capture more frames before finishing")

            mesh = _clean_mesh(
                mesh,
                min_cluster_ratio=0.002,
                smooth_iters=2,
                target_triangles=target_triangles,
            )
            pcd = self.vbg.extract_point_cloud(weight_threshold=1.0).to_legacy()

            mesh_glb = self.mesh_dir / "mesh.glb"
            mesh_ply = self.mesh_dir / "mesh.ply"
            pcd_ply = self.mesh_dir / "pointcloud.ply"
            cameras_json = self.mesh_dir / "cameras.json"

            _save_glb(mesh, mesh_glb)
            o3d.io.write_triangle_mesh(str(mesh_ply), mesh)
            o3d.io.write_point_cloud(str(pcd_ply), pcd)

            cam_entries = []
            for f in self.frames:
                if f.get("c2w") is None or f.get("w2c") is None:
                    continue
                K_save = f.get("K_proc") if f.get("K_proc") is not None else f.get("K")
                cam_entries.append(
                    {
                        "index": f["id"],
                        "rgb_path": f["path"],
                        "width": f["width"],
                        "height": f["height"],
                        "K": K_save.tolist() if K_save is not None else None,
                        "w2c": f["w2c"].tolist(),
                        "c2w": f["c2w"].tolist(),
                        "timestamp": f["timestamp"],
                    }
                )
            cameras_json.write_text(json.dumps({"frames": cam_entries}, indent=2), encoding="utf-8")

            glb_url = f"/outputs/{self.session_id}/mesh/mesh.glb"
            return {
                "session_id": self.session_id,
                "glb_url": glb_url,
                "glb_path": str(mesh_glb.resolve()),
                "glb_bytes": int(mesh_glb.stat().st_size),
                "vertices": int(len(mesh.vertices)),
                "triangles": int(len(mesh.triangles)),
                "pointcloud_points": int(len(pcd.points)),
                "num_frames": len(self.frames),
                "elapsed_sec": round(time.time() - t0, 2),
            }
