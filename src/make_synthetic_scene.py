"""Generate a synthetic textured indoor room (RGB + exact depth + poses) for offline pipeline testing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def _look_at_w2c(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV camera frame: +Z forward, +X right, +Y down."""
    fwd = target - eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    r_c2w = np.stack([right, down, fwd], axis=1)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = r_c2w
    c2w[:3, 3] = eye
    return np.linalg.inv(c2w)


def _intersect_aabb(
    ro: np.ndarray, rd: np.ndarray, bmin: np.ndarray, bmax: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized ray-AABB intersection. Returns (t_hit, normal) for exterior boxes."""
    inv = np.where(np.abs(rd) > 1e-8, 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8), 1e12)
    t1 = (bmin - ro) * inv
    t2 = (bmax - ro) * inv
    tmin_v = np.minimum(t1, t2)
    tmax_v = np.maximum(t1, t2)
    t_enter = np.max(tmin_v, axis=-1)
    t_exit = np.min(tmax_v, axis=-1)
    hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter > 0.05)
    t_hit = np.where(hit, t_enter, np.inf)
    axis = np.argmax(tmin_v, axis=-1)
    normal = np.zeros_like(rd)
    for ax in range(3):
        m = hit & (axis == ax)
        normal[m, ax] = -np.sign(rd[m, ax])
    return t_hit, normal


def _render_room_frame(
    w: int, h: int, K: np.ndarray, w2c: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Ray-cast a textured 4m x 2.6m x 4m room with a table and colorful tabletop props."""
    c2w = np.linalg.inv(w2c)
    ro = c2w[:3, 3]

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dc = np.stack(
        [(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1
    )
    rd = dc @ c2w[:3, :3].T  # world rays (z_cam == 1 before normalization, so t == depth_z!)

    best_t = np.full((h, w), np.inf, dtype=np.float64)
    best_col = np.full((h, w, 3), 0.7, dtype=np.float64)
    best_n = np.zeros((h, w, 3), dtype=np.float64)

    # Room interior bounds: X in [-2, 2], Y in [0, 2.6] (Y-up in world!), Z in [-2, 2]
    planes = [
        (1, 0.0, 1.0, "floor"),      # floor y=0
        (1, 2.6, -1.0, "ceiling"),   # ceiling y=2.6
        (0, -2.0, 1.0, "wall_x0"),
        (0, 2.0, -1.0, "wall_x1"),
        (2, -2.0, 1.0, "wall_z0"),
        (2, 2.0, -1.0, "wall_z1"),
    ]
    for ax, val, n_sign, kind in planes:
        denom = rd[..., ax]
        valid = denom * n_sign < -1e-6
        t = np.where(valid, (val - ro[ax]) / np.where(valid, denom, -1.0), np.inf)
        m = (t > 0.05) & (t < best_t)
        if not np.any(m):
            continue
        t_safe = np.where(m, t, 0.0)
        p = ro + t_safe[..., None] * rd
        best_t = np.where(m, t, best_t)
        n = np.zeros((h, w, 3))
        n[..., ax] = n_sign
        best_n = np.where(m[..., None], n, best_n)

        if kind == "floor":
            checker = ((np.floor(p[..., 0] * 2) + np.floor(p[..., 2] * 2)) % 2) == 0
            col = np.where(checker[..., None], np.array([0.62, 0.49, 0.36]), np.array([0.52, 0.40, 0.29]))
        elif kind == "ceiling":
            col = np.array([0.90, 0.90, 0.88])
        elif kind.startswith("wall_x"):
            stripe = np.sin(p[..., 2] * 4.0) * 0.03
            col = np.array([0.82, 0.80, 0.76]) + stripe[..., None]
        else:
            col = np.array([0.74, 0.80, 0.84])
        best_col = np.where(m[..., None], col, best_col)

    # Interior boxes: table top, 4 legs, and 2 colorful tabletop objects
    boxes: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [
        (np.array([-0.55, 0.70, -0.35]), np.array([0.55, 0.76, 0.35]), np.array([0.46, 0.29, 0.16])),
        (np.array([-0.50, 0.0, -0.30]), np.array([-0.44, 0.70, -0.24]), np.array([0.32, 0.20, 0.12])),
        (np.array([0.44, 0.0, -0.30]), np.array([0.50, 0.70, -0.24]), np.array([0.32, 0.20, 0.12])),
        (np.array([-0.50, 0.0, 0.24]), np.array([-0.44, 0.70, 0.30]), np.array([0.32, 0.20, 0.12])),
        (np.array([0.44, 0.0, 0.24]), np.array([0.50, 0.70, 0.30]), np.array([0.32, 0.20, 0.12])),
        # Tabletop box 1 (red) & box 2 (teal)
        (np.array([-0.22, 0.76, -0.10]), np.array([0.00, 1.02, 0.12]), np.array([0.85, 0.26, 0.24])),
        (np.array([0.12, 0.76, -0.16]), np.array([0.32, 1.16, 0.04]), np.array([0.18, 0.65, 0.68])),
        # Room corner bookshelf / cabinet
        (np.array([1.20, 0.0, -1.95]), np.array([1.95, 1.80, -1.55]), np.array([0.38, 0.44, 0.50])),
    ]
    for bmin, bmax, color in boxes:
        t_box, n_box = _intersect_aabb(ro, rd, bmin, bmax)
        m = t_box < best_t
        if np.any(m):
            best_t = np.where(m, t_box, best_t)
            best_n = np.where(m[..., None], n_box, best_n)
            best_col = np.where(m[..., None], color, best_col)

    # Simple directional shading from overhead lamp
    light_dir = np.array([0.25, 0.92, 0.30])
    light_dir /= np.linalg.norm(light_dir)
    shade = 0.45 + 0.55 * np.clip(np.sum(best_n * light_dir, axis=-1), 0.0, 1.0)
    rgb = np.clip(best_col * shade[..., None] * 255.0, 0, 255).astype(np.uint8)
    depth = np.where(np.isfinite(best_t), best_t, 0.0).astype(np.float32)
    return rgb, depth


def generate_synthetic_scene(
    out_dir: Path, num_frames: int = 16, width: int = 336, height: int = 252, add_noise: bool = True
) -> Dict:
    """Create synthetic RGB keyframes + ground-truth scene.npz for offline verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir = out_dir / "keyframes" / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)

    fx = fy = float(width) * 0.9
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    target = np.array([0.0, 0.85, 0.0], dtype=np.float64)
    rng = np.random.default_rng(7)

    rgbs, depths, confs, extrinsics, intrinsics, rgb_paths = [], [], [], [], [], []
    for i in range(num_frames):
        theta = 2.0 * math.pi * i / num_frames
        radius = 1.55
        eye = np.array([radius * math.cos(theta), 1.45 + 0.12 * math.sin(2 * theta), radius * math.sin(theta)])
        w2c = _look_at_w2c(eye, target, up)
        rgb, depth = _render_room_frame(width, height, K, w2c)
        if add_noise:
            depth = np.clip(depth + rng.normal(0.0, 0.004, size=depth.shape).astype(np.float32), 0.0, 20.0)
        conf = np.ones_like(depth, dtype=np.float32) * 0.9

        p = rgb_dir / f"{i:04d}.jpg"
        cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        rgbs.append(rgb)
        depths.append(depth)
        confs.append(conf)
        extrinsics.append(w2c)
        intrinsics.append(K.copy())
        rgb_paths.append(str(p.resolve()))

    manifest = {
        "source": "synthetic_room",
        "source_type": "synthetic",
        "num_keyframes": num_frames,
        "frames": [
            {"index": i, "path": rgb_paths[i], "width": width, "height": height}
            for i in range(num_frames)
        ],
    }
    (out_dir / "keyframes" / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    return {
        "depths": np.stack(depths, axis=0),
        "confs": np.stack(confs, axis=0),
        "extrinsics": np.stack(extrinsics, axis=0),
        "intrinsics": np.stack(intrinsics, axis=0),
        "rgbs": np.stack(rgbs, axis=0),
        "rgb_paths": rgb_paths,
        "meta": {
            "backend": "synthetic",
            "scale_unit": "meters",
            "room_bounds_expected": [[-2, 0, -2], [2, 2.6, 2]],
        },
    }
