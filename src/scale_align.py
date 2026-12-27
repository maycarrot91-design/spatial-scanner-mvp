"""Stage 2.5: Optional AprilTag metric scale calibration and ground/up-axis leveling."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def calibrate_scale_with_apriltag(
    scene: Dict,
    tag_size_meters: float,
    tag_family: str = "tag36h11",
) -> Tuple[Dict, Dict]:
    """Scale scene depths & camera translations using a printed AprilTag of known edge length."""
    try:
        from pupil_apriltags import Detector
    except ImportError as exc:
        raise RuntimeError(
            "pupil-apriltags is required for --apriltag-size calibration.\n"
            "Install it with: pip install pupil-apriltags"
        ) from exc

    detector = Detector(families=tag_family, nthreads=4, quad_decimate=1.0)
    rgbs = scene["rgbs"]
    depths = scene["depths"]
    intrinsics = scene["intrinsics"]
    extrinsics = scene["extrinsics"]

    edge_estimates: List[float] = []
    detections_count = 0

    for i in range(rgbs.shape[0]):
        gray = cv2.cvtColor(rgbs[i], cv2.COLOR_RGB2GRAY)
        tags = detector.detect(gray)
        if not tags:
            continue
        K = intrinsics[i]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        d = depths[i]
        h, w = d.shape

        for tag in tags:
            corners = np.asarray(tag.corners, dtype=np.float64)  # (4, 2) ordered around perimeter
            pts_c = []
            valid = True
            for u, v in corners:
                ui, vi = int(round(u)), int(round(v))
                if ui < 1 or vi < 1 or ui >= w - 1 or vi >= h - 1:
                    valid = False
                    break
                patch = d[vi - 1 : vi + 2, ui - 1 : ui + 2]
                good = patch[np.isfinite(patch) & (patch > 1e-4)]
                if good.size == 0:
                    valid = False
                    break
                z = float(np.median(good))
                pts_c.append([(u - cx) * z / fx, (v - cy) * z / fy, z])
            if not valid:
                continue
            pts_c_arr = np.asarray(pts_c)
            edges = [np.linalg.norm(pts_c_arr[(k + 1) % 4] - pts_c_arr[k]) for k in range(4)]
            edge_estimates.extend([e for e in edges if e > 1e-4])
            detections_count += 1

    if not edge_estimates:
        return scene, {"applied": False, "reason": "No valid AprilTag detected in keyframes"}

    measured_edge = float(np.median(edge_estimates))
    scale_factor = float(tag_size_meters / measured_edge)
    iqr_ratio = float(
        (np.percentile(edge_estimates, 75) - np.percentile(edge_estimates, 25)) / measured_edge
    )

    scene["depths"] = scene["depths"] * scale_factor
    new_ext = extrinsics.copy()
    for i in range(new_ext.shape[0]):
        c2w = np.linalg.inv(new_ext[i])
        c2w[:3, 3] *= scale_factor
        new_ext[i] = np.linalg.inv(c2w)
    scene["extrinsics"] = new_ext
    scene.setdefault("meta", {})["scale_unit"] = "meters"
    scene["meta"]["apriltag_scale_factor"] = round(scale_factor, 6)

    info = {
        "applied": True,
        "tag_family": tag_family,
        "tag_size_meters": tag_size_meters,
        "detections": detections_count,
        "measured_edge_unscaled": round(measured_edge, 5),
        "scale_factor": round(scale_factor, 6),
        "edge_iqr_ratio": round(iqr_ratio, 4),
    }
    return scene, info


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / (np.linalg.norm(v_from) + 1e-12)
    b = v_to / (np.linalg.norm(v_to) + 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis) + 1e-12
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64
    )
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def level_scene_to_camera_up(scene: Dict, target_up: Tuple[float, float, float] = (0.0, 1.0, 0.0)) -> Dict:
    """Rotate world so average camera up vector (-camera_Y in OpenCV) aligns with target_up."""
    cam_ups = []
    cam_centers = []
    for ext in scene["extrinsics"]:
        c2w = np.linalg.inv(ext)
        cam_ups.append(-c2w[:3, 1])  # OpenCV camera +Y points down
        cam_centers.append(c2w[:3, 3])
    avg_up = np.mean(cam_ups, axis=0)
    rot_align = _rotation_between_vectors(avg_up, np.asarray(target_up, dtype=np.float64))
    origin = np.mean(cam_centers, axis=0)

    new_ext = []
    for ext in scene["extrinsics"]:
        c2w = np.linalg.inv(ext)
        c2w_new = np.eye(4, dtype=np.float64)
        c2w_new[:3, :3] = rot_align @ c2w[:3, :3]
        c2w_new[:3, 3] = rot_align @ (c2w[:3, 3] - origin)
        new_ext.append(np.linalg.inv(c2w_new))
    scene["extrinsics"] = np.stack(new_ext, axis=0)
    return scene
