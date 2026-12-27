"""Stage 1: Video/image ingestion with blur rejection and optical-flow parallax gating."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _round_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 1:
        return max(1, value)
    return max(multiple, int(round(value / multiple) * multiple))


def compute_frame_stats(gray: np.ndarray, eval_max_side: int = 640) -> Tuple[float, float, float]:
    """Return (sharpness, overexposed_ratio, gray_std) at normalized evaluation scale."""
    h, w = gray.shape[:2]
    scale = min(1.0, eval_max_side / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(
            gray,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    overexp = float(np.mean(gray >= 242))
    std = float(np.std(gray))
    return sharp, overexp, std


def compute_sharpness(gray: np.ndarray, eval_max_side: int = 640) -> float:
    """Variance of Laplacian computed at a normalized scale for fair comparisons."""
    sharp, _, _ = compute_frame_stats(gray, eval_max_side=eval_max_side)
    return sharp


def compute_flow_parallax(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    eval_max_side: int = 640,
) -> Tuple[float, int]:
    """Return (median displacement normalized by width, tracked feature count)."""
    h, w = prev_gray.shape[:2]
    scale = min(1.0, eval_max_side / max(h, w))
    if scale < 1.0:
        size = (max(16, int(w * scale)), max(16, int(h * scale)))
        prev_small = cv2.resize(prev_gray, size, interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_gray, size, interpolation=cv2.INTER_AREA)
    else:
        prev_small, curr_small = prev_gray, curr_gray

    pts = cv2.goodFeaturesToTrack(
        prev_small, maxCorners=400, qualityLevel=0.01, minDistance=8, blockSize=7
    )
    if pts is None or len(pts) < 12:
        # Textureless region: signal high change so caller falls back to frame-gap gating
        return 1.0, 0

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_small,
        curr_small,
        pts,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if nxt is None or status is None:
        return 1.0, 0

    mask = status.reshape(-1) == 1
    if mask.sum() < 8:
        return 1.0, int(mask.sum())

    disp = np.linalg.norm(nxt[mask] - pts[mask], axis=-1).reshape(-1)
    norm_disp = float(np.median(disp) / max(1, prev_small.shape[1]))
    return norm_disp, int(mask.sum())


def resize_frame(
    img: np.ndarray, max_side: int = 756, align_multiple: int = 14
) -> Tuple[np.ndarray, float, float]:
    """Resize preserving aspect ratio with dimensions divisible by align_multiple."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    new_w = _round_to_multiple(int(round(w * scale)), align_multiple)
    new_h = _round_to_multiple(int(round(h * scale)), align_multiple)
    if new_w == w and new_h == h:
        return img, 1.0, 1.0
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return resized, new_w / w, new_h / h


def _uniform_subsample_indices(n: int, k: int) -> List[int]:
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def extract_from_video(
    video_path: Path,
    out_dir: Path,
    max_keyframes: int = 48,
    max_side: int = 756,
    min_parallax: float = 0.04,
    max_frame_gap_sec: float = 1.0,
    min_frame_gap_sec: float = 0.15,
    sharpness_window: int = 5,
    align_multiple: int = 14,
    save_highres: bool = False,
    min_sharp_ratio: float = 0.45,
    max_overexp_ratio: float = 0.50,
    min_gray_std: float = 22.0,
    max_bridge_gap_sec: float = 2.5,
) -> Dict:
    """Extract sharp, well-spaced keyframes from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    min_gap = max(1, int(round(fps * min_frame_gap_sec)))
    max_gap = max(min_gap + 1, int(round(fps * max_frame_gap_sec)))

    rgb_dir = out_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    hr_dir = out_dir / "highres"
    if save_highres:
        hr_dir.mkdir(parents=True, exist_ok=True)

    # First pass: select candidate frames using parallax gating + local sharpness peak
    candidates: List[Dict] = []
    buffer: List[Tuple[int, float, float, float, int, np.ndarray]] = []
    last_gray: Optional[np.ndarray] = None
    last_kept_idx = -max_gap
    frame_idx = 0

    def _flush_buffer() -> None:
        nonlocal last_gray, last_kept_idx
        if not buffer:
            return
        # Prefer sharp frames that are not blown out white
        best = max(buffer, key=lambda item: item[2] * max(0.05, 1.0 - item[6]))
        b_idx, b_ts, b_sharp, b_disp, b_tracks, b_frame, b_overexp, b_std = best
        candidates.append(
            {
                "source_frame": b_idx,
                "timestamp_sec": round(b_ts, 4),
                "sharpness": round(b_sharp, 2),
                "overexp_ratio": round(b_overexp, 4),
                "gray_std": round(b_std, 2),
                "parallax": round(b_disp, 4),
                "tracked_pts": b_tracks,
                "frame": b_frame,
            }
        )
        last_gray = cv2.cvtColor(b_frame, cv2.COLOR_BGR2GRAY)
        last_kept_idx = b_idx
        buffer.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ts = frame_idx / fps

        if last_gray is None:
            sharp, overexp, std = compute_frame_stats(gray)
            buffer.append((frame_idx, ts, sharp, 1.0, 0, frame, overexp, std))
            if len(buffer) >= max(1, sharpness_window):
                _flush_buffer()
        else:
            gap = frame_idx - last_kept_idx
            if gap < min_gap:
                frame_idx += 1
                continue

            if buffer:
                sharp, overexp, std = compute_frame_stats(gray)
                disp, tracks = compute_flow_parallax(last_gray, gray)
                buffer.append((frame_idx, ts, sharp, disp, tracks, frame, overexp, std))
                if len(buffer) >= max(1, sharpness_window):
                    _flush_buffer()
            else:
                disp, tracks = compute_flow_parallax(last_gray, gray)
                if disp >= min_parallax or gap >= max_gap:
                    sharp, overexp, std = compute_frame_stats(gray)
                    buffer.append((frame_idx, ts, sharp, disp, tracks, frame, overexp, std))
                    if sharpness_window <= 1:
                        _flush_buffer()

        frame_idx += 1

    cap.release()
    if buffer:
        _flush_buffer()

    if not candidates:
        raise RuntimeError(f"No keyframes could be extracted from {video_path}")

    # Filter blurry, overexposed (white blowout), and blank/textureless frames
    med_sharp = float(np.median([c["sharpness"] for c in candidates]))
    sharp_floor = max(12.0, min_sharp_ratio * med_sharp)
    dropped_blur = dropped_overexp = dropped_blank = 0
    filtered = []
    for c in candidates:
        if c["overexp_ratio"] > max_overexp_ratio:
            dropped_overexp += 1
            continue
        if c["gray_std"] < min_gray_std:
            dropped_blank += 1
            continue
        if c["sharpness"] < sharp_floor:
            dropped_blur += 1
            continue
        filtered.append(c)

    min_keep = min(len(candidates), max(8, int(round(0.45 * len(candidates)))))
    if len(filtered) >= min_keep:
        kept_frames = filtered
    else:
        print(
            f"  [filter] strict filter left only {len(filtered)}/{len(candidates)} frames; "
            f"falling back to top {min_keep} by quality score"
        )
        ranked = sorted(
            candidates,
            key=lambda c: c["sharpness"] * max(0.05, 1.0 - c["overexp_ratio"]),
            reverse=True,
        )[:min_keep]
        kept_frames = sorted(ranked, key=lambda c: c["source_frame"])

    # Temporal-bridge guarantee: prevent filtering from creating huge gaps (e.g. doorways/hallways)
    bridged = 0
    if max_bridge_gap_sec > 0 and kept_frames:
        kept_ids = {c["source_frame"] for c in kept_frames}
        merged = list(kept_frames)
        merged.sort(key=lambda c: c["timestamp_sec"])
        extras = []
        # Check gaps between consecutive kept frames and video ends
        def _pick_best_in_range(t_lo: float, t_hi: float) -> Optional[Dict]:
            pool = [c for c in candidates if t_lo < c["timestamp_sec"] < t_hi and c["source_frame"] not in kept_ids]
            if not pool:
                return None
            return max(pool, key=lambda c: c["sharpness"] * max(0.05, 1.0 - c["overexp_ratio"]))

        i = 0
        while i < len(merged) - 1:
            t_a = merged[i]["timestamp_sec"]
            t_b = merged[i + 1]["timestamp_sec"]
            if t_b - t_a > max_bridge_gap_sec:
                best = _pick_best_in_range(t_a + 0.3, t_b - 0.3)
                if best is not None:
                    merged.insert(i + 1, best)
                    kept_ids.add(best["source_frame"])
                    extras.append(best)
                    bridged += 1
                    continue
            i += 1
        kept_frames = sorted(merged, key=lambda c: c["source_frame"])

    print(
        f"  [filter] candidates={len(candidates)} -> kept={len(kept_frames)} "
        f"(dropped blur={dropped_blur}, overexp={dropped_overexp}, blank={dropped_blank}, bridged={bridged}; "
        f"sharp_floor={sharp_floor:.1f}, max_overexp={max_overexp_ratio:.2f}, min_std={min_gray_std:.1f})"
    )
    candidates = kept_frames

    # Subsample evenly if exceeding max_keyframes (keeps first and last frame)
    keep_indices = _uniform_subsample_indices(len(candidates), max_keyframes)
    selected = [candidates[i] for i in keep_indices]

    records = []
    for out_i, item in enumerate(selected):
        raw_frame = item.pop("frame")
        resized, sx, sy = resize_frame(raw_frame, max_side=max_side, align_multiple=align_multiple)
        name = f"{out_i:04d}.jpg"
        out_path = rgb_dir / name
        cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        hr_path_str = None
        if save_highres:
            hr_path = hr_dir / f"{out_i:04d}.jpg"
            cv2.imwrite(str(hr_path), raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            hr_path_str = str(hr_path.resolve())
        records.append(
            {
                "index": out_i,
                "path": str(out_path.resolve()),
                "highres_path": hr_path_str,
                "width": int(resized.shape[1]),
                "height": int(resized.shape[0]),
                "orig_width": int(raw_frame.shape[1]),
                "orig_height": int(raw_frame.shape[0]),
                "scale_x": round(sx, 6),
                "scale_y": round(sy, 6),
                **item,
            }
        )

    manifest = {
        "source": str(video_path.resolve()),
        "source_type": "video",
        "fps": round(fps, 3),
        "total_source_frames": total_frames or frame_idx,
        "median_sharpness": round(med_sharp, 2),
        "filter_stats": {
            "sharp_floor": round(sharp_floor, 2),
            "min_sharp_ratio": min_sharp_ratio,
            "max_overexp_ratio": max_overexp_ratio,
            "min_gray_std": min_gray_std,
            "dropped_blur": dropped_blur,
            "dropped_overexp": dropped_overexp,
            "dropped_blank": dropped_blank,
        },
        "num_keyframes": len(records),
        "max_side": max_side,
        "align_multiple": align_multiple,
        "frames": records,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def extract_from_image_dir(
    image_dir: Path,
    out_dir: Path,
    max_keyframes: int = 48,
    max_side: int = 756,
    align_multiple: int = 14,
    save_highres: bool = False,
) -> Dict:
    """Ingest a folder of images, resize cleanly, compute sharpness stats, and write manifest."""
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(paths) < 2:
        raise RuntimeError(f"Need at least 2 images in {image_dir}, found {len(paths)}")

    keep = _uniform_subsample_indices(len(paths), max_keyframes)
    chosen = [paths[i] for i in keep]

    rgb_dir = out_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    hr_dir = out_dir / "highres"
    if save_highres:
        hr_dir.mkdir(parents=True, exist_ok=True)

    records = []
    sharp_list = []
    for out_i, src_path in enumerate(chosen):
        img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp = compute_sharpness(gray)
        sharp_list.append(sharp)
        resized, sx, sy = resize_frame(img, max_side=max_side, align_multiple=align_multiple)
        out_path = rgb_dir / f"{out_i:04d}.jpg"
        cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        hr_path_str = None
        if save_highres:
            hr_path = hr_dir / f"{out_i:04d}.jpg"
            cv2.imwrite(str(hr_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
            hr_path_str = str(hr_path.resolve())
        records.append(
            {
                "index": len(records),
                "path": str(out_path.resolve()),
                "highres_path": hr_path_str,
                "source_file": src_path.name,
                "width": int(resized.shape[1]),
                "height": int(resized.shape[0]),
                "orig_width": int(img.shape[1]),
                "orig_height": int(img.shape[0]),
                "scale_x": round(sx, 6),
                "scale_y": round(sy, 6),
                "sharpness": round(sharp, 2),
            }
        )

    if len(records) < 2:
        raise RuntimeError(f"Fewer than 2 readable images found in {image_dir}")

    manifest = {
        "source": str(image_dir.resolve()),
        "source_type": "image_dir",
        "total_source_frames": len(paths),
        "median_sharpness": round(float(np.median(sharp_list)), 2) if sharp_list else 0.0,
        "num_keyframes": len(records),
        "max_side": max_side,
        "align_multiple": align_multiple,
        "frames": records,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def extract_keyframes(input_path: Path, out_dir: Path, **kwargs) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if input_path.is_dir():
        return extract_from_image_dir(
            input_path,
            out_dir,
            max_keyframes=kwargs.get("max_keyframes", 48),
            max_side=kwargs.get("max_side", 756),
            align_multiple=kwargs.get("align_multiple", 14),
            save_highres=kwargs.get("save_highres", False),
        )
    if input_path.is_file():
        return extract_from_video(input_path, out_dir, **kwargs)
    raise FileNotFoundError(f"Input path does not exist: {input_path}")
