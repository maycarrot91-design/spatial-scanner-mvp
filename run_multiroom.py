#!/usr/bin/env python3
"""v5 Multi-Room & High-Precision Pipeline:
- Unifies median intrinsics (removes focal breathing)
- Joint PyTorch Sim(3) Point-to-Plane + Normal Bundle Optimization (fixes shifted/tilted double walls)
- RANSAC Floor + Manhattan wall-axis leveling (walls snap parallel to X/Z axes)
- Optional cross-session SIFT 2D-3D registration & merge into previous room model
- Exposure-equalized high-res xatlas UV texture baking across all sessions
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import open3d as o3d

from src.depth_refine import refine_scene_depths
from src.fuse_mesh import fuse_scene_to_mesh
from src.geometry_backends import load_scene_npz, run_da3_backend, save_scene_npz
from src.global_ba import (
    level_to_floor_and_manhattan,
    optimize_sim3_multiview,
    unify_intrinsics_median,
)
from src.keyframes import extract_keyframes
from src.session_merge import align_and_merge_sessions
from src.texture_bake import bake_uv_texture


def _detect_loop_pairs_sift(scene, min_gap: int = 8, max_pairs: int = 24, ratio: float = 0.76) -> List[Tuple[int, int]]:
    import cv2

    n = scene["rgbs"].shape[0]
    det = cv2.SIFT_create(nfeatures=800)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    feats = []
    for i in range(n):
        g = cv2.cvtColor(scene["rgbs"][i], cv2.COLOR_RGB2GRAY)
        feats.append(det.detectAndCompute(g, None))
    pairs = []
    for i in range(n):
        kp1, d1 = feats[i]
        if d1 is None or len(kp1) < 25:
            continue
        for j in range(i + min_gap, n):
            kp2, d2 = feats[j]
            if d2 is None or len(kp2) < 25:
                continue
            ms = bf.knnMatch(d1, d2, k=2)
            good = [m[0] for m in ms if len(m) == 2 and m[0].distance < ratio * m[1].distance]
            if len(good) >= 28:
                pairs.append((len(good), i, j))
    pairs.sort(reverse=True)
    return [(i, j) for _, i, j in pairs[:max_pairs]]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v5 Sim(3)-BA + Manhattan + Multi-Room pipeline")
    p.add_argument("--input", type=Path, help="New video file to reconstruct.")
    p.add_argument("--scene-npz", type=Path, help="Reuse existing scene.npz instead of running DA3.")
    p.add_argument("--ref-scene", type=Path, help="Previous room scene.npz to merge into.")
    p.add_argument("--ref-manifest", type=Path, help="Previous room keyframes/manifest.json.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-keyframes", type=int, default=64)
    p.add_argument("--window-size", type=int, default=18, help="DA3 window size (0 = global).")
    p.add_argument("--overlap", type=int, default=6)
    p.add_argument("--process-res", type=int, default=504)
    p.add_argument("--weight-bf16", action="store_true", help="Cast DA3 backbone to bf16 to fit more global frames in 8GB VRAM.")
    p.add_argument("--model-name", type=str, default="depth-anything/da3-base")
    p.add_argument("--max-bridge-gap", type=float, default=2.2)
    p.add_argument("--voxel-div", type=float, default=300.0)
    p.add_argument("--min-cluster-ratio", type=float, default=0.02)
    p.add_argument("--tex-size", type=int, default=2048)
    p.add_argument("--bake-triangles", type=int, default=100000)
    p.add_argument("--skip-bake", action="store_true")
    p.add_argument("--outer-iters", type=int, default=4)
    return p.parse_args()


def main() -> int:
    t_start = time.time()
    args = parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = out_dir / "scene.npz"
    manifest_paths: List[Path] = []

    if args.scene_npz is not None:
        print(f"[1/5] Loading scene: {args.scene_npz}")
        scene = load_scene_npz(args.scene_npz.resolve())
        cand_mf = args.scene_npz.resolve().parent / "keyframes" / "manifest.json"
        if cand_mf.is_file():
            manifest_paths.append(cand_mf)
    else:
        assert args.input is not None, "Provide --input or --scene-npz"
        print(f"[1/5] Extracting bridged keyframes from {args.input} ...")
        kf_dir = out_dir / "keyframes"
        manifest = extract_keyframes(
            args.input.resolve(),
            kf_dir,
            max_keyframes=args.max_keyframes,
            max_side=560,
            min_parallax=0.04,
            min_sharp_ratio=0.45,
            max_overexp_ratio=0.45,
            min_gray_std=22.0,
            max_bridge_gap_sec=args.max_bridge_gap,
            save_highres=True,
        )
        manifest_paths.append(kf_dir / "manifest.json")
        img_paths = [f["path"] for f in manifest["frames"]]
        print(f"  -> Kept {len(img_paths)} keyframes (median sharpness={manifest['median_sharpness']})")

        print(f"[2/5] Running DA3 ({args.model_name}, window={args.window_size}, overlap={args.overlap}) ...")
        scene = run_da3_backend(
            img_paths,
            model_name=args.model_name,
            window_size=args.window_size,
            overlap=args.overlap,
            process_res=args.process_res,
            auto_vram=True,
            weight_bf16=args.weight_bf16,
        )
        save_scene_npz(scene, scene_path)
        print(f"  -> DA3 meta: {json.dumps(scene['meta'], ensure_ascii=False)}")

    # Unify focal length & detect intra-session loop closures
    scene, k_stats = unify_intrinsics_median(scene)
    print(f"[2.5] Unified median K: {k_stats}")
    loop_pairs = _detect_loop_pairs_sift(scene)
    print(f"[2.6] Detected {len(loop_pairs)} SIFT loop-closure pairs")

    # Optimize per-session Sim(3) geometry BEFORE merging (fixes monocular drift & double walls)
    scene, ba_stats = optimize_sim3_multiview(
        scene,
        extra_pairs=loop_pairs,
        outer_iters=args.outer_iters,
        inner_steps=25,
    )
    scene.setdefault("meta", {})["k_stats"] = k_stats
    scene["meta"]["sim3_ba"] = ba_stats
    print(f"[2.7] Intra-session Sim(3) BA: {json.dumps(ba_stats, ensure_ascii=False)}")

    # Cross-session multi-room merge if --ref-scene provided
    if args.ref_scene is not None:
        print(f"[3/5] Merging into reference room: {args.ref_scene} ...")
        ref_scene = load_scene_npz(args.ref_scene.resolve())
        ref_mf = args.ref_manifest or (args.ref_scene.resolve().parent / "keyframes" / "manifest.json")
        if ref_mf.is_file():
            manifest_paths = [ref_mf.resolve()] + manifest_paths
        n_ref = ref_scene["rgbs"].shape[0]
        scene, merge_stats, ov_pairs = align_and_merge_sessions(ref_scene, scene)
        print(f"  -> SIFT 2D-3D Sim(3) coarse align: {json.dumps(merge_stats, ensure_ascii=False)}")
        # Jointly refine new frames tightly against anchored reference room (+ gentle gravity horizon prior)
        joint_ba_pairs = ov_pairs + [(n_ref + a, n_ref + b) for a, b in loop_pairs]
        scene, jba_stats = optimize_sim3_multiview(
            scene,
            extra_pairs=joint_ba_pairs,
            outer_iters=5,
            inner_steps=25,
            anchor_indices=list(range(n_ref)),
            gravity_weight=0.05,
        )
        scene["meta"]["joint_sim3_ba"] = jba_stats
        print(f"  -> Joint multi-room Sim(3) BA: {json.dumps(jba_stats, ensure_ascii=False)}")

    # Filter flying pixels & multi-view inconsistencies across unified scene
    scene, ref_stats = refine_scene_depths(scene, grad_rel_thresh=0.08, rel_tol=0.065)
    scene.setdefault("meta", {})["depth_refine"] = ref_stats
    print(f"[3.5] Depth refine: {json.dumps(ref_stats, ensure_ascii=False)}")

    # When merging into an already Manhattan-leveled reference room, keep its locked floor & X/Z axes!
    if args.ref_scene is None:
        scene, lvl_stats = level_to_floor_and_manhattan(scene)
        scene["meta"]["manhattan_level"] = lvl_stats
        print(f"[3.8] Floor/Manhattan leveling: {json.dumps(lvl_stats, ensure_ascii=False)}")
    else:
        scene["meta"]["manhattan_level"] = {"applied": False, "reason": "preserved leveled reference room frame"}
        print("[3.8] Preserving locked Manhattan frame of reference room.")
    save_scene_npz(scene, scene_path)

    print("[4/5] Fusing unified TSDF VoxelBlockGrid...")
    report = fuse_scene_to_mesh(
        scene,
        out_dir / "mesh",
        preset="room",
        conf_percentile=20.0,
        voxel_div=args.voxel_div,
        smooth_iters=2,
        min_cluster_ratio=args.min_cluster_ratio,
        target_triangles=400000,
    )
    print(json.dumps(report["mesh"], indent=2, ensure_ascii=False))

    if not args.skip_bake:
        print(f"[5/5] Baking exposure-equalized {args.tex_size}x{args.tex_size} UV texture...")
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
            manifest_paths=manifest_paths,
            tex_size=args.tex_size,
            exposure_eq=True,
        )
        print("  -> Bake stats:", json.dumps(bake_stats, indent=2, ensure_ascii=False))

    print(f"TOTAL ELAPSED: {time.time() - t_start:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
