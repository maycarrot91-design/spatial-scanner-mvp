#!/usr/bin/env python3
"""End-to-end Phase 1 pure-RGB spatial scanning pipeline CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.depth_refine import refine_poses_icp, refine_scene_depths
from src.fuse_mesh import fuse_scene_to_mesh
from src.geometry_backends import (
    load_scene_npz,
    run_da3_backend,
    run_vggt_backend,
    save_scene_npz,
)
from src.keyframes import extract_keyframes
from src.make_synthetic_scene import generate_synthetic_scene
from src.scale_align import calibrate_scale_with_apriltag, level_scene_to_camera_up
from src.texture_bake import bake_uv_texture


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 1 pure-RGB indoor/object 3D scanning pipeline (8GB VRAM friendly)."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Input video file (.mp4/.mov/...) or image directory.")
    src.add_argument("--scene-npz", type=Path, help="Skip Stage 1-2 and fuse an existing scene.npz.")
    src.add_argument("--synthetic", action="store_true", help="Run offline end-to-end test on synthetic room.")

    p.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    p.add_argument("--preset", choices=["auto", "room", "object"], default="auto")

    # Stage 1: keyframes
    p.add_argument("--max-keyframes", type=int, default=40)
    p.add_argument("--max-side", type=int, default=560, help="Working image max side (multiple of 14 recommended).")
    p.add_argument("--min-parallax", type=float, default=0.04, help="Median optical-flow displacement / width.")
    p.add_argument("--min-sharp-ratio", type=float, default=0.45, help="Drop frames below ratio * median sharpness.")
    p.add_argument("--max-overexp", type=float, default=0.50, help="Drop frames with >ratio pixels >=242 gray.")
    p.add_argument("--min-gray-std", type=float, default=22.0, help="Drop blank/textureless wall frames.")
    p.add_argument("--save-highres", action="store_true", help="Keep original-res keyframes for Phase 2 baking.")

    # Stage 2: geometry
    p.add_argument("--backend", choices=["da3", "vggt"], default="da3")
    p.add_argument("--model-name", type=str, default="", help="Override HF model repo ID.")
    p.add_argument("--window-size", type=int, default=0, help="Frames per window (0 = single global window).")
    p.add_argument("--overlap", type=int, default=3, help="Overlap frames between consecutive windows.")
    p.add_argument("--process-res", type=int, default=504, help="DA3 processing resolution (multiple of 14).")
    p.add_argument("--weight-bf16", action="store_true", help="Cast DA3 weights to bf16 to cut VRAM ~50%.")
    p.add_argument("--use-ray-pose", action="store_true", help="Use DA3 ray-based pose decoding.")
    p.add_argument("--no-auto-vram", action="store_true", help="Disable automatic model downgrade on low VRAM.")

    # Stage 2.2: algorithmic refinement for casual handheld video
    p.add_argument("--refine-depth", action="store_true", help="Filter flying pixels and multi-view inconsistent depths.")
    p.add_argument("--depth-grad-thresh", type=float, default=0.08)
    p.add_argument("--mv-rel-tol", type=float, default=0.08)
    p.add_argument("--refine-poses", action="store_true", help="Run Open3D point-to-plane ICP PoseGraph refinement.")

    # Stage 2.5: metric scale & leveling
    p.add_argument("--apriltag-size", type=float, default=0.0, help="Physical AprilTag edge length in meters.")
    p.add_argument("--apriltag-family", type=str, default="tag36h11")
    p.add_argument("--level-ground", action="store_true", help="Align average camera up-vector to +Y.")

    # Stage 3: TSDF & mesh
    p.add_argument("--conf-percentile", type=float, default=25.0)
    p.add_argument("--voxel-size", type=float, default=None)
    p.add_argument("--voxel-div", type=float, default=None, help="Override voxels across scene diagonal (default 260 room / 300 object).")
    p.add_argument("--sdf-trunc", type=float, default=None)
    p.add_argument("--depth-trunc", type=float, default=None)
    p.add_argument("--target-triangles", type=int, default=350000)
    p.add_argument("--smooth-iters", type=int, default=2)
    p.add_argument("--min-cluster-ratio", type=float, default=0.01)

    # Stage 4: high-res UV texture baking
    p.add_argument("--bake-texture", action="store_true", help="Unwrap UVs with xatlas and bake sharp multi-view albedo.")
    p.add_argument("--tex-size", type=int, default=2048)
    p.add_argument("--manifest", type=Path, default=None, help="Optional keyframes/manifest.json for high-res baking.")
    p.add_argument("--bake-triangles", type=int, default=80000, help="Target triangle cap before xatlas UV unwrap.")

    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_npz_path = out_dir / "scene.npz"

    if args.synthetic:
        print("[1/3] Generating synthetic indoor room...")
        scene = generate_synthetic_scene(out_dir, num_frames=16)
        save_scene_npz(scene, scene_npz_path)
    elif args.scene_npz is not None:
        print(f"[1/3] Loading precomputed scene: {args.scene_npz}")
        scene = load_scene_npz(args.scene_npz.resolve())
    else:
        print(f"[1/3] Extracting keyframes from {args.input} ...")
        kf_dir = out_dir / "keyframes"
        manifest = extract_keyframes(
            args.input.resolve(),
            kf_dir,
            max_keyframes=args.max_keyframes,
            max_side=args.max_side,
            min_parallax=args.min_parallax,
            min_sharp_ratio=args.min_sharp_ratio,
            max_overexp_ratio=args.max_overexp,
            min_gray_std=args.min_gray_std,
            save_highres=args.save_highres,
        )
        image_paths = [f["path"] for f in manifest["frames"]]
        print(
            f"  -> Kept {len(image_paths)} keyframes "
            f"(median sharpness={manifest.get('median_sharpness')})"
        )

        print(f"[2/3] Running geometry backend: {args.backend} ...")
        if args.backend == "da3":
            model_name = args.model_name or "depth-anything/da3-base"
            scene = run_da3_backend(
                image_paths,
                model_name=model_name,
                window_size=args.window_size,
                overlap=args.overlap,
                process_res=args.process_res,
                auto_vram=not args.no_auto_vram,
                weight_bf16=args.weight_bf16,
                use_ray_pose=args.use_ray_pose,
            )
        else:
            model_name = args.model_name or "facebook/VGGT-1B"
            scene = run_vggt_backend(
                image_paths,
                model_name=model_name,
                window_size=min(args.window_size, 6),
                overlap=min(args.overlap, 2),
            )
        save_scene_npz(scene, scene_npz_path)
        print(f"  -> Saved {scene_npz_path} (meta={scene['meta']})")

    if args.refine_poses:
        print("[2.2] Refining camera poses via Open3D Point-to-Plane ICP PoseGraph...")
        scene, icp_stats = refine_poses_icp(scene)
        scene.setdefault("meta", {})["pose_refine"] = icp_stats
        print("  ->", json.dumps(icp_stats, ensure_ascii=False))
        save_scene_npz(scene, scene_npz_path)

    if args.refine_depth:
        print("[2.3] Filtering flying pixels and multi-view inconsistent depths...")
        scene, ref_stats = refine_scene_depths(
            scene,
            grad_rel_thresh=args.depth_grad_thresh,
            rel_tol=args.mv_rel_tol,
        )
        scene.setdefault("meta", {})["depth_refine"] = ref_stats
        print("  ->", json.dumps(ref_stats, ensure_ascii=False))
        save_scene_npz(scene, scene_npz_path)

    if args.apriltag_size > 0:
        print(f"[2.5] Calibrating metric scale via AprilTag ({args.apriltag_family}, {args.apriltag_size} m)...")
        scene, cal_info = calibrate_scale_with_apriltag(
            scene, tag_size_meters=args.apriltag_size, tag_family=args.apriltag_family
        )
        print("  ->", json.dumps(cal_info, ensure_ascii=False))
        save_scene_npz(scene, scene_npz_path)

    if args.level_ground:
        print("[2.5] Leveling scene to camera up-vector (+Y)...")
        scene = level_scene_to_camera_up(scene)
        save_scene_npz(scene, scene_npz_path)

    print("[3/3] Fusing TSDF volume and exporting mesh...")
    report = fuse_scene_to_mesh(
        scene,
        out_dir / "mesh",
        preset=args.preset,
        conf_percentile=args.conf_percentile,
        voxel_size=args.voxel_size,
        voxel_div=args.voxel_div,
        sdf_trunc=args.sdf_trunc,
        depth_trunc=args.depth_trunc,
        target_triangles=args.target_triangles,
        smooth_iters=args.smooth_iters,
        min_cluster_ratio=args.min_cluster_ratio,
    )
    print(json.dumps(report["mesh"], indent=2, ensure_ascii=False))

    if args.bake_texture:
        print(f"[4/4] Baking {args.tex_size}x{args.tex_size} UV texture from high-res keyframes...")
        import open3d as o3d

        mesh_for_bake = Path(report["outputs"]["ply"])
        if report["mesh"]["clean_triangles"] > args.bake_triangles:
            m = o3d.io.read_triangle_mesh(str(mesh_for_bake))
            m = m.simplify_quadric_decimation(target_number_of_triangles=int(args.bake_triangles))
            m.remove_degenerate_triangles()
            m.remove_unreferenced_vertices()
            m.compute_vertex_normals()
            mesh_for_bake = out_dir / "mesh" / "mesh_bake_base.ply"
            o3d.io.write_triangle_mesh(str(mesh_for_bake), m)
            print(f"  -> Decimated for fast UV unwrap: {len(m.triangles)} tris")

        manifest_p = args.manifest.resolve() if args.manifest else (out_dir / "keyframes" / "manifest.json")
        if not manifest_p.is_file() and args.scene_npz is not None:
            cand = args.scene_npz.resolve().parent / "keyframes" / "manifest.json"
            if cand.is_file():
                manifest_p = cand
        bake_stats = bake_uv_texture(
            mesh_for_bake,
            scene,
            out_dir / "mesh",
            manifest_path=manifest_p if manifest_p.is_file() else None,
            tex_size=args.tex_size,
        )
        print("  -> Bake stats:", json.dumps(bake_stats, indent=2, ensure_ascii=False))
        report["outputs"]["textured_glb"] = bake_stats["outputs"]["glb"]
        report["outputs"]["textured_obj"] = bake_stats["outputs"]["obj"]
        report["outputs"]["albedo"] = bake_stats["outputs"]["albedo"]

    print("Outputs:")
    for k, v in report["outputs"].items():
        print(f"  {k:10s}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
