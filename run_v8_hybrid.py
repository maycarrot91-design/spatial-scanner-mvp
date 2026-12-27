#!/usr/bin/env python3
"""End-to-end v8 Hybrid Multi-Room Reconstruction + Dollhouse Cutaway Verification."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from src.depth_refine import filter_depth_edges
from src.fuse_mesh import fuse_scene_to_mesh
from src.geometry_backends import save_scene_npz
from src.sfm_da3_pipeline import (
    _load_da3_model,
    extract_dense_multi_video,
    level_sparse_to_apartment_floor,
    predict_pose_conditioned_depths,
    run_calibrated_sfm_and_bridge,
)
from src.texture_bake import bake_uv_texture


def filter_depths_gentle_for_complete_rooms(scene: dict, min_true_conf: float = 0.08) -> dict:
    """Remove only flying-pixel silhouette edges & sub-threshold sky/noise, preserving white walls!"""
    depths = scene["depths"].copy()
    confs = scene["confs"]
    edge_ok = filter_depth_edges(depths, grad_rel_thresh=0.085)
    conf_ok = confs >= min_true_conf
    keep = edge_ok & conf_ok & np.isfinite(depths) & (depths > 1e-3)
    raw_cnt = int(np.sum(np.isfinite(depths) & (depths > 1e-3)))
    kept_cnt = int(keep.sum())
    depths[~keep] = 0.0
    scene["depths"] = depths
    print(
        f"[DepthClean] Kept {kept_cnt}/{raw_cnt} pixels ({100.0 * kept_cnt / max(1, raw_cnt):.1f}%, "
        f"min_true_conf={min_true_conf})"
    )
    return scene


def render_dollhouse_verification(mesh_path: Path, scene: dict, out_png: Path) -> None:
    """Render top-down dollhouse (ceiling sliced!) + elevation + 3D perspective shaded mesh views."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    vcols = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full_like(verts, 0.75)
    vnorms = np.asarray(mesh.vertex_normals)

    centers = np.array([np.linalg.inv(e)[:3, 3] for e in scene["extrinsics"]])
    cam_y_med = float(np.median(centers[:, 1]))
    # Estimate floor and ceiling Y so we slice off only the ceiling for a crisp dollhouse interior view!
    y_lo, y_hi = float(np.percentile(verts[:, 1], 3)), float(np.percentile(verts[:, 1], 97))
    ceiling_cut_y = cam_y_med + 0.22 * (y_hi - y_lo)

    tri_centers = verts[tris].mean(axis=1)
    tri_cols = np.clip(vcols[tris].mean(axis=1), 0.0, 1.0)
    tri_nrms = vnorms[tris].mean(axis=1)
    tri_nrms /= np.maximum(np.linalg.norm(tri_nrms, axis=1, keepdims=True), 1e-8)

    # Gentle directional shading blended with vertex color so wall corners & furniture pop clearly!
    light = np.array([0.35, 0.85, 0.38])
    light /= np.linalg.norm(light)
    shade = 0.62 + 0.38 * np.abs(tri_nrms @ light)
    shaded_cols = np.clip(tri_cols * shade[:, None], 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=140)

    # Panel 1: Shaded Top-Down Dollhouse (painter's sort by +Y, ceiling sliced off!)
    keep_dh = tri_centers[:, 1] <= ceiling_cut_y
    dh_tris = tris[keep_dh]
    dh_cols = shaded_cols[keep_dh]
    dh_y = tri_centers[keep_dh, 1]
    if len(dh_tris) > 90000:
        step = max(1, len(dh_tris) // 90000)
        dh_tris, dh_cols, dh_y = dh_tris[::step], dh_cols[::step], dh_y[::step]
    order_y = np.argsort(dh_y)  # draw floor first, furniture/walls on top
    polys_xz = verts[dh_tris[order_y]][:, :, [0, 2]]
    pc1 = PolyCollection(polys_xz, facecolors=dh_cols[order_y], edgecolors="none", antialiased=False)
    axes[0].add_collection(pc1)
    axes[0].plot(centers[:, 0], centers[:, 2], "r-", linewidth=1.2, alpha=0.85, label=f"Camera path ({len(centers)}f)")
    axes[0].scatter([centers[0, 0]], [centers[0, 2]], c="lime", s=35, zorder=5, label="Start")
    axes[0].scatter([centers[-1, 0]], [centers[-1, 2]], c="cyan", s=35, zorder=5, label="End")
    axes[0].autoscale_view()
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].set_title("Dollhouse Top-Down (Ceiling Cutaway, Shaded Mesh)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    # Panel 2: Isometric 45° Bird's-Eye Cutaway (3D shaded dollhouse!)
    yaw, pitch = np.deg2rad(38.0), np.deg2rad(48.0)
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    R_iso = rx @ ry
    v_iso = (verts - np.median(verts, axis=0)) @ R_iso.T
    iso_tris = tris[keep_dh]
    iso_cols = shaded_cols[keep_dh]
    if len(iso_tris) > 90000:
        step = max(1, len(iso_tris) // 90000)
        iso_tris, iso_cols = iso_tris[::step], iso_cols[::step]
    iso_z = v_iso[iso_tris].mean(axis=1)[:, 2]
    order_iso = np.argsort(iso_z)  # back-to-front painter's algorithm
    polys_iso = v_iso[iso_tris[order_iso]][:, :, [0, 1]]
    pc2 = PolyCollection(polys_iso, facecolors=iso_cols[order_iso], edgecolors="none", antialiased=False)
    axes[1].add_collection(pc2)
    axes[1].autoscale_view()
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].set_title("3D Bird's-Eye Dollhouse View (Shaded Mesh)")
    axes[1].axis("off")

    # Panel 3: Side Elevation (X-Y & Z-Y floor flatness verification)
    step_p = max(1, len(verts) // 40000)
    axes[2].scatter(verts[::step_p, 0], verts[::step_p, 1], c=vcols[::step_p], s=0.7, alpha=0.7)
    axes[2].plot(centers[:, 0], centers[:, 1], "r-", linewidth=1.1, label="Camera height")
    axes[2].axhline(ceiling_cut_y, color="orange", linestyle="--", linewidth=0.9, label="Dollhouse cut Y")
    axes[2].set_aspect("equal", adjustable="datalim")
    axes[2].set_title("Side Elevation (X-Y Floor Flatness Check)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(str(out_png))
    plt.close(fig)
    print(f"[Verify] Saved dollhouse render: {out_png}")


def main() -> int:
    t_start = time.time()
    p = argparse.ArgumentParser(description="v8 Hybrid Multi-Room Reconstruction")
    p.add_argument("--videos", type=Path, nargs="+", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-name", type=str, default="depth-anything/da3-large")
    p.add_argument("--window-size", type=int, default=8)
    p.add_argument("--overlap", type=int, default=2)
    p.add_argument("--process-res", type=int, default=504)
    p.add_argument("--voxel-depth-div", type=float, default=56.0, help="median_depth / div -> room-scale voxel size")
    p.add_argument("--tex-size", type=int, default=4096)
    p.add_argument("--bake-triangles", type=int, default=160000)
    p.add_argument("--reuse-keyframes", action="store_true")
    p.add_argument("--reuse-sfm", action="store_true")
    args = p.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mf_path = out_dir / "keyframes" / "manifest.json"

    if args.reuse_keyframes and mf_path.is_file():
        print(f"[1/6] Reusing keyframes from {mf_path}")
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    else:
        print(f"[1/6] Extracting motion-adaptive dense keyframes from {len(args.videos)} video(s) ...")
        manifest = extract_dense_multi_video([v.resolve() for v in args.videos], out_dir)

    print(f"[2/6] Loading {args.model_name} (backbone-bf16) ...")
    da3_model, device = _load_da3_model(args.model_name, weight_bf16=True)

    print("[3/6] Running self-calibrating PyCOLMAP SfM + DA3 doorway bridging ...")
    global_c2w, global_uvz, K_sfm, global_pts3d, sfm_meta = run_calibrated_sfm_and_bridge(
        manifest, out_dir, da3_model, device, process_res=args.process_res, reuse_sfm=args.reuse_sfm
    )

    leveled_c2w, _, lvl_info = level_sparse_to_apartment_floor(global_c2w, global_pts3d)

    print("[4/6] Predicting pose-conditioned dense depths + sparse-3D scale locking ...")
    scene = predict_pose_conditioned_depths(
        manifest,
        leveled_c2w,
        global_uvz,
        K_sfm,
        da3_model,
        device,
        window_size=args.window_size,
        overlap=args.overlap,
        process_res=args.process_res,
    )
    del da3_model
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()

    scene["meta"]["sfm"] = sfm_meta
    scene["meta"]["level"] = lvl_info
    scene = filter_depths_gentle_for_complete_rooms(scene, min_true_conf=0.08)
    save_scene_npz(scene, out_dir / "scene.npz")

    # Compute room-depth-anchored voxel size (stays ~1.5-2cm regardless of how many rooms exist!)
    valid_d = scene["depths"][scene["depths"] > 1e-3]
    med_d = float(np.median(valid_d))
    d_p99 = float(np.percentile(valid_d, 99))
    voxel_sz = med_d / float(args.voxel_depth_div)
    print(f"[5/6] Fusing room-scale TSDF (med_depth={med_d:.3f}, voxel={voxel_sz:.4f}, depth_trunc={d_p99 * 1.3:.3f}) ...")

    report = fuse_scene_to_mesh(
        scene,
        out_dir / "mesh",
        preset="room",
        conf_percentile=0.0,  # already filtered by true DA3 confidence!
        voxel_size=voxel_sz,
        sdf_trunc=voxel_sz * 4.5,
        depth_trunc=d_p99 * 1.3,
        target_triangles=450000,
        smooth_iters=2,
        min_cluster_ratio=0.0012,
    )
    print(json.dumps(report["mesh"], indent=2, ensure_ascii=False))

    render_dollhouse_verification(
        Path(report["outputs"]["ply"]), scene, out_dir / "dollhouse_verify.png"
    )

    print(f"[6/6] Baking {args.tex_size}x{args.tex_size} exposure-equalized 1080p UV texture ...")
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
    print("  -> Bake stats:", json.dumps(bake_stats, indent=2, ensure_ascii=False))
    print(f"TOTAL v8 ELAPSED: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
