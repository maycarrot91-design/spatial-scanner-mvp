"""Stage 3: Confidence-filtered TSDF fusion, mesh cleanup, decimation, and export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import open3d as o3d
import trimesh


def _estimate_scene_stats(
    depths: np.ndarray,
    confs: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    conf_percentile: float,
) -> Dict:
    valid_depths = []
    pts_sample = []
    for i in range(depths.shape[0]):
        d = depths[i]
        c = confs[i]
        thr = float(np.percentile(c[np.isfinite(c)], conf_percentile)) if np.any(np.isfinite(c)) else 0.0
        m = np.isfinite(d) & (d > 1e-4) & (c >= thr)
        if not np.any(m):
            continue
        vals = d[m]
        if vals.size > 4000:
            vals = vals[:: max(1, vals.size // 4000)]
        valid_depths.append(vals)

        h, w = d.shape
        ys, xs = np.mgrid[0:h:12, 0:w:12]
        ds = d[0:h:12, 0:w:12]
        ms = m[0:h:12, 0:w:12]
        if np.any(ms):
            K = intrinsics[i]
            z = ds[ms].astype(np.float64)
            xc = (xs[ms] - K[0, 2]) * z / K[0, 0]
            yc = (ys[ms] - K[1, 2]) * z / K[1, 1]
            pc = np.stack([xc, yc, z], axis=-1)
            c2w = np.linalg.inv(extrinsics[i])
            pw = pc @ c2w[:3, :3].T + c2w[:3, 3]
            pts_sample.append(pw)

    if not valid_depths:
        raise RuntimeError("No valid depth pixels found after confidence filtering")

    all_d = np.concatenate(valid_depths)
    all_pts = np.concatenate(pts_sample, axis=0) if pts_sample else np.zeros((1, 3))
    p_lo = np.percentile(all_pts, 2, axis=0)
    p_hi = np.percentile(all_pts, 98, axis=0)
    extent = p_hi - p_lo
    return {
        "depth_p5": float(np.percentile(all_d, 5)),
        "depth_p50": float(np.percentile(all_d, 50)),
        "depth_p95": float(np.percentile(all_d, 95)),
        "depth_p99": float(np.percentile(all_d, 99)),
        "bbox_min": p_lo.tolist(),
        "bbox_max": p_hi.tolist(),
        "bbox_extent": extent.tolist(),
        "bbox_diag": float(np.linalg.norm(extent)),
    }


def _choose_tsdf_params(
    stats: Dict,
    preset: str,
    scale_unit: str,
    voxel_size: Optional[float],
    sdf_trunc: Optional[float],
    depth_trunc: Optional[float],
    voxel_div: Optional[float] = None,
) -> Tuple[float, float, float]:
    diag = max(stats["bbox_diag"], 1e-3)
    d_p95 = max(stats["depth_p95"], 1e-3)
    d_p99 = max(stats["depth_p99"], 1e-3)

    if depth_trunc is None:
        if preset == "room" and scale_unit == "meters":
            depth_trunc = min(max(d_p99 * 1.15, 2.0), 8.0)
        elif preset == "object" and scale_unit == "meters":
            depth_trunc = min(max(d_p95 * 1.25, 0.5), 2.5)
        else:
            depth_trunc = d_p95 * 1.25 if preset == "object" else d_p99 * 1.15

    if voxel_size is None:
        if voxel_div is not None and voxel_div > 0:
            voxel_size = diag / float(voxel_div)
        elif preset == "room" and scale_unit == "meters":
            voxel_size = 0.018
        elif preset == "object" and scale_unit == "meters":
            voxel_size = 0.004
        else:
            # Finer scale-invariant default: ~260–300 voxels across robust scene diagonal
            div = 300.0 if preset == "object" else 260.0
            voxel_size = diag / div
        # Safety cap against runaway RAM usage on 15GB hosts
        min_safe = diag / 400.0
        voxel_size = max(voxel_size, min_safe)

    if sdf_trunc is None:
        sdf_trunc = 4.0 * voxel_size

    return float(voxel_size), float(sdf_trunc), float(depth_trunc)


def _clean_mesh(
    mesh: o3d.geometry.TriangleMesh,
    min_cluster_ratio: float = 0.015,
    smooth_iters: int = 3,
    target_triangles: Optional[int] = 250000,
) -> o3d.geometry.TriangleMesh:
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    # Keep only significant connected components (removes floating dust/blobs)
    if len(mesh.triangles) > 100 and min_cluster_ratio > 0:
        tri_clusters, cluster_n_tris, cluster_area = mesh.cluster_connected_triangles()
        tri_clusters = np.asarray(tri_clusters)
        cluster_area = np.asarray(cluster_area)
        if cluster_area.size > 1:
            max_area = float(cluster_area.max())
            remove_ids = np.where(cluster_area < min_cluster_ratio * max_area)[0]
            if remove_ids.size > 0:
                remove_mask = np.isin(tri_clusters, remove_ids)
                mesh.remove_triangles_by_mask(remove_mask)
                mesh.remove_unreferenced_vertices()

    if smooth_iters > 0 and len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=smooth_iters)
        mesh.remove_degenerate_triangles()

    if target_triangles and len(mesh.triangles) > target_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_triangles))
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()

    mesh.compute_vertex_normals()
    return mesh


def _save_glb(mesh_o3d: o3d.geometry.TriangleMesh, out_glb: Path) -> None:
    verts = np.asarray(mesh_o3d.vertices, dtype=np.float64)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.int64)
    normals = np.asarray(mesh_o3d.vertex_normals, dtype=np.float64) if mesh_o3d.has_vertex_normals() else None
    vcols = None
    if mesh_o3d.has_vertex_colors():
        vc = np.clip(np.asarray(mesh_o3d.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        alpha = np.full((vc.shape[0], 1), 255, dtype=np.uint8)
        vcols = np.concatenate([vc, alpha], axis=1)

    tm = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        vertex_normals=normals,
        vertex_colors=vcols,
        process=False,
    )
    tm.export(str(out_glb))


def fuse_scene_to_mesh(
    scene: Dict,
    out_dir: Path,
    preset: str = "auto",
    conf_percentile: float = 20.0,
    voxel_size: Optional[float] = None,
    sdf_trunc: Optional[float] = None,
    depth_trunc: Optional[float] = None,
    voxel_div: Optional[float] = None,
    target_triangles: Optional[int] = 350000,
    smooth_iters: int = 2,
    min_cluster_ratio: float = 0.01,
) -> Dict:
    """Fuse depth/RGB/camera arrays into a clean colored mesh, point cloud, and metadata."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    depths = scene["depths"]
    h, w = depths.shape[1], depths.shape[2]
    confs = scene["confs"]
    extrinsics = scene["extrinsics"]
    intrinsics = scene["intrinsics"]
    rgbs = scene["rgbs"]
    scale_unit = scene.get("meta", {}).get("scale_unit", "relative")

    effective_preset = preset
    if preset == "auto":
        effective_preset = "room"

    stats = _estimate_scene_stats(depths, confs, extrinsics, intrinsics, conf_percentile)
    v_size, s_trunc, d_trunc = _choose_tsdf_params(
        stats, effective_preset, scale_unit, voxel_size, sdf_trunc, depth_trunc, voxel_div=voxel_div
    )
    print(
        f"[TSDF] preset={effective_preset} unit={scale_unit} "
        f"voxel={v_size:.4f} sdf_trunc={s_trunc:.4f} depth_trunc={d_trunc:.3f} "
        f"(median_depth={stats['depth_p50']:.3f}, bbox_diag={stats['bbox_diag']:.3f})"
    )

    trunc_voxel_mult = max(2.0, float(s_trunc / max(v_size, 1e-6)))
    # block_resolution=8 packs thin 2D walls 4x tighter than 16:
    # 160,000 * 8^3 * 20 bytes = only ~1.64 GB CPU RAM (safe on 15GB machines) for 81.9M surface voxels!
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=float(v_size),
        block_resolution=8,
        block_count=160000,
        device=o3d.core.Device("CPU:0"),
    )

    min_depth = max(1e-4, 0.02 * stats["depth_p5"])
    for i in range(depths.shape[0]):
        d = depths[i].copy()
        c = confs[i]
        thr = float(np.percentile(c[np.isfinite(c)], conf_percentile)) if np.any(np.isfinite(c)) else 0.0
        bad = (~np.isfinite(d)) | (d < min_depth) | (d > d_trunc) | (c < thr)
        d[bad] = 0.0

        K = intrinsics[i]
        depth_t = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(d, dtype=np.float32)))
        color_t = o3d.t.geometry.Image(
            o3d.core.Tensor(np.ascontiguousarray(rgbs[i].astype(np.float32) / 255.0))
        )
        K_t = o3d.core.Tensor(np.ascontiguousarray(K, dtype=np.float64))
        ext_t = o3d.core.Tensor(np.ascontiguousarray(extrinsics[i], dtype=np.float64))
        frustum = vbg.compute_unique_block_coordinates(
            depth_t, K_t, ext_t, 1.0, float(d_trunc), trunc_voxel_mult
        )
        vbg.integrate(
            frustum, depth_t, color_t, K_t, ext_t, 1.0, float(d_trunc), trunc_voxel_mult
        )

    mesh = vbg.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
    raw_tris = len(mesh.triangles)
    raw_verts = len(mesh.vertices)
    if raw_tris == 0:
        raise RuntimeError("TSDF fusion extracted an empty mesh — check depth range and extrinsics")

    mesh = _clean_mesh(
        mesh,
        min_cluster_ratio=min_cluster_ratio,
        smooth_iters=smooth_iters,
        target_triangles=target_triangles,
    )

    pcd = vbg.extract_point_cloud(weight_threshold=1.0).to_legacy()
    if len(pcd.points) > 400000:
        pcd = pcd.voxel_down_sample(voxel_size=v_size)

    mesh_ply = out_dir / "mesh.ply"
    mesh_obj = out_dir / "mesh.obj"
    mesh_glb = out_dir / "mesh.glb"
    pcd_ply = out_dir / "pointcloud.ply"
    cameras_json = out_dir / "cameras.json"

    o3d.io.write_triangle_mesh(str(mesh_ply), mesh)
    o3d.io.write_triangle_mesh(str(mesh_obj), mesh)
    _save_glb(mesh, mesh_glb)
    o3d.io.write_point_cloud(str(pcd_ply), pcd)

    cam_entries = []
    for i in range(depths.shape[0]):
        cam_entries.append(
            {
                "index": i,
                "rgb_path": scene["rgb_paths"][i],
                "width": int(w),
                "height": int(h),
                "K": intrinsics[i].tolist(),
                "w2c": extrinsics[i].tolist(),
                "c2w": np.linalg.inv(extrinsics[i]).tolist(),
            }
        )
    cameras_json.write_text(json.dumps({"frames": cam_entries}, indent=2), encoding="utf-8")

    mesh_bbox = mesh.get_axis_aligned_bounding_box()
    report = {
        "num_frames": int(depths.shape[0]),
        "resolution": [int(w), int(h)],
        "preset": effective_preset,
        "scale_unit": scale_unit,
        "tsdf_params": {
            "voxel_size": round(v_size, 5),
            "sdf_trunc": round(s_trunc, 5),
            "depth_trunc": round(d_trunc, 4),
            "conf_percentile": conf_percentile,
        },
        "scene_stats": stats,
        "mesh": {
            "raw_vertices": int(raw_verts),
            "raw_triangles": int(raw_tris),
            "clean_vertices": int(len(mesh.vertices)),
            "clean_triangles": int(len(mesh.triangles)),
            "pointcloud_points": int(len(pcd.points)),
            "bbox_min": mesh_bbox.get_min_bound().tolist(),
            "bbox_max": mesh_bbox.get_max_bound().tolist(),
            "bbox_extent": mesh_bbox.get_extent().tolist(),
        },
        "outputs": {
            "glb": str(mesh_glb.resolve()),
            "obj": str(mesh_obj.resolve()),
            "ply": str(mesh_ply.resolve()),
            "pointcloud": str(pcd_ply.resolve()),
            "cameras": str(cameras_json.resolve()),
        },
        "fusion_elapsed_sec": round(time.time() - t0, 2),
        "backend_meta": scene.get("meta", {}),
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
