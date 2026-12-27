"""Stage 4: High-resolution multi-view UV texture baking via xatlas + visibility-aware projection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import trimesh


def _rasterize_atlas_buffers(
    verts: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    tex_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize world positions, world normals, and validity mask into a UV atlas."""
    pos_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    nrm_buf = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    mask_buf = np.zeros((tex_size, tex_size), dtype=bool)

    uv_px = np.empty_like(uvs, dtype=np.float32)
    uv_px[:, 0] = uvs[:, 0] * (tex_size - 1)
    uv_px[:, 1] = (1.0 - uvs[:, 1]) * (tex_size - 1)

    for tri in faces:
        p0, p1, p2 = uv_px[tri[0]], uv_px[tri[1]], uv_px[tri[2]]
        min_x = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        max_x = min(tex_size - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        min_y = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        max_y = min(tex_size - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if min_x > max_x or min_y > max_y:
            continue

        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom

        xs = np.arange(min_x, max_x + 1, dtype=np.float32)
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) * inv_d
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        ww0 = w0[inside][:, None]
        ww1 = w1[inside][:, None]
        ww2 = w2[inside][:, None]
        pos = ww0 * verts[tri[0]] + ww1 * verts[tri[1]] + ww2 * verts[tri[2]]
        nrm = ww0 * normals[tri[0]] + ww1 * normals[tri[1]] + ww2 * normals[tri[2]]
        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(nrm_len, 1e-8)

        sub_mask = mask_buf[min_y : max_y + 1, min_x : max_x + 1]
        sub_pos = pos_buf[min_y : max_y + 1, min_x : max_x + 1]
        sub_nrm = nrm_buf[min_y : max_y + 1, min_x : max_x + 1]
        sub_pos[inside] = pos
        sub_nrm[inside] = nrm
        sub_mask[inside] = True

    return pos_buf, nrm_buf, mask_buf


def _resolve_highres_entries(
    scene: Dict,
    manifest_paths: Optional[List[Path]] = None,
) -> List[Tuple[Optional[str], float]]:
    """Return per-frame (optional_highres_filepath, sharpness_weight) without loading all 1080p frames in RAM."""
    hr_by_path: Dict[str, str] = {}
    sharp_by_path: Dict[str, float] = {}
    hr_by_idx: Dict[int, str] = {}
    sharp_by_idx: Dict[int, float] = {}

    if manifest_paths:
        for mp in manifest_paths:
            if not mp or not mp.is_file():
                continue
            mf = json.loads(mp.read_text(encoding="utf-8"))
            for rec in mf.get("frames", []):
                p_key = str(Path(rec["path"]).resolve())
                if rec.get("highres_path"):
                    hr_by_path[p_key] = rec["highres_path"]
                    hr_by_idx.setdefault(int(rec["index"]), rec["highres_path"])
                sharp_by_path[p_key] = float(rec.get("sharpness", 100.0))
                sharp_by_idx.setdefault(int(rec["index"]), float(rec.get("sharpness", 100.0)))

    all_sharp = list(sharp_by_path.values()) or [100.0]
    med_sharp = float(np.median(all_sharp))
    rgb_paths = scene.get("rgb_paths", [])
    entries: List[Tuple[Optional[str], float]] = []
    for i in range(scene["rgbs"].shape[0]):
        p_key = str(Path(rgb_paths[i]).resolve()) if i < len(rgb_paths) else ""
        hr_p = hr_by_path.get(p_key) or (hr_by_idx.get(i) if not manifest_paths or len(manifest_paths) == 1 else None)
        if not (hr_p and Path(hr_p).is_file()):
            hr_p = None
        sh = sharp_by_path.get(p_key, sharp_by_idx.get(i, med_sharp))
        sw = float(np.clip(sh / max(med_sharp, 1.0), 0.35, 2.0))
        entries.append((hr_p, sw))
    return entries


def _load_one_bake_image(scene: Dict, idx: int, hr_path: Optional[str]) -> Tuple[np.ndarray, float, float]:
    depth_h, depth_w = scene["depths"].shape[1], scene["depths"].shape[2]
    img = None
    if hr_path:
        bgr = cv2.imread(hr_path, cv2.IMREAD_COLOR)
        if bgr is not None:
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if img is None:
        img = scene["rgbs"][idx]
    ih, iw = img.shape[:2]
    return img, iw / float(depth_w), ih / float(depth_h)


def _estimate_exposure_gains(
    samples_idx: List[np.ndarray],
    samples_col: List[np.ndarray],
    samples_w: List[np.ndarray],
    n_tex: int,
) -> np.ndarray:
    """Estimate smooth per-frame scalar luminance gains (clamped [0.78, 1.28]) from shared texels."""
    n_frames = len(samples_idx)
    if n_frames <= 1:
        return np.ones(n_frames, dtype=np.float32)

    acc_lum = np.zeros((n_tex,), dtype=np.float64)
    acc_w = np.zeros((n_tex,), dtype=np.float64)
    for idx, col, w in zip(samples_idx, samples_col, samples_w):
        if idx.size == 0:
            continue
        lum = 0.2126 * col[:, 0] + 0.7152 * col[:, 1] + 0.0722 * col[:, 2]
        acc_lum[idx] += lum * w
        acc_w[idx] += w
    ref_lum = np.where(acc_w > 1e-6, acc_lum / np.maximum(acc_w, 1e-6), 0.0)

    gains = np.ones(n_frames, dtype=np.float32)
    for _ in range(3):
        for i in range(n_frames):
            idx, col = samples_idx[i], samples_col[i]
            if idx.size < 200:
                continue
            lum = 0.2126 * col[:, 0] + 0.7152 * col[:, 1] + 0.0722 * col[:, 2]
            ref = ref_lum[idx]
            ok = (lum > 18.0) & (lum < 238.0) & (ref > 18.0) & (ref < 238.0)
            if ok.sum() < 150:
                continue
            ratio = float(np.median(ref[ok] / lum[ok]))
            gains[i] = float(np.clip(ratio, 0.78, 1.28))
        # Re-normalize median gain to 1.0
        gains /= float(np.median(gains))
        gains = np.clip(gains, 0.78, 1.28)
        acc_lum.fill(0.0)
        acc_w.fill(0.0)
        for i, (idx, col, w) in enumerate(zip(samples_idx, samples_col, samples_w)):
            if idx.size == 0:
                continue
            lum = (0.2126 * col[:, 0] + 0.7152 * col[:, 1] + 0.0722 * col[:, 2]) * gains[i]
            acc_lum[idx] += lum * w
            acc_w[idx] += w
        ref_lum = np.where(acc_w > 1e-6, acc_lum / np.maximum(acc_w, 1e-6), 0.0)
    return gains


def _dilate_uv_gutters(tex: np.ndarray, valid_mask: np.ndarray, iters: int = 6) -> np.ndarray:
    """Propagate border texel colors outward into unused UV gutters to eliminate black seams."""
    out = tex.copy()
    mask = valid_mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    for _ in range(iters):
        dil_m = cv2.dilate(mask, kernel, iterations=1)
        ring = (dil_m > 0) & (mask == 0)
        if not np.any(ring):
            break
        sum_col = cv2.boxFilter(out * mask[..., None], -1, (3, 3), normalize=False)
        cnt = cv2.boxFilter(mask.astype(np.float32), -1, (3, 3), normalize=False)
        fill = ring & (cnt > 1e-4)
        out[fill] = sum_col[fill] / cnt[fill, None]
        mask[fill] = 1
    return out


def bake_uv_texture(
    mesh_path: Path,
    scene: Dict,
    out_dir: Path,
    manifest_path: Optional[Path] = None,
    manifest_paths: Optional[List[Path]] = None,
    tex_size: int = 2048,
    sharpness_power: float = 2.5,
    depth_occ_tol: float = 0.08,
    exposure_eq: bool = True,
) -> Dict:
    """Parametrize mesh with xatlas and bake sharp high-res multi-view RGB texture."""
    try:
        import xatlas
    except ImportError as exc:
        raise RuntimeError("xatlas is required for UV baking. Install with: pip install xatlas") from exc

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh_o3d = o3d.io.read_triangle_mesh(str(mesh_path))
    if len(mesh_o3d.triangles) == 0:
        raise RuntimeError(f"Empty mesh: {mesh_path}")
    mesh_o3d.compute_vertex_normals()

    verts_in = np.asarray(mesh_o3d.vertices, dtype=np.float32)
    nrms_in = np.asarray(mesh_o3d.vertex_normals, dtype=np.float32)
    faces_in = np.asarray(mesh_o3d.triangles, dtype=np.uint32)
    vcols_in = (
        np.asarray(mesh_o3d.vertex_colors, dtype=np.float32)
        if mesh_o3d.has_vertex_colors()
        else np.full((len(verts_in), 3), 0.7, dtype=np.float32)
    )

    print(f"[Bake] Running xatlas UV unwrap on {len(verts_in)} verts / {len(faces_in)} tris ...")
    t_uv = time.time()
    vmapping, indices, uvs = xatlas.parametrize(verts_in, faces_in)
    verts = verts_in[vmapping]
    nrms = nrms_in[vmapping]
    vcols = vcols_in[vmapping]
    faces = indices.astype(np.int32)
    uvs = uvs.astype(np.float32)
    print(f"  -> xatlas done in {time.time() - t_uv:.2f}s (new verts={len(verts)}, atlas={tex_size}x{tex_size})")

    pos_buf, nrm_buf, mask_buf = _rasterize_atlas_buffers(verts, nrms, faces, uvs, tex_size)
    # Build vertex-color fallback texture for unseen areas
    valid_ys, valid_xs = np.where(mask_buf)
    pts_w = pos_buf[valid_ys, valid_xs]
    nrm_w = nrm_buf[valid_ys, valid_xs]
    n_tex = pts_w.shape[0]
    print(f"  -> Active atlas texels: {n_tex} ({100.0 * n_tex / (tex_size * tex_size):.1f}%)")

    mf_list: List[Path] = []
    if manifest_paths:
        mf_list = [p for p in manifest_paths if p and p.is_file()]
    elif manifest_path and manifest_path.is_file():
        mf_list = [manifest_path]
    hr_entries = _resolve_highres_entries(scene, mf_list)
    n_frames = len(hr_entries)
    sample_img0, _, _ = _load_one_bake_image(scene, 0, hr_entries[0][0])
    sample_res = [int(sample_img0.shape[1]), int(sample_img0.shape[0])]
    del sample_img0

    depths = scene["depths"]
    exts = scene["extrinsics"]
    Ks = scene["intrinsics"]

    acc_color = np.zeros((n_tex, 3), dtype=np.float32)
    acc_w = np.zeros((n_tex,), dtype=np.float32)
    eq_idx: List[np.ndarray] = []
    eq_col: List[np.ndarray] = []
    eq_w: List[np.ndarray] = []
    use_mem_eq = exposure_eq and n_tex <= 18_000_000 and n_frames <= 450

    for i in range(n_frames):
        hr_p, sharp_w = hr_entries[i]
        img, sx_i, sy_i = _load_one_bake_image(scene, i, hr_p)
        ih, iw = img.shape[:2]
        d_i = depths[i]
        dh, dw = d_i.shape
        ext = exts[i]
        c2w = np.linalg.inv(ext)
        cam_pos = c2w[:3, 3].astype(np.float32)
        K_hr = Ks[i].copy()
        K_hr[0, :] *= sx_i
        K_hr[1, :] *= sy_i

        pts_c = pts_w @ ext[:3, :3].T.astype(np.float32) + ext[:3, 3].astype(np.float32)
        z = pts_c[:, 2]
        front = z > 0.05
        u = (K_hr[0, 0] * pts_c[:, 0] / np.maximum(z, 1e-6) + K_hr[0, 2]).astype(np.float32)
        v = (K_hr[1, 1] * pts_c[:, 1] / np.maximum(z, 1e-6) + K_hr[1, 2]).astype(np.float32)
        in_img = front & (u >= 2.0) & (u < iw - 2.0) & (v >= 2.0) & (v < ih - 2.0)
        if not np.any(in_img):
            if use_mem_eq:
                eq_idx.append(np.zeros((0,), dtype=np.int32))
                eq_col.append(np.zeros((0, 3), dtype=np.float32))
                eq_w.append(np.zeros((0,), dtype=np.float32))
            continue

        idx = np.where(in_img)[0]
        zi = z[idx]
        ui = u[idx]
        vi = v[idx]

        ud = np.clip(np.round(ui / sx_i).astype(np.int32), 0, dw - 1)
        vd = np.clip(np.round(vi / sy_i).astype(np.int32), 0, dh - 1)
        d_ref = d_i[vd, ud]
        ok_d = np.isfinite(d_ref) & (d_ref > 1e-4) & (np.abs(zi - d_ref) <= depth_occ_tol * np.maximum(zi, d_ref))
        if not np.any(ok_d):
            if use_mem_eq:
                eq_idx.append(np.zeros((0,), dtype=np.int32))
                eq_col.append(np.zeros((0, 3), dtype=np.float32))
                eq_w.append(np.zeros((0,), dtype=np.float32))
            continue

        idx = idx[ok_d]
        ui = ui[ok_d]
        vi = vi[ok_d]

        view_dir = cam_pos[None, :] - pts_w[idx]
        dist = np.linalg.norm(view_dir, axis=1)
        view_dir = view_dir / np.maximum(dist[:, None], 1e-6)
        cos_ang = np.abs(np.sum(nrm_w[idx] * view_dir, axis=1))
        ok_ang = cos_ang > 0.12
        if not np.any(ok_ang):
            if use_mem_eq:
                eq_idx.append(np.zeros((0,), dtype=np.int32))
                eq_col.append(np.zeros((0, 3), dtype=np.float32))
                eq_w.append(np.zeros((0,), dtype=np.float32))
            continue

        idx = idx[ok_ang]
        ui = ui[ok_ang]
        vi = vi[ok_ang]
        cos_ang = cos_ang[ok_ang]
        dist = dist[ok_ang]

        mx = np.minimum(ui, (iw - 1) - ui) / (0.12 * iw)
        my = np.minimum(vi, (ih - 1) - vi) / (0.12 * ih)
        border_w = np.clip(np.minimum(mx, my), 0.05, 1.0)
        w_i = ((cos_ang ** 2) * border_w * sharp_w / (dist * dist + 0.05)).astype(np.float32)

        x0 = np.floor(ui).astype(np.int32)
        y0 = np.floor(vi).astype(np.int32)
        fx = (ui - x0)[:, None]
        fy = (vi - y0)[:, None]
        c00 = img[y0, x0].astype(np.float32)
        c10 = img[y0, x0 + 1].astype(np.float32)
        c01 = img[y0 + 1, x0].astype(np.float32)
        c11 = img[y0 + 1, x0 + 1].astype(np.float32)
        col = (1 - fy) * ((1 - fx) * c00 + fx * c10) + fy * ((1 - fx) * c01 + fx * c11)

        if use_mem_eq:
            sub_step = max(1, idx.size // 20000)
            eq_idx.append(idx[::sub_step].astype(np.int32))
            eq_col.append(col[::sub_step].astype(np.float16))
            eq_w.append((w_i[::sub_step] ** sharpness_power).astype(np.float32))
        else:
            w_pow = w_i ** sharpness_power
            acc_color[idx] += col * w_pow[:, None]
            acc_w[idx] += w_pow

    gains = np.ones((n_frames,), dtype=np.float32)
    if use_mem_eq:
        gains = _estimate_exposure_gains(
            eq_idx, [c.astype(np.float32) for c in eq_col], eq_w, n_tex
        )
        del eq_idx, eq_col, eq_w
        for i in range(n_frames):
            hr_p, sharp_w = hr_entries[i]
            img, sx_i, sy_i = _load_one_bake_image(scene, i, hr_p)
            ih, iw = img.shape[:2]
            d_i = depths[i]
            dh, dw = d_i.shape
            ext = exts[i]
            c2w = np.linalg.inv(ext)
            cam_pos = c2w[:3, 3].astype(np.float32)
            K_hr = Ks[i].copy()
            K_hr[0, :] *= sx_i
            K_hr[1, :] *= sy_i

            pts_c = pts_w @ ext[:3, :3].T.astype(np.float32) + ext[:3, 3].astype(np.float32)
            z = pts_c[:, 2]
            u = (K_hr[0, 0] * pts_c[:, 0] / np.maximum(z, 1e-6) + K_hr[0, 2]).astype(np.float32)
            v = (K_hr[1, 1] * pts_c[:, 1] / np.maximum(z, 1e-6) + K_hr[1, 2]).astype(np.float32)
            in_img = (z > 0.05) & (u >= 2.0) & (u < iw - 2.0) & (v >= 2.0) & (v < ih - 2.0)
            if not np.any(in_img):
                continue
            idx = np.where(in_img)[0]
            zi, ui, vi = z[idx], u[idx], v[idx]
            ud = np.clip(np.round(ui / sx_i).astype(np.int32), 0, dw - 1)
            vd = np.clip(np.round(vi / sy_i).astype(np.int32), 0, dh - 1)
            d_ref = d_i[vd, ud]
            ok_d = np.isfinite(d_ref) & (d_ref > 1e-4) & (np.abs(zi - d_ref) <= depth_occ_tol * np.maximum(zi, d_ref))
            if not np.any(ok_d):
                continue
            idx, ui, vi = idx[ok_d], ui[ok_d], vi[ok_d]
            view_dir = cam_pos[None, :] - pts_w[idx]
            dist = np.linalg.norm(view_dir, axis=1)
            view_dir = view_dir / np.maximum(dist[:, None], 1e-6)
            cos_ang = np.abs(np.sum(nrm_w[idx] * view_dir, axis=1))
            ok_ang = cos_ang > 0.12
            if not np.any(ok_ang):
                continue
            idx, ui, vi, cos_ang, dist = idx[ok_ang], ui[ok_ang], vi[ok_ang], cos_ang[ok_ang], dist[ok_ang]
            mx = np.minimum(ui, (iw - 1) - ui) / (0.12 * iw)
            my = np.minimum(vi, (ih - 1) - vi) / (0.12 * ih)
            border_w = np.clip(np.minimum(mx, my), 0.05, 1.0)
            w_pow = (((cos_ang ** 2) * border_w * sharp_w / (dist * dist + 0.05)) ** sharpness_power).astype(np.float32)
            x0, y0 = np.floor(ui).astype(np.int32), np.floor(vi).astype(np.int32)
            fx, fy = (ui - x0)[:, None], (vi - y0)[:, None]
            col = (
                (1 - fy) * ((1 - fx) * img[y0, x0].astype(np.float32) + fx * img[y0, x0 + 1].astype(np.float32))
                + fy * ((1 - fx) * img[y0 + 1, x0].astype(np.float32) + fx * img[y0 + 1, x0 + 1].astype(np.float32))
            ) * gains[i]
            acc_color[idx] += col * w_pow[:, None]
            acc_w[idx] += w_pow

    baked = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    seen_mask = np.zeros((tex_size, tex_size), dtype=bool)
    has_obs = acc_w > 1e-12
    tex_cols = np.zeros((n_tex, 3), dtype=np.float32)
    tex_cols[has_obs] = np.clip(acc_color[has_obs] / acc_w[has_obs, None], 0.0, 255.0)
    baked[valid_ys[has_obs], valid_xs[has_obs]] = tex_cols[has_obs]
    seen_mask[valid_ys[has_obs], valid_xs[has_obs]] = True

    # Fill unseen UV texels from vertex colors, then dilate gutters to remove black seams
    baked = _dilate_uv_gutters(baked, seen_mask, iters=10)
    albedo_u8 = np.clip(baked, 0, 255).astype(np.uint8)
    albedo_path = out_dir / "albedo.png"
    cv2.imwrite(str(albedo_path), cv2.cvtColor(albedo_u8, cv2.COLOR_RGB2BGR))

    from PIL import Image

    tex_img = Image.fromarray(albedo_u8)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=tex_img,
        metallicFactor=0.0,
        roughnessFactor=0.85,
    )
    tm = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        vertex_normals=nrms,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
        process=False,
    )
    glb_path = out_dir / "mesh_textured.glb"
    obj_path = out_dir / "mesh_textured.obj"
    tm.export(str(glb_path))
    tm.export(str(obj_path))

    stats = {
        "tex_size": tex_size,
        "uv_vertices": int(len(verts)),
        "triangles": int(len(faces)),
        "active_texels": int(n_tex),
        "observed_texel_pct": round(100.0 * float(has_obs.mean()), 2),
        "highres_source": bool(mf_list),
        "exposure_eq": bool(use_mem_eq),
        "gain_range": [round(float(gains.min()), 3), round(float(gains.max()), 3)],
        "image_res_used": sample_res,
        "outputs": {
            "glb": str(glb_path.resolve()),
            "obj": str(obj_path.resolve()),
            "albedo": str(albedo_path.resolve()),
        },
        "bake_elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "bake_report.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats
