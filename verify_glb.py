"""
3D GLB Model Validator, GPU Studio PBR Multi-View Renderer, and Zero-Quality-Loss Comparator.

Usage:
  # Validate and render a single .glb
  python verify_glb.py --glb output.glb --render preview.png

  # Compare baseline vs optimized .glb (Chamfer distance, PSNR, SSIM, LPIPS + visual diff sheet)
  python verify_glb.py --glb opt.glb --ref baseline.glb --render opt_views.png --compare diff.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

# Ensure Pixal3D is importable for GPU PBR studio rendering
for _cand in ("/content/Pixal3D", os.path.dirname(os.path.abspath(__file__))):
    if os.path.isdir(os.path.join(_cand, "pixal3d")) and _cand not in sys.path:
        sys.path.insert(0, _cand)


def _extract_single_mesh(scene_or_mesh) -> trimesh.Trimesh:
    if isinstance(scene_or_mesh, trimesh.Trimesh):
        return scene_or_mesh
    if isinstance(scene_or_mesh, trimesh.Scene):
        geoms = list(scene_or_mesh.geometry.values())
        if not geoms:
            raise ValueError("GLB scene contains zero geometries.")
        if len(geoms) == 1:
            mesh = geoms[0].copy()
            # Apply scene graph transform if present
            node_names = scene_or_mesh.graph.nodes_geometry
            if node_names:
                tf, _ = scene_or_mesh.graph[node_names[0]]
                mesh.apply_transform(tf)
            return mesh
        return scene_or_mesh.dump(concatenate=True)
    raise TypeError(f"Unsupported trimesh object: {type(scene_or_mesh)}")


def validate_glb(glb_path: str) -> dict:
    """Perform comprehensive geometric, topological, UV, and PBR material validation of a .glb file."""
    p = Path(glb_path)
    if not p.exists():
        raise FileNotFoundError(f"GLB not found: {glb_path}")
    file_bytes = p.stat().st_size
    if file_bytes < 1024:
        raise ValueError(f"GLB file suspiciously small ({file_bytes} bytes)")

    # Verify GLB magic header ('glTF', version 2)
    with p.open("rb") as f:
        header = f.read(12)
    magic = header[:4]
    version = int.from_bytes(header[4:8], "little")
    declared_len = int.from_bytes(header[8:12], "little")

    scene = trimesh.load(str(p), force="scene")
    mesh = _extract_single_mesh(scene)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    finite_verts = bool(np.isfinite(verts).all())
    valid_face_idx = bool(faces.size > 0 and faces.min() >= 0 and faces.max() < len(verts))

    # Triangle area & degenerate face check
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degenerate_faces = int(np.sum(areas <= 1e-12))
    total_area = float(areas.sum())

    bbox_min = verts.min(axis=0).tolist()
    bbox_max = verts.max(axis=0).tolist()
    extents = (verts.max(axis=0) - verts.min(axis=0)).tolist()

    # Normals check
    has_normals = hasattr(mesh, "vertex_normals") and mesh.vertex_normals is not None and len(mesh.vertex_normals) == len(verts)
    normals_finite = bool(has_normals and np.isfinite(mesh.vertex_normals).all())

    # UV & PBR material check
    uv_info = {"present": False}
    pbr_info = {"present": False}
    vis = getattr(mesh, "visual", None)
    if vis is not None and hasattr(vis, "uv") and vis.uv is not None:
        uv = np.asarray(vis.uv, dtype=np.float64)
        uv_info = {
            "present": True,
            "count": int(len(uv)),
            "finite": bool(np.isfinite(uv).all()),
            "min": [round(float(uv[:, 0].min()), 4), round(float(uv[:, 1].min()), 4)],
            "max": [round(float(uv[:, 0].max()), 4), round(float(uv[:, 1].max()), 4)],
        }
    mat = getattr(vis, "material", None) if vis is not None else None
    if mat is not None:
        bc_tex = getattr(mat, "baseColorTexture", None)
        mr_tex = getattr(mat, "metallicRoughnessTexture", None)
        bc_stats = None
        if bc_tex is not None:
            bc_arr = np.asarray(bc_tex)
            bc_stats = {
                "size": list(bc_tex.size),
                "mode": bc_tex.mode,
                "mean_rgb": [round(float(bc_arr[..., c].mean()), 1) for c in range(min(3, bc_arr.shape[-1]))],
                "std_rgb": [round(float(bc_arr[..., c].std()), 1) for c in range(min(3, bc_arr.shape[-1]))],
            }
        mr_stats = None
        if mr_tex is not None:
            mr_arr = np.asarray(mr_tex)
            mr_stats = {
                "size": list(mr_tex.size),
                "mode": mr_tex.mode,
                "roughness_mean": round(float(mr_arr[..., 1].mean()), 1) if mr_arr.ndim == 3 and mr_arr.shape[-1] >= 2 else None,
                "metallic_mean": round(float(mr_arr[..., 2].mean()), 1) if mr_arr.ndim == 3 and mr_arr.shape[-1] >= 3 else None,
            }
        pbr_info = {
            "present": True,
            "type": type(mat).__name__,
            "baseColorTexture": bc_stats,
            "metallicRoughnessTexture": mr_stats,
        }

    checks = {
        "valid_glb_header": magic == b"glTF" and version == 2 and declared_len == file_bytes,
        "non_empty_geometry": len(verts) > 1000 and len(faces) > 1000,
        "all_vertices_finite": finite_verts,
        "valid_face_indices": valid_face_idx,
        "normals_finite": normals_finite,
        "uv_present_and_finite": uv_info.get("present", False) and uv_info.get("finite", False),
        "pbr_textures_present": pbr_info.get("present", False)
        and pbr_info.get("baseColorTexture") is not None
        and pbr_info.get("metallicRoughnessTexture") is not None,
        "basecolor_non_blank": (
            pbr_info.get("baseColorTexture") is not None
            and max(pbr_info["baseColorTexture"]["std_rgb"]) > 5.0
        ),
        "low_degenerate_ratio": (degenerate_faces / max(1, len(faces))) < 0.01,
        "reasonable_scale": 0.1 < max(extents) < 5.0,
    }

    return {
        "path": str(p),
        "file_bytes": file_bytes,
        "file_mb": round(file_bytes / (1024 * 1024), 2),
        "num_vertices": int(len(verts)),
        "num_faces": int(len(faces)),
        "degenerate_faces": degenerate_faces,
        "surface_area": round(total_area, 4),
        "is_watertight": bool(mesh.is_watertight),
        "bbox_min": [round(x, 4) for x in bbox_min],
        "bbox_max": [round(x, 4) for x in bbox_max],
        "extents": [round(x, 4) for x in extents],
        "uv": uv_info,
        "pbr": pbr_info,
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def _look_at_extrinsics(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> torch.Tensor:
    """OpenCV camera extrinsics (world -> camera: +X right, +Y down, +Z forward)."""
    z_axis = target - eye
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    R = np.stack([x_axis, y_axis, z_axis], axis=0)
    t = -R @ eye
    E = np.eye(4, dtype=np.float32)
    E[:3, :3] = R
    E[:3, 3] = t
    return torch.from_numpy(E).cuda()


def _trimesh_to_pbr_mesh(mesh: trimesh.Trimesh):
    from pixal3d.representations.mesh import (
        AlphaMode,
        MeshWithPbrMaterial,
        PbrMaterial,
        Texture,
        TextureFilterMode,
        TextureWrapMode,
    )

    verts = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32)).cuda()
    # Center & normalize to unit radius for consistent studio framing
    center = 0.5 * (verts.min(dim=0).values + verts.max(dim=0).values)
    scale = (verts.max(dim=0).values - verts.min(dim=0).values).max().clamp(min=1e-6)
    verts = (verts - center) / scale

    faces = torch.from_numpy(np.asarray(mesh.faces, dtype=np.int32)).cuda()
    uv = np.asarray(mesh.visual.uv, dtype=np.float32).copy()
    # GLB UV convention vs nvdiffrast image origin (top-left): flip V
    uv[:, 1] = 1.0 - uv[:, 1]
    uv_per_face = torch.from_numpy(uv[np.asarray(mesh.faces, dtype=np.int64)]).cuda()  # [M, 3, 2]
    mat_ids = torch.zeros(faces.shape[0], dtype=torch.int32, device="cuda")

    mat = mesh.visual.material
    bc_img = np.asarray(mat.baseColorTexture.convert("RGB"), dtype=np.float32) / 255.0
    mr_img = np.asarray(mat.metallicRoughnessTexture.convert("RGB"), dtype=np.float32) / 255.0

    bc_tex = Texture(torch.from_numpy(bc_img).cuda(), TextureFilterMode.LINEAR, TextureWrapMode.CLAMP_TO_EDGE)
    rgh_tex = Texture(torch.from_numpy(mr_img[..., 1:2]).cuda(), TextureFilterMode.LINEAR, TextureWrapMode.CLAMP_TO_EDGE)
    met_tex = Texture(torch.from_numpy(mr_img[..., 2:3]).cuda(), TextureFilterMode.LINEAR, TextureWrapMode.CLAMP_TO_EDGE)

    pbr_mat = PbrMaterial(
        base_color_texture=bc_tex,
        base_color_factor=[1.0, 1.0, 1.0],
        metallic_texture=met_tex,
        metallic_factor=1.0,
        roughness_texture=rgh_tex,
        roughness_factor=1.0,
        alpha_mode=AlphaMode.OPAQUE,
    ).to("cuda")

    return MeshWithPbrMaterial(verts, faces, mat_ids, uv_per_face, [pbr_mat])


@torch.inference_mode()
def render_glb_multiview(
    glb_path: str,
    out_png: Optional[str] = None,
    resolution: int = 512,
    hdri_path: str = "/content/Pixal3D/assets/hdri/studio.exr",
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Render 6 studio PBR views of a .glb using GPU nvdiffrast + nvdiffrec_render.
    Returns (list of 6 HxWx3 uint8 RGB views, 2x3 labeled contact sheet uint8 RGB).
    """
    from pixal3d.renderers.pbr_mesh_renderer import EnvMap, PbrMeshRenderer

    scene = trimesh.load(glb_path, force="scene")
    mesh = _extract_single_mesh(scene)
    pbr_mesh = _trimesh_to_pbr_mesh(mesh)

    if os.path.exists(hdri_path):
        hdr = cv2.imread(hdri_path, cv2.IMREAD_UNCHANGED)
        hdr = cv2.cvtColor(hdr, cv2.COLOR_BGR2RGB)
        env_img = torch.from_numpy(hdr.astype(np.float32)).cuda()
    else:
        # Clean procedural soft studio dome fallback
        env_img = torch.ones((256, 512, 3), dtype=torch.float32, device="cuda") * 1.4
    envmap = EnvMap(env_img)

    renderer = PbrMeshRenderer(
        {"resolution": resolution, "near": 0.1, "far": 10.0, "ssaa": 2, "peel_layers": 1},
        device="cuda",
    )

    fov_rad = math.radians(40.0)
    f = 0.5 / math.tan(fov_rad / 2.0)
    intrinsics = torch.tensor(
        [[f, 0.0, 0.5], [0.0, f, 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda"
    )

    # 6 camera viewpoints around Y-up GLB mesh (GLB uses Y-up after glb transform!)
    radius = 1.95
    view_specs = [
        ("Front (0 deg)", 0.0, 12.0),
        ("Right (90 deg)", 90.0, 12.0),
        ("Back (180 deg)", 180.0, 12.0),
        ("Left (270 deg)", 270.0, 12.0),
        ("Top-3/4 (45 deg)", 45.0, 38.0),
        ("Normal Map (45 deg)", 45.0, 15.0),
    ]
    target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    views_rgb: list[np.ndarray] = []
    tiles: list[Image.Image] = []

    for idx, (label, az_deg, el_deg) in enumerate(view_specs):
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        eye = np.array(
            [
                radius * math.cos(el) * math.sin(az),
                radius * math.sin(el),
                radius * math.cos(el) * math.cos(az),
            ],
            dtype=np.float32,
        )
        extr = _look_at_extrinsics(eye, target, up)
        out = renderer.render(pbr_mesh, extr, intrinsics, envmap, use_envmap_bg=False)
        mask = out.mask.unsqueeze(0)  # [1, H, W]
        if idx == 5:
            # Surface normal map on clean light gray studio backdrop
            img_t = out.normal * mask + (1.0 - mask) * 0.92
        else:
            # PBR shaded render composited on clean light gray studio backdrop
            img_t = out.shaded * mask + (1.0 - mask) * 0.92
        rgb = (img_t.permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
        views_rgb.append(rgb)

        pil_tile = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_tile)
        draw.rectangle([(6, 6), (210, 30)], fill=(20, 20, 25))
        draw.text((12, 11), label, fill=(245, 245, 245))
        tiles.append(pil_tile)

    # Assemble 2x3 contact sheet
    sheet = Image.new("RGB", (resolution * 3, resolution * 2), (235, 235, 235))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, 3)
        sheet.paste(tile, (c * resolution, r * resolution))

    sheet_np = np.asarray(sheet)
    if out_png:
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        sheet.save(out_png)
    return views_rgb, sheet_np


def _compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    x = img1.astype(np.float64) / 255.0
    y = img2.astype(np.float64) / 255.0
    c1, c2 = 0.01**2, 0.03**2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    sig_x = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
    sig_y = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
    sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    )
    return float(ssim_map.mean())


def compare_glbs(
    ref_glb: str,
    opt_glb: str,
    out_compare_png: Optional[str] = None,
    num_surface_samples: int = 50000,
    resolution: int = 512,
) -> dict:
    """
    Quantitatively verify 0% quality loss between a reference .glb and optimized .glb:
      - Bidirectional Chamfer distance & 99th-percentile Hausdorff distance on 50k surface points
      - Multi-view studio PBR render PSNR (dB), SSIM, and LPIPS across 5 camera angles + normal map
      - Optional side-by-side visual comparison PNG (Ref | Opt | 5x Abs Diff)
    """
    m_ref = _extract_single_mesh(trimesh.load(ref_glb, force="scene"))
    m_opt = _extract_single_mesh(trimesh.load(opt_glb, force="scene"))

    rng = np.random.default_rng(42)
    np.random.seed(42)
    pts_ref, _ = trimesh.sample.sample_surface(m_ref, num_surface_samples, seed=42)
    pts_opt, _ = trimesh.sample.sample_surface(m_opt, num_surface_samples, seed=42)

    d_ref_to_opt, _ = cKDTree(pts_opt).query(pts_ref, workers=-1)
    d_opt_to_ref, _ = cKDTree(pts_ref).query(pts_opt, workers=-1)
    chamfer_l1 = float(0.5 * (d_ref_to_opt.mean() + d_opt_to_ref.mean()))
    chamfer_l2 = float(0.5 * ((d_ref_to_opt**2).mean() + (d_opt_to_ref**2).mean()))
    hausdorff_99 = float(max(np.percentile(d_ref_to_opt, 99), np.percentile(d_opt_to_ref, 99)))

    # Multi-view studio PBR renders
    views_ref, sheet_ref = render_glb_multiview(ref_glb, resolution=resolution)
    views_opt, sheet_opt = render_glb_multiview(opt_glb, resolution=resolution)

    psnrs, ssims = [], []
    for vr, vo in zip(views_ref[:5], views_opt[:5]):
        mse = float(np.mean((vr.astype(np.float64) - vo.astype(np.float64)) ** 2))
        psnr = 99.0 if mse < 1e-10 else float(10.0 * math.log10((255.0**2) / mse))
        psnrs.append(psnr)
        ssims.append(_compute_ssim(vr, vo))

    # Optional LPIPS perceptual similarity
    lpips_val = None
    try:
        import lpips

        loss_fn = lpips.LPIPS(net="alex").cuda().eval()
        scores = []
        with torch.inference_mode():
            for vr, vo in zip(views_ref[:5], views_opt[:5]):
                tr = torch.from_numpy(vr).permute(2, 0, 1).unsqueeze(0).float().cuda() / 127.5 - 1.0
                to = torch.from_numpy(vo).permute(2, 0, 1).unsqueeze(0).float().cuda() / 127.5 - 1.0
                scores.append(float(loss_fn(tr, to).item()))
        lpips_val = round(float(np.mean(scores)), 5)
        del loss_fn
        torch.cuda.empty_cache()
    except Exception:
        pass

    if out_compare_png:
        # Build 3-row visual comparison: Row 1=Ref(Front,Right,Back,Top3/4), Row 2=Opt, Row 3=5x AbsDiff
        pick = [0, 1, 2, 4]
        w_cell = 384
        canvas = Image.new("RGB", (w_cell * len(pick), w_cell * 3), (240, 240, 240))
        row_labels = ["Baseline v1.0", "Optimized v2.0", "5x Amplified Diff"]
        for col, vi in enumerate(pick):
            ir = Image.fromarray(views_ref[vi]).resize((w_cell, w_cell), Image.Resampling.LANCZOS)
            io = Image.fromarray(views_opt[vi]).resize((w_cell, w_cell), Image.Resampling.LANCZOS)
            diff_arr = np.clip(np.abs(views_ref[vi].astype(np.int16) - views_opt[vi].astype(np.int16)) * 5, 0, 255).astype(np.uint8)
            idiff = Image.fromarray(diff_arr).resize((w_cell, w_cell), Image.Resampling.LANCZOS)
            for row, (im, lbl) in enumerate(zip((ir, io, idiff), row_labels)):
                if col == 0:
                    d = ImageDraw.Draw(im)
                    d.rectangle([(6, 6), (170, 30)], fill=(20, 20, 25))
                    d.text((12, 11), lbl, fill=(255, 255, 255))
                canvas.paste(im, (col * w_cell, row * w_cell))
        os.makedirs(os.path.dirname(os.path.abspath(out_compare_png)), exist_ok=True)
        canvas.save(out_compare_png)

    return {
        "ref_glb": ref_glb,
        "opt_glb": opt_glb,
        "chamfer_l1": round(chamfer_l1, 6),
        "chamfer_l2": round(chamfer_l2, 8),
        "hausdorff_99p": round(hausdorff_99, 6),
        "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        "min_psnr_db": round(float(np.min(psnrs)), 2),
        "mean_ssim": round(float(np.mean(ssims)), 5),
        "min_ssim": round(float(np.min(ssims)), 5),
        "mean_lpips": lpips_val,
        "per_view_psnr_db": [round(x, 2) for x in psnrs],
        "per_view_ssim": [round(x, 5) for x in ssims],
    }


def main():
    parser = argparse.ArgumentParser(description="Validate, render, and compare Pixal3D .glb assets.")
    parser.add_argument("--glb", required=True, help="Path to generated .glb file")
    parser.add_argument("--ref", default=None, help="Optional baseline reference .glb for zero-loss comparison")
    parser.add_argument("--render", default=None, help="Output path for 6-view studio PBR contact sheet PNG")
    parser.add_argument("--compare", default=None, help="Output path for side-by-side comparison PNG")
    parser.add_argument("--resolution", type=int, default=512, help="Render resolution per view tile")
    parser.add_argument("--json-out", default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    report = {"validation": validate_glb(args.glb)}
    if args.render:
        render_glb_multiview(args.glb, out_png=args.render, resolution=args.resolution)
        report["render_png"] = args.render

    if args.ref:
        report["ref_validation"] = validate_glb(args.ref)
        report["comparison"] = compare_glbs(
            args.ref, args.glb, out_compare_png=args.compare, resolution=args.resolution
        )

    out_text = json.dumps(report, indent=2)
    print(out_text)
    if args.json_out:
        Path(args.json_out).write_text(out_text, encoding="utf-8")

    if not report["validation"]["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
