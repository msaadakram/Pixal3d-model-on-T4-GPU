"""
T4-safe (16 GB VRAM, Turing sm_75) and low-RAM-safe (12 GB host RAM)
disk-backed stage-by-stage inference engine for TencentARC/Pixal3D.

Key adaptations for NVIDIA Tesla T4 + 12 GB RAM environments:
  1. Forces ATTN_BACKEND=sdpa and SPARSE_ATTN_BACKEND=sdpa (no flash-attn on sm_75).
  2. Overrides bfloat16 flow checkpoints to float16 on compute capability < 8.0.
  3. Streams safetensors weights key-by-key into target precision and runs strictly
     one stage on GPU/RAM at a time, unloading immediately after each stage.
  4. Uses a single shared DINOv3-ViT-L + NAF extractor per stage and projects only
     active sparse coordinates instead of dense 64^3 grids (6-10x lower memory).
  5. Automatically falls back from gated briaai/RMBG-2.0 to public ZhengPeng7/BiRefNet
     when HF authentication is not configured.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from typing import Callable, Optional

# Configure runtime environment BEFORE importing torch / pixal3d / o_voxel
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"

_REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if _REPO_DIR not in sys.path:
    sys.path.insert(0, _REPO_DIR)

os.environ.setdefault(
    "FLEX_GEMM_AUTOTUNE_CACHE_PATH",
    os.path.join(_REPO_DIR, "autotune_cache.json"),
)
os.environ.setdefault("FLEX_GEMM_AUTOTUNER_VERBOSE", "0")

import numpy as np
import torch
import torch.nn.functional as F
import types
from PIL import Image
from safetensors import safe_open
from torchvision import transforms

MOGE_MODEL_NAME = "microsoft/moge-2-vitl"
MODEL_PATH = "TencentARC/Pixal3D"
DINOV3_MODEL_NAME = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
PUBLIC_REMBG_MODEL = "ZhengPeng7/BiRefNet"

PBR_ATTR_LAYOUT = {
    "base_color": slice(0, 3),
    "metallic": slice(3, 4),
    "roughness": slice(4, 5),
    "alpha": slice(5, 6),
}

IMAGE_COND_CONFIGS = {
    "ss": {
        "model_name": DINOV3_MODEL_NAME,
        "image_size": 512,
        "grid_resolution": 16,
        "use_naf_upsample": False,
        "naf_target_size": None,
    },
    "shape_512": {
        "model_name": DINOV3_MODEL_NAME,
        "image_size": 512,
        "grid_resolution": 32,
        "use_naf_upsample": True,
        "naf_target_size": (512, 512),
    },
    "shape_1024": {
        "model_name": DINOV3_MODEL_NAME,
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": (512, 512),
    },
    "tex_1024": {
        "model_name": DINOV3_MODEL_NAME,
        "image_size": 1024,
        "grid_resolution": 64,
        "use_naf_upsample": True,
        "naf_target_size": (1024, 1024),
    },
}


def free_memory() -> None:
    """Aggressively reclaim CPU RAM and CUDA VRAM between stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def is_turing_or_older() -> bool:
    """True on NVIDIA T4 (sm_75) and earlier GPUs without native BF16 Tensor Cores."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major < 8


def configure_flex_gemm_for_t4() -> None:
    """
    Configure FlexGEMM Triton kernels for NVIDIA Turing (sm_75, 64 KB shared mem):
    - Disable TF32 (Ampere+ only).
    - Use masked_implicit_gemm (avoids nested SPLITK autotuner).
    - Pin a single Turing-sized 64x64x32 (num_stages=2, num_warps=4) tile so Triton
      never stalls compiling oversized 128x256x64 Ampere/Hopper tiles.
    """
    if not is_turing_or_older():
        return
    import triton
    import flex_gemm
    from flex_gemm.kernels.triton.spconv import config as fg_cfg
    from flex_gemm.kernels.triton.spconv.sparse_submanifold_conv_fwd_masked_implicit_gemm import (
        sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel,
    )
    from flex_gemm.kernels.triton.spconv.sparse_conv_masked_implicit_gemm import (
        sparse_conv_fwd_masked_implicit_gemm_kernel,
    )
    from pixal3d.modules.sparse.conv import config as sparse_conv_cfg

    turing_tile = [triton.Config({"B1": 64, "B2": 64, "BK": 32}, num_stages=2, num_warps=4)]
    fg_cfg.allow_tf32 = False
    sparse_submanifold_conv_fwd_masked_implicit_gemm_kernel.configs = turing_tile
    sparse_conv_fwd_masked_implicit_gemm_kernel.configs = turing_tile
    sparse_conv_cfg.FLEX_GEMM_ALGO = "masked_implicit_gemm"
    flex_gemm.ops.spconv.set_algorithm(flex_gemm.ops.spconv.Algorithm.MASKED_IMPLICIT_GEMM)
    print("[T4-Engine] Configured FlexGEMM for Turing sm_75 (masked_implicit_gemm, 64x64x32).", flush=True)


def log_mem(tag: str) -> None:
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024**3
        resv = torch.cuda.memory_reserved() / 1024**3
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"[Mem:{tag}] VRAM alloc={alloc:.2f}GB reserved={resv:.2f}GB peak={peak:.2f}GB", flush=True)


def _resolve_hf_or_local(base_path: str, rel_file: str) -> str:
    local_candidate = os.path.join(base_path, rel_file)
    if os.path.exists(local_candidate):
        return local_candidate
    from huggingface_hub import hf_hub_download

    return hf_hub_download(base_path, rel_file)


def load_pipeline_args(model_path: str = MODEL_PATH, config_file: str = "pipeline.json") -> dict:
    cfg_path = _resolve_hf_or_local(model_path, config_file)
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)["args"]


def _fp32_residual_dense_cross_forward(self, x, mod, context, phases=None):
    """Run all heavy matmuls/SDPA in native T4 fp16 while accumulating residual stream in fp32."""
    compute_dtype = mod.dtype
    x_f32 = x.float()
    if self.share_mod:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.float() + mod.float()
        ).chunk(6, dim=1)
    else:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(mod).float().chunk(6, dim=1)
        )
    h = self.norm1(x_f32)
    h = (h * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)).to(compute_dtype)
    h = self.self_attn(h, phases=phases)
    x_f32 = x_f32 + h.float() * gate_msa.unsqueeze(1)
    h = self.norm2(x_f32).to(compute_dtype)
    h = self.cross_attn(h, context)
    x_f32 = x_f32 + h.float()
    h = self.norm3(x_f32)
    h = (h * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)).to(compute_dtype)
    h = self.mlp(h)
    x_f32 = x_f32 + h.float() * gate_mlp.unsqueeze(1)
    return x_f32


def _fp32_residual_sparse_cross_forward(self, x, mod, context):
    """Run all heavy sparse matmuls/SDPA in native T4 fp16 while accumulating residual stream in fp32."""
    compute_dtype = mod.dtype
    x_f32 = x.float()
    if self.share_mod:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.float() + mod.float()
        ).chunk(6, dim=1)
    else:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(mod).float().chunk(6, dim=1)
        )
    h = x_f32.replace(self.norm1(x_f32.feats))
    h = h.replace((h.feats * (1.0 + scale_msa) + shift_msa).to(compute_dtype))
    h = self.self_attn(h)
    x_f32 = x_f32.replace(x_f32.feats + h.feats.float() * gate_msa)
    h = x_f32.replace(self.norm2(x_f32.feats).to(compute_dtype))
    h = self.cross_attn(h, context)
    x_f32 = x_f32.replace(x_f32.feats + h.feats.float())
    h = x_f32.replace(self.norm3(x_f32.feats))
    h = h.replace((h.feats * (1.0 + scale_mlp) + shift_mlp).to(compute_dtype))
    h = self.mlp(h)
    x_f32 = x_f32.replace(x_f32.feats + h.feats.float() * gate_mlp)
    return x_f32


def _enable_fp32_residual_stream(model: torch.nn.Module) -> None:
    """Attach fp32 residual accumulation to DiT blocks converted from bf16 to fp16 on sm_75."""
    from pixal3d.modules.transformer.modulated import ModulatedTransformerCrossBlock
    from pixal3d.modules.sparse.transformer.modulated import ModulatedSparseTransformerCrossBlock

    patched = 0
    for mod in model.modules():
        if isinstance(mod, ModulatedSparseTransformerCrossBlock):
            mod._forward = types.MethodType(_fp32_residual_sparse_cross_forward, mod)
            patched += 1
        elif isinstance(mod, ModulatedTransformerCrossBlock):
            mod._forward = types.MethodType(_fp32_residual_dense_cross_forward, mod)
            patched += 1
    if patched:
        print(f"[T4-Engine] Enabled fp32 residual stream on {patched} fp16 DiT blocks.", flush=True)


def _materialize_non_buffer_tensors(model: torch.nn.Module, device: str) -> None:
    """Recompute non-registered tensor attributes (e.g. SparseRotaryPositionEmbedder.freqs) left on meta device."""
    from pixal3d.modules.attention.rope import RotaryPositionEmbedder
    from pixal3d.modules.sparse.attention.rope import SparseRotaryPositionEmbedder

    for mname, mod in model.named_modules():
        if isinstance(mod, (SparseRotaryPositionEmbedder, RotaryPositionEmbedder)):
            freqs_attr = getattr(mod, "freqs", None)
            if isinstance(freqs_attr, torch.Tensor) and freqs_attr.is_meta:
                freqs = torch.arange(mod.freq_dim, dtype=torch.float32, device=device) / mod.freq_dim
                mod.freqs = mod.rope_freq[0] / (mod.rope_freq[1] ** freqs)
        for attr, val in mod.__dict__.items():
            if isinstance(val, torch.Tensor) and val.is_meta:
                raise RuntimeError(f"Unmaterialized meta tensor left on {mname}.{attr} ({type(mod).__name__})")


def load_model_streaming(
    model_path: str,
    subpath: str,
    device: str = "cuda",
    force_fp16_on_turing: bool = True,
) -> torch.nn.Module:
    """
    Stream a Pixal3D checkpoint from safetensors key-by-key into a freshly
    constructed model (avoiding holding both 5.5 GB fp32 dict and model in RAM).
    Overrides bfloat16 -> float16 on Turing (sm_75) GPUs with fp32 residual accumulation.
    """
    from pixal3d import models as pixal3d_models

    # Determine repo/local paths
    local_json = os.path.join(model_path, f"{subpath}.json")
    local_st = os.path.join(model_path, f"{subpath}.safetensors")
    if os.path.exists(local_json) and os.path.exists(local_st):
        cfg_file, st_file = local_json, local_st
    else:
        from huggingface_hub import hf_hub_download

        cfg_file = hf_hub_download(model_path, f"{subpath}.json")
        st_file = hf_hub_download(model_path, f"{subpath}.safetensors")

    with open(cfg_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    model_args = dict(config["args"])
    converted_bf16_to_fp16 = False
    if force_fp16_on_turing and is_turing_or_older():
        req_dtype = str(model_args.get("dtype", "")).lower()
        if req_dtype in ("bf16", "bfloat16"):
            print(f"[T4-Engine] Overriding {subpath} dtype: {req_dtype} -> float16 (sm_75)", flush=True)
            model_args["dtype"] = "float16"
            converted_bf16_to_fp16 = True

    # Construct model on meta device (0 RAM, skips 1.3B CPU random init) then stream directly to GPU
    model_cls = pixal3d_models.__getattr__(config["name"])
    with torch.device("meta"):
        model = model_cls(**model_args)
    if converted_bf16_to_fp16:
        _enable_fp32_residual_stream(model)

    model.to_empty(device=device)
    _materialize_non_buffer_tensors(model, device=device)

    # Stream weights key-by-key from disk directly onto target device & dtype
    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())
    st_device = str(device)
    with safe_open(st_file, framework="pt", device=st_device) as sf:
        for key in sf.keys():
            if key in param_map:
                target = param_map[key]
                tensor = sf.get_tensor(key)
                target.data.copy_(tensor.to(dtype=target.dtype))
                del tensor
            elif key in buf_map:
                target = buf_map[key]
                tensor = sf.get_tensor(key)
                target.data.copy_(tensor.to(dtype=target.dtype))
                del tensor

    model.eval()
    model.requires_grad_(False)
    free_memory()
    return model


# ============================================================================
# Stage 0a: Image Preprocessing & Background Removal
# ============================================================================

def _load_rembg_model(preferred_model: str):
    from pixal3d.pipelines.rembg.BiRefNet import BiRefNet

    has_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    if preferred_model == "briaai/RMBG-2.0" and not has_token:
        print(
            f"[Rembg] HF_TOKEN not set; using public {PUBLIC_REMBG_MODEL} instead of gated {preferred_model}.",
            flush=True,
        )
        return BiRefNet(model_name=PUBLIC_REMBG_MODEL)

    try:
        return BiRefNet(model_name=preferred_model)
    except Exception as exc:
        print(
            f"[Rembg] Failed to load {preferred_model} ({type(exc).__name__}: {exc}); "
            f"falling back to public {PUBLIC_REMBG_MODEL}.",
            flush=True,
        )
        return BiRefNet(model_name=PUBLIC_REMBG_MODEL)


def preprocess_image_stage(
    image: Image.Image,
    rembg_model_name: str = "briaai/RMBG-2.0",
    bg_color: tuple[int, int, int] = (0, 0, 0),
    device: str = "cuda",
) -> Image.Image:
    """Remove background (if opaque), square-crop around foreground, and composite."""
    has_alpha = False
    if image.mode == "RGBA":
        alpha = np.array(image)[:, :, 3]
        if not np.all(alpha == 255):
            has_alpha = True

    max_size = max(image.size)
    scale = min(1.0, 1024.0 / max_size)
    if scale < 1.0:
        image = image.resize(
            (int(image.width * scale), int(image.height * scale)),
            Image.Resampling.LANCZOS,
        )

    if has_alpha:
        output = image
    else:
        rgb_img = image.convert("RGB")
        rembg_model = _load_rembg_model(rembg_model_name)
        rembg_model.to(device)
        try:
            output = rembg_model(rgb_img)
        finally:
            rembg_model.cpu()
            del rembg_model
            free_memory()

    output_np = np.array(output)
    alpha = output_np[:, :, 3]
    fg_pixels = np.argwhere(alpha > 0.8 * 255)
    if fg_pixels.size == 0:
        fg_pixels = np.argwhere(alpha > 0.2 * 255)

    if fg_pixels.size > 0:
        x_min, y_min = int(np.min(fg_pixels[:, 1])), int(np.min(fg_pixels[:, 0]))
        x_max, y_max = int(np.max(fg_pixels[:, 1])), int(np.max(fg_pixels[:, 0]))
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        size = max(1, int(max(x_max - x_min, y_max - y_min) * 1.1))
        bbox = (int(cx - size // 2), int(cy - size // 2), int(cx + size // 2), int(cy + size // 2))
        output = output.crop(bbox)

    output_f = np.array(output).astype(np.float32) / 255.0
    rgb = output_f[:, :, :3]
    a = output_f[:, :, 3:4]
    bg = np.array(bg_color, dtype=np.float32) / 255.0
    comp = rgb * a + bg * (1.0 - a)
    return Image.fromarray((np.clip(comp, 0.0, 1.0) * 255.0).astype(np.uint8))


# ============================================================================
# Stage 0b: Camera Estimation (MoGe-2)
# ============================================================================

def compute_f_pixels(camera_angle_x: float, resolution: int) -> float:
    focal_length = 16.0 / math.tan(camera_angle_x / 2.0)
    return float(focal_length * resolution / 32.0)


def distance_from_fov(
    camera_angle_x: float,
    grid_point: torch.Tensor,
    target_point: torch.Tensor,
    mesh_scale: float,
    image_resolution: int,
) -> float:
    rotation_matrix = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    gp = (grid_point.to(torch.float32) @ rotation_matrix.T) / mesh_scale / 2.0
    xw, yw = float(gp[0].item()), float(gp[1].item())
    xt = float(target_point[0].item())
    f_pixels = compute_f_pixels(camera_angle_x, image_resolution)
    x_ndc = xt - image_resolution / 2.0
    return float(f_pixels * xw / x_ndc - yw)


def estimate_camera_stage(
    image_preprocessed: Image.Image,
    manual_fov: float = -1.0,
    mesh_scale: float = 1.0,
    extend_pixel: int = 0,
    image_resolution: int = 512,
    device: str = "cuda",
) -> dict:
    grid_point = torch.tensor([-1.0, 0.0, 0.0])
    target_point = torch.tensor([0 - extend_pixel, image_resolution - 1 + extend_pixel])

    if manual_fov > 0:
        camera_angle_x = float(manual_fov)
        distance = distance_from_fov(camera_angle_x, grid_point, target_point, mesh_scale, image_resolution)
        print(f"[Camera] Manual FOV={math.degrees(camera_angle_x):.2f} deg, distance={distance:.4f}", flush=True)
        return {"camera_angle_x": camera_angle_x, "distance": distance, "mesh_scale": mesh_scale}

    print("[Camera] Loading MoGe-2 for FOV estimation...", flush=True)
    from moge.model.v2 import MoGeModel

    moge_model = MoGeModel.from_pretrained(MOGE_MODEL_NAME).to(device)
    moge_model.eval()
    try:
        pil_rgb = image_preprocessed.convert("RGB")
        width, _ = pil_rgb.size
        image_np = np.array(pil_rgb).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).to(device)
        with torch.no_grad():
            output = moge_model.infer(image_tensor)
        intrinsics = output["intrinsics"].squeeze().cpu().numpy()
        fx = float(intrinsics[0, 0]) * width
        camera_angle_x = 2.0 * math.atan(width / (2.0 * fx))
        distance = distance_from_fov(camera_angle_x, grid_point, target_point, mesh_scale, image_resolution)
        print(
            f"[Camera] MoGe-2 camera_angle_x={camera_angle_x:.4f} rad "
            f"({math.degrees(camera_angle_x):.2f} deg), distance={distance:.4f}",
            flush=True,
        )
    finally:
        moge_model.cpu()
        del moge_model
        free_memory()

    return {"camera_angle_x": camera_angle_x, "distance": distance, "mesh_scale": mesh_scale}


# ============================================================================
# Shared Single-Instance DINOv3 + NAF Projection Feature Extractor
# ============================================================================

def _project_and_sample(
    features_bchw: torch.Tensor,
    points_3d: torch.Tensor,
    camera_angle_x: float,
    distance: float,
    mesh_scale: float,
    image_resolution: int,
) -> torch.Tensor:
    """
    Project selected 3D points (shape [K, 3]) to 2D image space and bilinearly
    sample features_bchw ([1, C, H, W]). Bit-for-bit identical to ProjGrid.forward
    restricted to those coordinates, without allocating a full R^3 grid.
    """
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import (
        project_points_to_image_batch,
        sample_features,
    )

    device = features_bchw.device
    pts = points_3d.to(device=device, dtype=torch.float32) / mesh_scale / 2.0
    transform_matrix = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -distance],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    cam_angle = torch.tensor([camera_angle_x], dtype=torch.float32, device=device)
    image_points, _, _ = project_points_to_image_batch(pts, transform_matrix, cam_angle, image_resolution)
    image_points_norm = (image_points + 0.5) / image_resolution * 2.0 - 1.0
    sampled = sample_features(features_bchw.float(), image_points_norm)  # [1, C, K]
    return sampled.permute(0, 2, 1)  # [1, K, C]


def _build_3d_points(grid_resolution: int, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return rotated 3D grid points for either the full R^3 grid or sparse coords [N, 4]."""
    one_dim = torch.linspace(-1.0, 1.0, grid_resolution, dtype=torch.float32)
    rot = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        dtype=torch.float32,
    )
    if coords is None:
        gx, gy, gz = torch.meshgrid(one_dim, one_dim, one_dim, indexing="ij")
        pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
    else:
        c_cpu = coords.detach().cpu().long()
        pts = torch.stack((one_dim[c_cpu[:, 1]], one_dim[c_cpu[:, 2]], one_dim[c_cpu[:, 3]]), dim=-1)
    return torch.matmul(pts, rot.T)


@torch.no_grad()
def extract_proj_cond_stage(
    image: Image.Image,
    stage_key: str,
    camera_params: dict,
    coords: Optional[torch.Tensor] = None,
    grid_resolution_override: Optional[int] = None,
    device: str = "cuda",
    out_dtype: torch.dtype = torch.float16,
) -> dict:
    """
    Extract DINOv3 (+ optional NAF upsampler) view-aligned conditioning for a single
    stage, immediately freeing DINOv3 and NAF from GPU/RAM afterwards.
    """
    from transformers import DINOv3ViTModel
    from pixal3d.modules.sparse import SparseTensor

    cfg = IMAGE_COND_CONFIGS[stage_key]
    image_size = cfg["image_size"]
    grid_res = grid_resolution_override or cfg["grid_resolution"]
    use_naf = cfg["use_naf_upsample"]
    naf_target_size = cfg["naf_target_size"]

    # Prepare image tensor [1, 3, H, W] in [0, 1]
    img_resized = image.resize((image_size, image_size), Image.Resampling.LANCZOS).convert("RGB")
    img_np = np.array(img_resized).astype(np.float32) / 255.0
    img_raw = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)

    img_norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )(img_raw)

    # 1) DINOv3 forward -> immediately unload DINOv3 before NAF
    dino = DINOv3ViTModel.from_pretrained(cfg["model_name"]).to(device)
    dino.eval()
    try:
        patch_size = dino.config.patch_size
        patch_num = image_size // patch_size
        num_reg = getattr(dino.config, "num_register_tokens", 4)
        inp = img_norm.to(dino.embeddings.patch_embeddings.weight.dtype)
        hidden = dino.embeddings(inp, bool_masked_pos=None)
        pos_emb = dino.rope_embeddings(inp)
        for layer_module in dino.layer:
            hidden = layer_module(hidden, position_embeddings=pos_emb)
        z = F.layer_norm(hidden, hidden.shape[-1:])
        z_cls = z[:, 0:1]
        z_reg = z[:, 1 : 1 + num_reg]
        z_patch = z[:, 1 + num_reg :]
        z_global = torch.cat([z_cls, z_reg], dim=1).detach()
        lr_bchw = z_patch.reshape(1, patch_num, patch_num, -1).permute(0, 3, 1, 2).contiguous().detach()
    finally:
        dino.cpu()
        del dino, img_norm
        free_memory()

    # Build only needed 3D points (sparse coords for shape/tex stages, 16^3 for ss)
    pts_3d = _build_3d_points(grid_res, coords=coords)
    cam_angle = float(camera_params["camera_angle_x"])
    cam_dist = float(camera_params["distance"])
    mesh_scale = float(camera_params.get("mesh_scale", 1.0))

    z_proj_lr = _project_and_sample(lr_bchw, pts_3d, cam_angle, cam_dist, mesh_scale, image_size)

    if use_naf:
        # 2) NAF upsampling on GPU, then immediately unload NAF and hr_features
        naf_model = torch.hub.load("valeoai/NAF", "naf", pretrained=True, device=device, trust_repo=True)
        naf_model.eval()
        naf_model.requires_grad_(False)
        try:
            # For 1024x1024 NAF output on 15GB T4, run NAF in fp16 to save ~2GB VRAM
            use_half_naf = is_turing_or_older() and naf_target_size[0] >= 1024
            if use_half_naf:
                naf_model = naf_model.half()
                if hasattr(naf_model, "image_encoder") and hasattr(naf_model.image_encoder, "rope"):
                    naf_model.image_encoder.rope.dtype = torch.float16
                hr_bchw = naf_model(img_raw.half(), lr_bchw.half(), naf_target_size)
            else:
                hr_bchw = naf_model(img_raw, lr_bchw, naf_target_size)
            z_proj_hr = _project_and_sample(hr_bchw, pts_3d, cam_angle, cam_dist, mesh_scale, image_size)
            del hr_bchw
        finally:
            naf_model.cpu()
            del naf_model
            free_memory()

        z_proj = torch.cat([z_proj_lr, z_proj_hr], dim=-1)
        del z_proj_lr, z_proj_hr
    else:
        z_proj = z_proj_lr

    del lr_bchw, img_raw, pts_3d
    free_memory()

    z_global = z_global.to(dtype=out_dtype)
    z_proj = z_proj.to(dtype=out_dtype)

    if coords is not None:
        z_proj_sparse = z_proj.squeeze(0)  # [N, C]
        coords_dev = coords.to(device)
        return {
            "cond": {"global": z_global, "proj": SparseTensor(feats=z_proj_sparse, coords=coords_dev)},
            "neg_cond": {
                "global": torch.zeros_like(z_global),
                "proj": SparseTensor(feats=torch.zeros_like(z_proj_sparse), coords=coords_dev),
            },
        }
    return {
        "cond": {"global": z_global, "proj": z_proj},
        "neg_cond": {"global": torch.zeros_like(z_global), "proj": torch.zeros_like(z_proj)},
    }


# ============================================================================
# End-to-End T4-Safe Streaming Inference Pipeline
# ============================================================================

@torch.no_grad()
def run_pixal3d_t4(
    image_path: str,
    output_path: str,
    resolution: int = 1024,
    texture_size: int = 2048,
    decimation_target: int = 500000,
    seed: int = 42,
    manual_fov: float = -1.0,
    model_path: str = MODEL_PATH,
    max_num_tokens: int = 49152,
    ss_sampling_steps: int = 12,
    shape_slat_sampling_steps: int = 12,
    tex_slat_sampling_steps: int = 12,
    on_stage: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Run full Pixal3D Image-to-3D cascade safely on a Tesla T4 (15 GB VRAM, sm_75)
    with 12 GB host RAM. Saves the final PBR-textured .glb to output_path.
    """
    from pixal3d.modules.sparse import SparseTensor
    from pixal3d.pipelines import samplers
    from pixal3d.representations import MeshWithVoxel
    import o_voxel

    def _notify(stage: str) -> None:
        print(f"[Pixal3D-T4] >>> Stage: {stage}", flush=True)
        if on_stage is not None:
            on_stage(stage)

    t0 = time.time()
    device = torch.device("cuda")
    if is_turing_or_older() and resolution > 1024:
        print(f"[Pixal3D-T4] Capping resolution from {resolution} to 1024 on T4.", flush=True)
        resolution = 1024

    torch.cuda.reset_peak_memory_stats()
    free_memory()
    configure_flex_gemm_for_t4()

    # Load lightweight pipeline.json metadata only (~4 KB)
    args = load_pipeline_args(model_path)
    model_paths = args["models"]

    ss_sampler = getattr(samplers, args["sparse_structure_sampler"]["name"])(
        **args["sparse_structure_sampler"]["args"]
    )
    ss_params = {**args["sparse_structure_sampler"]["params"], "steps": ss_sampling_steps}

    shape_sampler = getattr(samplers, args["shape_slat_sampler"]["name"])(
        **args["shape_slat_sampler"]["args"]
    )
    shape_params = {**args["shape_slat_sampler"]["params"], "steps": shape_slat_sampling_steps}

    tex_sampler = getattr(samplers, args["tex_slat_sampler"]["name"])(
        **args["tex_slat_sampler"]["args"]
    )
    tex_params = {**args["tex_slat_sampler"]["params"], "steps": tex_slat_sampling_steps}

    shape_norm = args["shape_slat_normalization"]
    tex_norm = args["tex_slat_normalization"]
    rembg_name = args.get("rembg_model", {}).get("args", {}).get("model_name", PUBLIC_REMBG_MODEL)

    # ---- Stage 0a: Preprocess Image ----
    _notify("preprocessing_image")
    raw_img = Image.open(image_path)
    image_preprocessed = preprocess_image_stage(raw_img, rembg_model_name=rembg_name, device="cuda")
    del raw_img
    log_mem("after_rembg")

    # ---- Stage 0b: Camera Estimation ----
    _notify("camera_estimation")
    camera_params = estimate_camera_stage(
        image_preprocessed,
        manual_fov=manual_fov,
        mesh_scale=1.0,
        extend_pixel=0,
        image_resolution=512,
        device="cuda",
    )
    log_mem("after_moge")

    torch.manual_seed(seed)
    cond_dtype = torch.float16 if is_turing_or_older() else torch.bfloat16

    # ---- Stage 1: Sparse Structure ----
    _notify("stage1_sparse_structure")
    cond_ss = extract_proj_cond_stage(
        image_preprocessed, "ss", camera_params, coords=None, device="cuda", out_dtype=cond_dtype
    )
    ss_flow = load_model_streaming(model_path, model_paths["sparse_structure_flow_model"], device="cuda")
    try:
        noise = torch.randn(1, ss_flow.in_channels, ss_flow.resolution, ss_flow.resolution, ss_flow.resolution, device=device)
        z_s = ss_sampler.sample(
            ss_flow, noise, **cond_ss, **ss_params, verbose=True, tqdm_desc="Stage 1: Sparse Structure"
        ).samples
    finally:
        del ss_flow, cond_ss, noise
        free_memory()

    if not torch.isfinite(z_s).all():
        raise RuntimeError("Non-finite values detected in Stage 1 sparse structure latent (z_s).")

    ss_dec = load_model_streaming(model_path, model_paths["sparse_structure_decoder"], device="cuda")
    try:
        decoded = ss_dec(z_s) > 0
        ss_res = 32
        if ss_res != decoded.shape[2]:
            ratio = decoded.shape[2] // ss_res
            decoded = F.max_pool3d(decoded.float(), ratio, ratio, 0) > 0.5
        coords = torch.argwhere(decoded)[:, [0, 2, 3, 4]].int()
    finally:
        del ss_dec, z_s, decoded
        free_memory()
    print(f"[Pixal3D-T4] Stage 1 sparse coords: {coords.shape[0]} active voxels", flush=True)
    log_mem("after_stage1")

    # ---- Stage 2: Shape LR (512) ----
    _notify("stage2_shape_512")
    cond_shape_lr = extract_proj_cond_stage(
        image_preprocessed, "shape_512", camera_params, coords=coords, device="cuda", out_dtype=cond_dtype
    )
    shape_flow_512 = load_model_streaming(model_path, model_paths["shape_slat_flow_model_512"], device="cuda")
    try:
        noise_lr = SparseTensor(
            feats=torch.randn(coords.shape[0], shape_flow_512.in_channels, device=device),
            coords=coords,
        )
        lr_slat = shape_sampler.sample(
            shape_flow_512, noise_lr, **cond_shape_lr, **shape_params,
            verbose=True, tqdm_desc="Stage 2: Shape 512"
        ).samples
    finally:
        del shape_flow_512, cond_shape_lr, noise_lr, coords
        free_memory()

    shape_std = torch.tensor(shape_norm["std"], device=device)[None]
    shape_mean = torch.tensor(shape_norm["mean"], device=device)[None]
    lr_slat = lr_slat * shape_std + shape_mean
    if not torch.isfinite(lr_slat.feats).all():
        raise RuntimeError("Non-finite values detected in Stage 2 LR shape latent.")
    log_mem("after_stage2")

    # ---- Stage 3a: Upsample LR -> HR Coords ----
    _notify("stage3a_upsample_coords")
    shape_dec = load_model_streaming(model_path, model_paths["shape_slat_decoder"], device="cuda")
    try:
        shape_dec.low_vram = True
        hr_coords = shape_dec.upsample(lr_slat, upsample_times=4)
    finally:
        del shape_dec, lr_slat
        free_memory()

    lr_resolution = 512
    actual_hr_resolution = resolution
    while True:
        grid_res = actual_hr_resolution // 16
        quant_coords = torch.cat(
            [
                hr_coords[:, :1],
                ((hr_coords[:, 1:] + 0.5) / lr_resolution * (grid_res - 1)).round().int(),
            ],
            dim=1,
        )
        hr_coords_unique = quant_coords.unique(dim=0)
        if hr_coords_unique.shape[0] < max_num_tokens or actual_hr_resolution <= 1024:
            break
        actual_hr_resolution -= 128

    actual_grid_res = actual_hr_resolution // 16
    del hr_coords, quant_coords
    free_memory()
    print(
        f"[Pixal3D-T4] Stage 3a HR coords: {hr_coords_unique.shape[0]} tokens @ res={actual_hr_resolution}",
        flush=True,
    )

    # ---- Stage 3b: Shape HR (1024) ----
    _notify("stage3b_shape_1024")
    cond_shape_hr = extract_proj_cond_stage(
        image_preprocessed,
        "shape_1024",
        camera_params,
        coords=hr_coords_unique,
        grid_resolution_override=actual_grid_res,
        device="cuda",
        out_dtype=cond_dtype,
    )
    shape_flow_1024 = load_model_streaming(model_path, model_paths["shape_slat_flow_model_1024"], device="cuda")
    try:
        noise_hr = SparseTensor(
            feats=torch.randn(hr_coords_unique.shape[0], shape_flow_1024.in_channels, device=device),
            coords=hr_coords_unique,
        )
        hr_slat = shape_sampler.sample(
            shape_flow_1024, noise_hr, **cond_shape_hr, **shape_params,
            verbose=True, tqdm_desc=f"Stage 3b: Shape {actual_hr_resolution}"
        ).samples
    finally:
        del shape_flow_1024, cond_shape_hr, noise_hr, hr_coords_unique
        free_memory()

    shape_slat = hr_slat * shape_std + shape_mean
    del hr_slat
    if not torch.isfinite(shape_slat.feats).all():
        raise RuntimeError("Non-finite values detected in Stage 3b HR shape latent.")
    log_mem("after_stage3b")

    # ---- Stage 4: Texture SLat (1024) ----
    _notify("stage4_texture_1024")
    cond_tex = extract_proj_cond_stage(
        image_preprocessed,
        "tex_1024",
        camera_params,
        coords=shape_slat.coords,
        grid_resolution_override=actual_grid_res,
        device="cuda",
        out_dtype=cond_dtype,
    )
    tex_flow_1024 = load_model_streaming(model_path, model_paths["tex_slat_flow_model_1024"], device="cuda")
    try:
        shape_slat_normed = (shape_slat - shape_mean) / shape_std
        in_ch = tex_flow_1024.in_channels
        noise_tex = shape_slat_normed.replace(
            feats=torch.randn(
                shape_slat_normed.coords.shape[0],
                in_ch - shape_slat_normed.feats.shape[1],
                device=device,
            )
        )
        tex_slat = tex_sampler.sample(
            tex_flow_1024, noise_tex, concat_cond=shape_slat_normed, **cond_tex, **tex_params,
            verbose=True, tqdm_desc="Stage 4: Texture 1024"
        ).samples
    finally:
        del tex_flow_1024, cond_tex, noise_tex, shape_slat_normed
        free_memory()

    tex_std = torch.tensor(tex_norm["std"], device=device)[None]
    tex_mean = torch.tensor(tex_norm["mean"], device=device)[None]
    tex_slat = tex_slat * tex_std + tex_mean
    if not torch.isfinite(tex_slat.feats).all():
        raise RuntimeError("Non-finite values detected in Stage 4 texture latent.")
    log_mem("after_stage4")

    # ---- Stage 5: Decode Shape + Texture & Bake GLB ----
    _notify("stage5_decoding_and_glb_export")
    res = actual_hr_resolution
    shape_dec = load_model_streaming(model_path, model_paths["shape_slat_decoder"], device="cuda")
    try:
        shape_dec.set_resolution(res)
        shape_dec.low_vram = True
        meshes, subs = shape_dec(shape_slat, return_subs=True)
    finally:
        del shape_dec, shape_slat
        free_memory()

    # Temporarily stash decoded geometry on CPU while tex_dec runs to maximize VRAM headroom
    m = meshes[0]
    m.vertices = m.vertices.cpu()
    m.faces = m.faces.cpu()
    free_memory()

    tex_dec = load_model_streaming(model_path, model_paths["tex_slat_decoder"], device="cuda")
    try:
        tex_voxels = tex_dec(tex_slat, guide_subs=subs) * 0.5 + 0.5
    finally:
        del tex_dec, tex_slat, subs
        free_memory()

    torch.cuda.synchronize()
    m.vertices = m.vertices.cuda()
    m.faces = m.faces.cuda()
    v = tex_voxels[0]
    m.fill_holes()
    mesh_with_voxel = MeshWithVoxel(
        m.vertices,
        m.faces,
        origin=[-0.5, -0.5, -0.5],
        voxel_size=1.0 / res,
        coords=v.coords[:, 1:],
        attrs=v.feats,
        voxel_shape=torch.Size([*v.shape, *v.spatial_shape]),
        layout=PBR_ATTR_LAYOUT,
    )
    del meshes, tex_voxels, m, v
    free_memory()
    log_mem("before_to_glb")

    glb = o_voxel.postprocess.to_glb(
        vertices=mesh_with_voxel.vertices,
        faces=mesh_with_voxel.faces,
        attr_volume=mesh_with_voxel.attrs,
        coords=mesh_with_voxel.coords,
        attr_layout=PBR_ATTR_LAYOUT,
        grid_size=res,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation_target,
        texture_size=texture_size,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        use_tqdm=True,
    )
    del mesh_with_voxel
    free_memory()

    rot = np.array(
        [
            [-1, 0, 0, 0],
            [0, 0, -1, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )
    glb.apply_transform(rot)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    glb.export(output_path, extension_webp=True)
    del glb
    free_memory()

    elapsed = time.time() - t0
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[Pixal3D-T4] Done! Saved {output_path} ({size_mb:.2f} MB) in {elapsed:.1f}s", flush=True)
    log_mem("final")
    return output_path
