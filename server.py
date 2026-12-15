"""
Production-ready FastAPI service for TencentARC/Pixal3D (built on Microsoft TRELLIS.2),
engineered for NVIDIA Tesla T4 (16 GB VRAM, Turing sm_75) and 12 GB host RAM.

Endpoints:
  GET  /health               -> Service health, GPU name, and free/total VRAM
  POST /generate             -> Submit image and/or text prompt job (returns job_id)
  GET  /jobs/{job_id}        -> Poll job status (queued|processing|completed|failed)
  GET  /jobs/{job_id}/download -> Stream generated .glb (Content-Type: model/gltf-binary)
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import logging
import os
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

# Enforce T4-safe runtime configuration BEFORE importing torch/pixal3d
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ["ATTN_BACKEND"] = "sdpa"
os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import httpx
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from pixal3d_t4_engine import free_memory, is_turing_or_older, run_pixal3d_t4

# ============================================================================
# Configuration & Logging
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pixal3d.server")

OUTPUTS_DIR = BASE_DIR / "outputs"
TMP_INPUTS_DIR = BASE_DIR / "tmp_inputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
TMP_INPUTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
MAX_RESOLUTION_T4 = 1024
DEFAULT_SDXL_MODEL = os.environ.get("TEXT2IMG_MODEL", "stabilityai/sdxl-turbo")
EXTERNAL_TEXT2IMG_URL = os.environ.get("TEXT2IMG_API_URL", "").strip()
EXTERNAL_TEXT2IMG_KEY = os.environ.get("TEXT2IMG_API_KEY", "").strip()


# ============================================================================
# Job State & Concurrency Control
# ============================================================================

@dataclass
class JobRecord:
    job_id: str
    status: str = "queued"  # queued | processing | completed | failed
    error: Optional[str] = None
    stage: str = "queued"
    prompt: Optional[str] = None
    resolution: int = 1024
    texture_size: int = 2048
    output_path: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    def to_status_dict(self) -> dict:
        data = {
            "job_id": self.job_id,
            "status": self.status,
            "error": self.error,
            "stage": self.stage,
            "resolution": self.resolution,
            "texture_size": self.texture_size,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }
        if self.output_path and os.path.exists(self.output_path):
            data["output_size_bytes"] = os.path.getsize(self.output_path)
        return data


jobs: Dict[str, JobRecord] = {}
gpu_lock = asyncio.Lock()
background_tasks: set[asyncio.Task] = set()


# ============================================================================
# Text-to-Image Helper (for prompt-only requests)
# ============================================================================

def _build_studio_prompt(user_prompt: str) -> str:
    clean = user_prompt.strip()
    return (
        f"studio product photography of a single {clean}, centered, full object visible, "
        f"isolated on a pure plain white background, crisp details, even soft studio lighting, "
        f"3d asset reference render, no text, no watermark, no background clutter"
    )


def generate_reference_image_from_prompt(prompt: str, save_path: Path, seed: int = 42) -> Path:
    """
    Generate a clean centered studio reference image from a text prompt.
    Uses an external image API if TEXT2IMG_API_URL is configured; otherwise runs
    stabilityai/sdxl-turbo in fp16 on GPU and IMMEDIATELY unloads it before Pixal3D.
    """
    studio_prompt = _build_studio_prompt(prompt)

    # Optional external API path
    if EXTERNAL_TEXT2IMG_URL:
        logger.info("Generating reference image via external API: %s", EXTERNAL_TEXT2IMG_URL)
        headers = {"Content-Type": "application/json"}
        if EXTERNAL_TEXT2IMG_KEY:
            headers["Authorization"] = f"Bearer {EXTERNAL_TEXT2IMG_KEY}"
        payload = {
            "prompt": studio_prompt,
            "n": 1,
            "size": "512x512",
            "response_format": "b64_json",
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(EXTERNAL_TEXT2IMG_URL, json=payload, headers=headers)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            if ctype.startswith("image/"):
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            else:
                body = resp.json()
                b64_data = (
                    body.get("image_base64")
                    or body.get("image")
                    or (body.get("data", [{}])[0].get("b64_json") if isinstance(body.get("data"), list) else None)
                )
                if not b64_data:
                    raise RuntimeError(f"Unexpected external image API response keys: {list(body.keys())}")
                img = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
        img.save(save_path, format="PNG")
        return save_path

    # Local lightweight fp16 text-to-image model (SDXL-Turbo)
    logger.info("Loading %s (fp16) for text-to-image reference generation...", DEFAULT_SDXL_MODEL)
    from diffusers import AutoPipelineForText2Image

    pipe = None
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(
            DEFAULT_SDXL_MODEL,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        # Let diffusers automatically upcast latents+VAE to fp32 during decode to prevent NaNs on T4
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "config"):
            pipe.vae.config.force_upcast = True
        pipe = pipe.to("cuda")
        generator = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            result = pipe(
                prompt=studio_prompt,
                num_inference_steps=4,
                guidance_scale=0.0,
                width=512,
                height=512,
                generator=generator,
            )
        img = result.images[0].convert("RGB")
        img.save(save_path, format="PNG")
        logger.info("Reference image saved to %s", save_path)
        return save_path
    finally:
        # Immediately release ALL VRAM and RAM before invoking Pixal3D
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        logger.info("Text-to-image pipeline unloaded and CUDA cache cleared.")


# ============================================================================
# Synchronous GPU Execution Helper (runs in worker thread under gpu_lock)
# ============================================================================

def _execute_generation_sync(
    job: JobRecord,
    temp_input_path: Optional[Path],
    prompt: Optional[str],
    resolution: int,
    texture_size: int,
) -> None:
    generated_ref_path: Optional[Path] = None
    try:
        job.status = "processing"
        job.started_at = time.time()

        if temp_input_path is not None:
            input_image_path = temp_input_path
            if prompt:
                logger.info("[Job %s] Using uploaded image with prompt metadata: %r", job.job_id, prompt)
        else:
            assert prompt is not None
            job.stage = "text_to_image"
            generated_ref_path = TMP_INPUTS_DIR / f"{job.job_id}_ref.png"
            input_image_path = generate_reference_image_from_prompt(prompt, generated_ref_path)

        output_path = OUTPUTS_DIR / f"{job.job_id}.glb"

        def _update_stage(stage_name: str) -> None:
            job.stage = stage_name

        run_pixal3d_t4(
            image_path=str(input_image_path),
            output_path=str(output_path),
            resolution=resolution,
            texture_size=texture_size,
            on_stage=_update_stage,
        )

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError("Pixal3D finished without producing a non-empty .glb file.")

        job.output_path = str(output_path)
        job.stage = "completed"
        job.status = "completed"
        job.finished_at = time.time()
        logger.info(
            "[Job %s] Completed in %.1fs (%d bytes)",
            job.job_id,
            job.finished_at - (job.started_at or job.created_at),
            output_path.stat().st_size,
        )
    except Exception as exc:
        job.status = "failed"
        job.stage = "failed"
        job.error = f"{type(exc).__name__}: {exc}"
        job.finished_at = time.time()
        logger.error("[Job %s] Failed: %s\n%s", job.job_id, job.error, traceback.format_exc())
    finally:
        # Clean up temporary input files while keeping ./outputs/{job_id}.glb
        for tmp_p in (temp_input_path, generated_ref_path):
            if tmp_p is not None and tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError as rm_err:
                    logger.warning("Failed to delete temp file %s: %s", tmp_p, rm_err)
        free_memory()


async def _run_job_under_lock(
    job: JobRecord,
    temp_input_path: Optional[Path],
    prompt: Optional[str],
    resolution: int,
    texture_size: int,
) -> None:
    async with gpu_lock:
        await asyncio.to_thread(
            _execute_generation_sync,
            job,
            temp_input_path,
            prompt,
            resolution,
            texture_size,
        )


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Pixal3D Image/Text-to-3D API",
    description="Production FastAPI service for TencentARC/Pixal3D (TRELLIS.2 backbone) on NVIDIA Tesla T4.",
    version="1.0.0",
)

# Enable CORS for Next.js / browser frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    gpu_name = "CPU"
    compute_cap = None
    free_mb = 0.0
    total_mb = 0.0

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        compute_cap = f"sm_{major}{minor}"
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_mb = round(free_bytes / (1024**2), 1)
        total_mb = round(total_bytes / (1024**2), 1)

    return {
        "status": "ok",
        "gpu_name": gpu_name,
        "compute_capability": compute_cap,
        "vram_free_mb": free_mb,
        "vram_total_mb": total_mb,
        "vram_free_gb": round(free_mb / 1024.0, 2),
        "vram_total_gb": round(total_mb / 1024.0, 2),
        "attn_backend": os.environ.get("ATTN_BACKEND", "sdpa"),
        "dtype": "float16" if is_turing_or_older() else "bfloat16",
        "low_vram": True,
        "max_resolution": MAX_RESOLUTION_T4,
        "queued_jobs": sum(1 for j in jobs.values() if j.status == "queued"),
        "processing_jobs": sum(1 for j in jobs.values() if j.status == "processing"),
    }


@app.post("/generate")
async def generate(
    image: Optional[UploadFile] = File(default=None),
    prompt: Optional[str] = Form(default=None),
    resolution: int = Form(default=1024),
    texture_size: int = Form(default=2048),
) -> dict:
    clean_prompt = prompt.strip() if prompt and prompt.strip() else None
    has_image = image is not None and bool(image.filename)

    if not has_image and not clean_prompt:
        raise HTTPException(
            status_code=400,
            detail="At least one of 'image' (PNG/JPG/WEBP) or 'prompt' must be provided.",
        )

    if resolution < 256 or resolution > MAX_RESOLUTION_T4:
        raise HTTPException(
            status_code=400,
            detail=f"'resolution' must be between 256 and {MAX_RESOLUTION_T4} on Tesla T4.",
        )

    if texture_size < 512 or texture_size > 4096:
        raise HTTPException(
            status_code=400,
            detail="'texture_size' must be between 512 and 4096.",
        )

    job_id = uuid.uuid4().hex
    temp_input_path: Optional[Path] = None

    if has_image and image is not None:
        ext = Path(image.filename or "").suffix.lower()
        ctype = (image.content_type or "").lower()
        if ext and ext not in ALLOWED_IMAGE_EXTENSIONS and ctype not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Please upload PNG, JPG, or WEBP.",
            )
        raw_bytes = await image.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        # Validate decodable image via PIL
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img_check:
                img_check.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

        save_ext = ext if ext in ALLOWED_IMAGE_EXTENSIONS else ".png"
        temp_input_path = TMP_INPUTS_DIR / f"{job_id}_input{save_ext}"
        temp_input_path.write_bytes(raw_bytes)

    job = JobRecord(
        job_id=job_id,
        status="queued",
        stage="queued",
        prompt=clean_prompt,
        resolution=resolution,
        texture_size=texture_size,
    )
    jobs[job_id] = job

    task = asyncio.create_task(
        _run_job_under_lock(job, temp_input_path, clean_prompt, resolution, texture_size)
    )
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)

    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job.to_status_dict()


@app.get("/jobs/{job_id}/download")
async def download_job_glb(job_id: str) -> FileResponse:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if job.status != "completed" or not job.output_path:
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' is not completed (current status: {job.status}).",
        )
    out_file = Path(job.output_path)
    if not out_file.exists():
        raise HTTPException(status_code=404, detail="Output GLB file not found on disk.")

    return FileResponse(
        path=str(out_file),
        media_type="model/gltf-binary",
        filename=f"{job_id}.glb",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, log_level="info")
