# Pixal3D (TRELLIS.2) on NVIDIA Tesla T4 GPU — FastAPI Service & One-Click Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/msaadakram/Pixal3d-model-on-T4-GPU/blob/main/Pixal3D_T4_FastAPI_Colab.ipynb)
[![GitHub Release](https://img.shields.io/github/v/release/msaadakram/Pixal3d-model-on-T4-GPU?label=Prebuilt%20sm_75%20Extensions)](https://github.com/msaadakram/Pixal3d-model-on-T4-GPU/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Production-ready **Image-to-3D** and **Text-to-3D** FastAPI inference service for **[TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D)** (built on **[Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2)**), specifically engineered to run reliably within the tight hardware constraints of an **NVIDIA Tesla T4 (15–16 GB VRAM, Turing `sm_75`)** and **12 GB Host RAM (0 GB Swap)** — including free-tier Google Colab runtimes.

---

## Key Features

- **~2–3 Minute Cold Start on Fresh Google Colab T4:** Automatically downloads precompiled `sm_75` CUDA 13.0 binaries (`nvdiffrast`, `nvdiffrec_render`, `flex_gemm`, `cumesh`, `o_voxel`) from [GitHub Releases (`v1.0.0`)](https://github.com/msaadakram/Pixal3d-model-on-T4-GPU/releases/tag/v1.0.0) plus the official prebuilt `natten==0.21.5+torch290cu130` wheel — eliminating the ~45-minute C++/CUDA source build.
- **Automatic `TencentARC/Pixal3D` Setup:** Clones `TencentARC/Pixal3D` automatically if not already present, overlays our T4 streaming engine and FastAPI server, and patches upstream incompatibilities cleanly.
- **T4 (`sm_75`) + 12 GB RAM Safe Engine (`pixal3d_t4_engine.py`):**
  - Strictly uses **`ATTN_BACKEND=sdpa`** (no `flash-attn`, which Turing `sm_75` does not support).
  - Runs all four 1.3B DiT flow models in **native Turing `float16` Tensor Cores with a `float32` residual stream** (**6.4× faster** than emulated `bfloat16`, `0.99958` cosine similarity, zero overflow).
  - Disk-backed stage-by-stage `safetensors` streaming (`~12.2 GB` peak VRAM, `~4.6 GB` host RAM — never OOM-kills a 12 GB RAM container).
  - Turing-tuned `64×64×32` FlexGEMM kernel tile (`masked_implicit_gemm`, `allow_tf32=False`) eliminating Triton shared-memory autotune hangs on T4's 64 KB shared memory.
- **Image-to-3D & Text-to-3D Production API (`server.py`):**
  - Async background job queue guarded by an `asyncio.Lock` (strictly 1 concurrent GPU job to prevent OOM).
  - Text-only prompts automatically generate a clean, centered white-background studio reference image via **`stabilityai/sdxl-turbo` (`fp16` + `force_upcast=True`)** (or an optional external API via `TEXT2IMG_API_URL`) and immediately free all VRAM (`~9 MB` residual) before running Pixal3D.
  - Streams PBR-textured `.glb` meshes with `Content-Type: model/gltf-binary`, CORS enabled for Next.js/web frontends, and automatic cleanup of temporary input files.
- **Instant Public HTTPS Endpoint:** Built-in **ngrok** integration (`pyngrok`) in the Colab notebook with live `/health` verification and ready-to-use `curl` / JavaScript `fetch` snippets.

---

## Verified T4 Benchmarks (`1024` Cascade, `2048` PBR Texture)

Tested end-to-end on Google Colab **Tesla T4 (`15,360 MiB` VRAM, `sm_75`, CUDA 13.0, 2 vCPU, 12 GiB RAM, 0 Swap)** with `assets/images/0_img.png`:

| Metric | Measured Result |
| :--- | :--- |
| **Output `.glb` Size** | `18.5 MB` (`19,396,516` bytes) |
| **Mesh Complexity** | `372,774` vertices, `497,567` faces (clean PBR baseColor + metallicRoughness) |
| **Peak GPU VRAM** | `12.18 GB / 15.0 GB` (Stage 4 `tex_1024`) |
| **Post-Job Free VRAM** | `14.37 GB / 14.56 GB` (zero VRAM leaks) |
| **Host System RAM** | `~4.6 GB / 12.0 GB` (0 swap) |
| **DiT Forward Speed (`shape_512`)** | `0.41s` (`fp16` + `fp32` residual) vs `2.62s` (emulated `bf16`) — **6.4× speedup** |
| **FlexGEMM Sparse Conv (`N=3207, C=1024`)** | `2.33s` JIT / `0.049s` cached (vs >8 min stall with default Ampere/Hopper tiles) |
| **SDXL-Turbo Reference Image (`512×512`, 4 steps)** | `~1.0s` generation, `9.1 MB` allocated after unload |
| **Total End-to-End 3D Generation Time** | `~11–12 minutes` on T4 (`resolution=1024`, `texture_size=2048`) |

---

## Quickstart 1: One-Click Google Colab (Fastest — ~2–3 min startup)

1. Click the badge at the top of this README (**Open in Colab**) or open [`Pixal3D_T4_FastAPI_Colab.ipynb`](Pixal3D_T4_FastAPI_Colab.ipynb) in Google Colab and select a **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`).
2. Add your ngrok auth token in Colab **Secrets** (key icon in the left sidebar -> add `NGROK_AUTHTOKEN`) or paste it into Cell 1's `NGROK_AUTHTOKEN` form input. *(Get a free token at [dashboard.ngrok.com](https://dashboard.ngrok.com/get-started/your-authtoken).)*
3. Click **`Runtime -> Run all`**.
4. In **~2–3 minutes**, Cell 5 prints your live public HTTPS URL (e.g., `https://xxxx.ngrok-free.dev`) along with ready-to-paste `curl` commands!

### How Fast-Start Resolution Works in Colab
Cell 2 resolves the 5 CUDA extensions in priority order so you never wait 45 minutes unless you want to compile from scratch:
1. **Already installed in `/content/venvs/trellis2`:** skips in **~2 seconds**.
2. **Google Drive cache** (`MyDrive/pixal3d_t4_cache/pixal3d_sm75_extensions.tar.gz`, optional): extracts in **~3 seconds**.
3. **GitHub Release CDN (`v1.0.0`)**: automatically downloads `pixal3d_sm75_extensions.tar.gz` (`52 MB`) from this repository's Release in **~3 seconds** (no Google Drive required).
4. **Source build fallback:** compiles `nvdiffrast`, `nvdiffrec`, `FlexGEMM`, `CuMesh`, and `o-voxel` for `TORCH_CUDA_ARCH_LIST="7.5"` (`MAX_JOBS=2`) if no compatible binary archive exists.

---

## Quickstart 2: Linux Machine / Cloud VM with Tesla T4

Requires Linux x86_64, NVIDIA Tesla T4 (`sm_75`), CUDA Toolkit 13.0 (`nvcc 13.0`), Python 3.12 (`python3.12-dev`), and `uv` (or `pip`).

```bash
# 1. Clone this repository
git clone https://github.com/msaadakram/Pixal3d-model-on-T4-GPU.git
cd Pixal3d-model-on-T4-GPU

# 2. Run automated T4 setup (clones TencentARC/Pixal3D, installs venv + prebuilt sm_75 extensions)
bash scripts/install_t4.sh

# 3. Verify bundled sample CLI inference
cd /content/Pixal3D   # or $PIXAL3D_DIR if customized
source /content/venvs/trellis2/bin/activate
ATTN_BACKEND=sdpa python inference.py \
  --image assets/images/0_img.png \
  --output ./test_output.glb \
  --low_vram \
  --resolution 1024

# 4. Start the FastAPI server on 0.0.0.0:8000
ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa PYTORCH_ALLOC_CONF=expandable_segments:True \
  uvicorn server:app --host 0.0.0.0 --port 8000
```

To expose port `8000` publicly with ngrok:
```bash
export NGROK_AUTHTOKEN="your_ngrok_token"
python -c "from pyngrok import ngrok; import os, time; ngrok.set_auth_token(os.environ['NGROK_AUTHTOKEN']); print(ngrok.connect(8000, 'http').public_url); time.sleep(86400)"
```

---

## Engineering Deep-Dive: Why Vanilla Pixal3D Fails on T4 / 12 GB RAM & How This Repo Fixes It

| # | Upstream Bottleneck / Failure on T4 | Solution Implemented Here |
| :-: | :--- | :--- |
| 1 | **`setup.sh` assumes Conda + CUDA 12.4 (`torch==2.6.0+cu124`)** while modern Colab/Linux T4 runtimes ship CUDA 13.0 (`nvcc 13.0`) without Conda. | Clean `uv` Python 3.12 venv + `torch==2.9.0+cu130` + prebuilt official `natten==0.21.5+torch290cu130` wheel + `sm_75` compiled extensions. |
| 2 | **12 GB Host RAM OOM (`SIGKILL`)**: `inference.py --low_vram` holds all 7 checkpoints (~12.1 GB) + 4× DINOv3-ViT-L (4.8 GB) + NAF + BiRefNet (~19+ GB) in CPU RAM simultaneously. | Disk-backed stage-by-stage execution in `pixal3d_t4_engine.py`: streams each checkpoint key-by-key via `safetensors.safe_open`, shares a single DINOv3+NAF instance per stage, projects only active sparse coordinates (6–10× less memory), and frees RAM + VRAM after every stage. |
| 3 | **Hardcoded `bfloat16` & `float16` Overflow**: All four 1.3B DiT `.json` configs specify `"dtype": "bfloat16"` (slow software emulation on Turing `sm_75`), while direct `float16` overflows `65504` in the 30-block residual stream at block 29 (`inf`/`NaN`). | Overrides flow models to native Turing `float16` Tensor Cores for all linear layers & SDPA attention while accumulating only the residual stream (`x = x + h.float()`) in `float32` — **6.4× faster** than `bf16` with `0.99958` cosine similarity and zero overflow. |
| 4 | **FlexGEMM Triton Autotune Hang on T4**: Default `masked_implicit_gemm_splitk` benchmarks Ampere/Hopper tiles (`128×256×64`, `num_stages=3–5`) across nested `SPLITK` loops, exceeding T4's 64 KB shared memory limit. | Configures `masked_implicit_gemm` with `allow_tf32=False` and a single Turing-optimal tile (`B1=64, B2=64, BK=32, num_stages=2, num_warps=4`) fitting in 16 KB shared memory. |
| 5 | **Migrated `MoGe-2` & Gated `RMBG-2.0`**: `Ruicheng/moge-2-vitl` weights were removed (moved to `microsoft/moge-2-vitl`), and `briaai/RMBG-2.0` returns `401 GatedRepoError` without an authenticated `HF_TOKEN`. | Updated camera estimation to `microsoft/moge-2-vitl` and added automatic fallback to public `ZhengPeng7/BiRefNet` when `HF_TOKEN` is unset or unauthorized. |
| 6 | **SDXL-Turbo VAE `fp16` NaN / Half-Float Mismatch**: Calling `pipe.upcast_vae()` in `diffusers==0.37.1` causes conv half/float mismatch on T4. | Sets `pipe.vae.config.force_upcast = True` so Diffusers cleanly upcasts latents + VAE during decode, then immediately deletes the pipeline and clears CUDA cache before Pixal3D runs. |

---

## REST API Reference (`server.py`)

> **Full Client & Integration Guide:** See **[API_GUIDE.md](API_GUIDE.md)** for complete request/response schemas, all 10 job stages, error codes, and copy-pasteable clients in **cURL**, **Bash**, **Python (`requests` & async `httpx`)**, **TypeScript / Next.js (`fetch`)**, **Axios**, **Three.js / `<model-viewer>`**, **Flutter / Dart**, **Postman**, **External Text-to-Image API**, and **Direct CLI / Python Engine**.

CORS is enabled (`allow_origins=["*"]`) so Next.js / React / browser clients can call all endpoints directly. When calling through ngrok's free tier, include the header `ngrok-skip-browser-warning: true`.

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Returns service status, GPU name, compute capability (`sm_75`), free/total VRAM (MB & GB), attention backend (`sdpa`), dtype (`float16`), and queue counts. |
| `POST /generate` | Accepts `multipart/form-data`: `image` (optional PNG/JPG/WEBP), `prompt` (optional string), `resolution` (int, default `1024`, max `1024`), `texture_size` (int, default `2048`, range `512–4096`). Requires at least one of `image` or `prompt`. Immediately returns `{"job_id": "...", "status": "queued"}`. |
| `GET /jobs/{job_id}` | Returns `{"job_id": "...", "status": "queued\|processing\|completed\|failed", "error": null, "stage": "...", ...}`. |
| `GET /jobs/{job_id}/download` | Streams `./outputs/{job_id}.glb` with `Content-Type: model/gltf-binary`. Returns `409` if job is not yet completed, `404` if unknown. |

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ATTN_BACKEND` | `sdpa` | Forced to `sdpa` for Turing `sm_75`. |
| `HF_TOKEN` | *(unset)* | Optional Hugging Face token (enables `briaai/RMBG-2.0`; otherwise automatically uses public `ZhengPeng7/BiRefNet`). |
| `TEXT2IMG_MODEL` | `stabilityai/sdxl-turbo` | Local `fp16` text-to-image model used when `prompt` is sent without `image`. |
| `TEXT2IMG_API_URL` | *(unset)* | Optional external text-to-image HTTP endpoint (OpenAI `/v1/images/generations` or JSON `image_base64` / raw image response). |
| `TEXT2IMG_API_KEY` | *(unset)* | Optional Bearer token for `TEXT2IMG_API_URL`. |

---

### `curl` Examples

```bash
export API_URL="https://YOUR-SUBDOMAIN.ngrok-free.dev"

# 1. Health check
curl -s -H "ngrok-skip-browser-warning: true" "$API_URL/health"

# 2. Image-to-3D
curl -s -X POST \
  -H "ngrok-skip-browser-warning: true" \
  -F "image=@sample.png" \
  -F "resolution=1024" \
  -F "texture_size=2048" \
  "$API_URL/generate"

# 3. Text-to-3D
curl -s -X POST \
  -H "ngrok-skip-browser-warning: true" \
  -F "prompt=a stylized medieval wooden treasure chest with gold trim" \
  -F "resolution=1024" \
  -F "texture_size=2048" \
  "$API_URL/generate"

# 4. Poll status
curl -s -H "ngrok-skip-browser-warning: true" "$API_URL/jobs/<JOB_ID>"

# 5. Download GLB
curl -L -H "ngrok-skip-browser-warning: true" \
  -o output.glb \
  "$API_URL/jobs/<JOB_ID>/download"
```

### JavaScript / Next.js `fetch` Example

```javascript
const API_URL = "https://YOUR-SUBDOMAIN.ngrok-free.dev";
const HEADERS = { "ngrok-skip-browser-warning": "true" };

export async function generate3DModel({ file = null, prompt = "", resolution = 1024, textureSize = 2048 }) {
  const formData = new FormData();
  if (file) formData.append("image", file);
  if (prompt) formData.append("prompt", prompt);
  formData.append("resolution", String(resolution));
  formData.append("texture_size", String(textureSize));

  // 1. Enqueue generation job
  const submitRes = await fetch(`${API_URL}/generate`, {
    method: "POST",
    headers: HEADERS,
    body: formData,
  });
  if (!submitRes.ok) throw new Error(await submitRes.text());
  const { job_id } = await submitRes.json();

  // 2. Poll until completed
  while (true) {
    const statusRes = await fetch(`${API_URL}/jobs/${job_id}`, { headers: HEADERS });
    const job = await statusRes.json();
    console.log("Job:", job.status, "Stage:", job.stage);

    if (job.status === "completed") break;
    if (job.status === "failed") throw new Error(job.error || "3D generation failed");
    await new Promise((r) => setTimeout(r, 10000));
  }

  // 3. Download .glb binary Blob (ready for Three.js / <model-viewer>)
  const dlRes = await fetch(`${API_URL}/jobs/${job_id}/download`, { headers: HEADERS });
  if (!dlRes.ok) throw new Error(`Download failed: ${dlRes.status}`);
  const blob = await dlRes.blob();
  return { jobId: job_id, blob, objectUrl: URL.createObjectURL(blob) };
}
```

---

## Repository Layout

```text
.
├── API_GUIDE.md                     # Complete API reference & client examples (cURL, Python, JS/Next.js, Axios, Flutter, Postman, CLI)
├── Pixal3D_T4_FastAPI_Colab.ipynb   # One-click fast-start Google Colab notebook (GitHub Release + Drive cache + ngrok)
├── pixal3d_t4_engine.py             # T4 sm_75 & 12 GB RAM disk-backed stage-by-stage Pixal3D engine
├── server.py                        # Production FastAPI service (/health, /generate, /jobs/{id}, /download)
├── scripts/
│   └── install_t4.sh                # Standalone Linux T4 installer (downloads prebuilt sm_75 archive or builds from source)
├── .gitignore
└── README.md
```

---

## Acknowledgements & Licenses

- **[TencentARC/Pixal3D](https://github.com/TencentARC/Pixal3D)** — Pixel-Aligned 3D Generation from Images (SIGGRAPH 2026)
- **[Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2)** — Structured 3D Latents, O-Voxel, CuMesh, FlexGEMM
- **[Microsoft MoGe-2](https://huggingface.co/microsoft/moge-2-vitl)** — Camera FOV estimation (pretrained weights under CC BY-NC-SA 4.0)
- **[ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet)** & **[valeoai/NAF](https://github.com/valeoai/NAF)** & **[SHI-Labs/NATTEN](https://github.com/SHI-Labs/NATTEN)**
- **[Stability AI SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo)** — Fast single-object reference image synthesis for text-to-3D
