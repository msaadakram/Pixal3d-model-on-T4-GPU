# Pixal3D T4 FastAPI — Complete API & Client Integration Guide

This guide documents every endpoint, parameter, job lifecycle stage, error response, and ready-to-use client implementation (**cURL**, **Python**, **JavaScript / TypeScript / Next.js**, **Axios**, **Three.js / `<model-viewer>`**, **Flutter / Dart**, **Postman**, **External Text-to-Image API**, and **Direct CLI**).

---

## Base URL & Required Headers

- **Public URL (Colab + ngrok):** `https://<your-subdomain>.ngrok-free.dev` (printed by Cell 5)
- **Local URL (same machine):** `http://localhost:8000`
- **CORS:** Enabled (`Access-Control-Allow-Origin: *`) for browser/Next.js apps.
- **ngrok Free-Tier Header:** Include this header on **all** HTTP requests to bypass ngrok's browser interstitial warning page:
  ```text
  ngrok-skip-browser-warning: true
  ```

---

## Endpoint Summary

| Method | Path | Content-Type (Request) | Content-Type (Response) | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | `application/json` | Service health, v2.0 engine stats, live GPU util/VRAM/temp/power, FP16 cache status, queue counters |
| `POST` | `/warmup` | — | `application/json` | Trigger background FP32 -> exact target-dtype FP16 local safetensors cache build |
| `POST` | `/generate` | `multipart/form-data` | `application/json` | Enqueue an Image-to-3D or Text-to-3D job |
| `GET` | `/jobs` | — | `application/json` | List recent jobs and statuses |
| `GET` | `/jobs/{job_id}` | — | `application/json` | Poll job status, current stage, elapsed time, per-stage timings, error, file size |
| `GET` | `/jobs/{job_id}/download` | — | `model/gltf-binary` | Download the generated PBR-textured `.glb` |

---

## 1. `GET /health`

Check whether the API is online, verify GPU availability, inspect free/total VRAM, and check how many jobs are currently queued or processing.

### Response (`200 OK`)

```json
{
  "status": "ok",
  "engine_version": "2.0.0",
  "gpu_name": "Tesla T4",
  "compute_capability": "sm_75",
  "vram_free_mb": 14709.8,
  "vram_total_mb": 14912.7,
  "vram_free_gb": 14.37,
  "vram_total_gb": 14.56,
  "ram_available_gb": 48.5,
  "attn_backend": "sdpa",
  "dtype": "float16",
  "turbo_kernels": true,
  "fp16_cache_files": 7,
  "fp16_cache_ready": true,
  "warmup_status": "idle",
  "low_vram": true,
  "max_resolution": 1024,
  "queued_jobs": 0,
  "processing_jobs": 0,
  "gpu_util_pct": 0.0,
  "gpu_temp_c": 42.0,
  "gpu_power_w": 12.5,
  "gpu_sm_clock_mhz": 300.0
}
```

---

## 2. `POST /generate`

Submits a 3D generation job to the async background queue. Strictly **1 GPU job executes at a time** (enforced via `asyncio.Lock`), while additional requests wait safely in the queue without causing VRAM OOM.

### Request (`multipart/form-data`)

| Field | Type | Required | Default | Constraints / Notes |
| :--- | :--- | :---: | :--- | :--- |
| `image` | File (`PNG`, `JPG`, `JPEG`, `WEBP`) | Optional* | `null` | Validated via PIL. Transparent RGBA images skip background removal; opaque images are segmented automatically via BiRefNet. |
| `prompt` | String | Optional* | `null` | Text description. If sent **without** `image`, generates a centered white-background studio reference image via `sdxl-turbo` (`fp16`) (or `TEXT2IMG_API_URL`), unloads VRAM completely, then runs Pixal3D. If sent **with** `image`, the image is passed directly to Pixal3D and `prompt` is logged as metadata. |
| `resolution` | Integer | Optional | `1024` | Range `256–1024` (hard-capped at `1024` on Tesla T4). |
| `texture_size` | Integer | Optional | `2048` | Range `512–4096`. Recommended `2048` on T4 for crisp PBR textures and fast baking. |
| `seed` | Integer | Optional | `42` | Random seed for reproducible 3D generation. |
| `decimation_target` | Integer | Optional | `500000` | Target triangle budget (`10000–2000000`) during CuMesh simplification. |

*\*Validation rule: At least one of `image` or `prompt` must be provided.*

### Success Response (`200 OK`)

Returns immediately without blocking:

```json
{
  "job_id": "c2bb4bf7b7904873941cb1a828bce964",
  "status": "queued"
}
```

### Error Responses (`400 Bad Request`)

- Neither `image` nor `prompt` provided:
  ```json
  {"detail": "At least one of 'image' (PNG/JPG/WEBP) or 'prompt' must be provided."}
  ```
- Resolution above T4 limit:
  ```json
  {"detail": "'resolution' must be between 256 and 1024 on Tesla T4."}
  ```
- Invalid or unsupported image file:
  ```json
  {"detail": "Unsupported image format. Please upload PNG, JPG, or WEBP."}
  ```

---

## 3. `GET /jobs/{job_id}`

Poll this endpoint every **10–15 seconds** until `status` becomes `"completed"` or `"failed"`.

### Status & Stage Progression

| `status` | Possible `stage` Values | Meaning |
| :--- | :--- | :--- |
| `"queued"` | `"queued"` | Waiting for the single-GPU lock |
| `"processing"` | `"text_to_image"` | *(Prompt-only)* Generating studio reference image with `sdxl-turbo` |
| `"processing"` | `"preprocessing_image"` | Background removal & foreground square crop (BiRefNet) |
| `"processing"` | `"camera_estimation"` | Camera FOV & distance estimation (`microsoft/moge-2-vitl`) |
| `"processing"` | `"stage1_sparse_structure"` | Stage 1 Sparse Structure 1.3B DiT + decoder (~20s) |
| `"processing"` | `"stage2_shape_512"` | Stage 2 LR Shape 512 1.3B DiT (~17s) |
| `"processing"` | `"stage3a_upsample_coords"` | Sparse coordinate upsampling to 1024 grid |
| `"processing"` | `"stage3b_shape_1024"` | Stage 3 HR Shape 1024 1.3B DiT (~2 min) |
| `"processing"` | `"stage4_texture_1024"` | Stage 4 PBR Texture 1024 1.3B DiT (~1.2 min) |
| `"processing"` | `"stage5_decoding_and_glb_export"` | Shape/texture decoding, CuMesh remesh, UV unwrap, `.glb` bake (~1.5–3 min) |
| `"completed"` | `"completed"` | `.glb` saved to `./outputs/{job_id}.glb` and ready for download |
| `"failed"` | `"failed"` | Generation failed; see `error` string for exact exception |

### Example Response (`200 OK`)

```json
{
  "job_id": "c2bb4bf7b7904873941cb1a828bce964",
  "status": "completed",
  "error": null,
  "stage": "completed",
  "resolution": 1024,
  "texture_size": 2048,
  "created_at": 1797347858.84,
  "started_at": 1797347858.85,
  "finished_at": 1797348610.03,
  "output_size_bytes": 19396516
}
```

### Error Response (`404 Not Found`)

```json
{"detail": "Job '<job_id>' not found."}
```

---

## 4. `GET /jobs/{job_id}/download`

Streams the generated binary `.glb` asset once `status == "completed"`.

- **Success (`200 OK`):**
  - `Content-Type: model/gltf-binary`
  - `Content-Disposition: attachment; filename="<job_id>.glb"`
  - Supports HTTP `Range` requests (`Accept-Ranges: bytes`).
- **Not Ready (`409 Conflict`):** Job is still `queued`, `processing`, or `failed`.
- **Unknown Job (`404 Not Found`):** Invalid `job_id` or file removed from disk.

---

## Client Code Examples (All Methods)

### A. cURL (Individual Commands)

```bash
export API_URL="https://YOUR-SUBDOMAIN.ngrok-free.dev"

# 1) Health check
curl -s -H "ngrok-skip-browser-warning: true" "$API_URL/health"

# 2) Image-to-3D
curl -s -X POST \
  -H "ngrok-skip-browser-warning: true" \
  -F "image=@/path/to/object.png" \
  -F "resolution=1024" \
  -F "texture_size=2048" \
  "$API_URL/generate"

# 3) Text-to-3D (prompt only)
curl -s -X POST \
  -H "ngrok-skip-browser-warning: true" \
  -F "prompt=a stylized medieval wooden treasure chest with gold trim" \
  -F "resolution=1024" \
  -F "texture_size=2048" \
  "$API_URL/generate"

# 4) Image + Prompt (uses image directly; logs prompt metadata)
curl -s -X POST \
  -H "ngrok-skip-browser-warning: true" \
  -F "image=@/path/to/object.png" \
  -F "prompt=red ceramic teapot" \
  -F "resolution=1024" \
  -F "texture_size=2048" \
  "$API_URL/generate"

# 5) Poll job status
curl -s -H "ngrok-skip-browser-warning: true" "$API_URL/jobs/<JOB_ID>"

# 6) Download .glb
curl -L -H "ngrok-skip-browser-warning: true" \
  -o output.glb \
  "$API_URL/jobs/<JOB_ID>/download"
```

### B. Bash Automated Submit -> Poll -> Download Script

```bash
#!/usr/bin/env bash
set -euo pipefail

API_URL="${1:?Usage: $0 <API_URL> <IMAGE_PATH> <OUTPUT_GLB>}"
IMAGE_PATH="${2:?Missing IMAGE_PATH}"
OUTPUT_GLB="${3:-output.glb}"

RESP=$(curl -fsS -X POST \
  -H "ngrok-skip-browser-warning: true" \
  -F "image=@${IMAGE_PATH}" \
  -F "resolution=1024" \
  -F "texture_size=2048" \
  "${API_URL}/generate")

JOB_ID=$(python3 -c "import sys,json; print(json.loads(sys.argv[1])['job_id'])" "$RESP")
echo "Queued job: $JOB_ID"

while true; do
  JSON=$(curl -fsS -H "ngrok-skip-browser-warning: true" "${API_URL}/jobs/${JOB_ID}")
  STATUS=$(python3 -c "import sys,json; print(json.loads(sys.argv[1])['status'])" "$JSON")
  STAGE=$(python3 -c "import sys,json; print(json.loads(sys.argv[1]).get('stage',''))" "$JSON")
  echo "[$(date +%H:%M:%S)] status=${STATUS} stage=${STAGE}"
  [ "$STATUS" = "completed" ] && break
  [ "$STATUS" = "failed" ] && { echo "Failed: $JSON"; exit 1; }
  sleep 15
done

curl -fsSL -H "ngrok-skip-browser-warning: true" -o "$OUTPUT_GLB" "${API_URL}/jobs/${JOB_ID}/download"
ls -lh "$OUTPUT_GLB"
```

---

### C. Python (`requests` — Synchronous)

```python
import time
from pathlib import Path
import requests

API_URL = "https://YOUR-SUBDOMAIN.ngrok-free.dev"
HEADERS = {"ngrok-skip-browser-warning": "true"}


def generate_glb(
    image_path: str | None = None,
    prompt: str | None = None,
    output_path: str = "model.glb",
    resolution: int = 1024,
    texture_size: int = 2048,
    poll_interval: int = 15,
) -> Path:
    data = {"resolution": str(resolution), "texture_size": str(texture_size)}
    if prompt:
        data["prompt"] = prompt

    files = None
    fh = None
    try:
        if image_path:
            p = Path(image_path)
            fh = p.open("rb")
            files = {"image": (p.name, fh, "image/png")}

        resp = requests.post(
            f"{API_URL}/generate",
            headers=HEADERS,
            data=data,
            files=files,
            timeout=60,
        )
        resp.raise_for_status()
        job_id = resp.json()["job_id"]
        print(f"Queued job_id={job_id}")
    finally:
        if fh:
            fh.close()

    while True:
        st = requests.get(f"{API_URL}/jobs/{job_id}", headers=HEADERS, timeout=30).json()
        print(f"status={st['status']} stage={st.get('stage')}")
        if st["status"] == "completed":
            break
        if st["status"] == "failed":
            raise RuntimeError(f"Job failed: {st.get('error')}")
        time.sleep(poll_interval)

    out = Path(output_path)
    with requests.get(f"{API_URL}/jobs/{job_id}/download", headers=HEADERS, stream=True, timeout=300) as r:
        r.raise_for_status()
        with out.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                f.write(chunk)

    print(f"Saved {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")
    return out


if __name__ == "__main__":
    # Image-to-3D example:
    generate_glb(image_path="sample.png", output_path="from_image.glb")

    # Text-to-3D example:
    # generate_glb(prompt="a vintage brass telescope", output_path="from_text.glb")
```

### D. Python (`httpx` — Async)

```python
import asyncio
from pathlib import Path
import httpx

API_URL = "https://YOUR-SUBDOMAIN.ngrok-free.dev"
HEADERS = {"ngrok-skip-browser-warning": "true"}


async def generate_glb_async(prompt: str, output_path: str = "model.glb") -> Path:
    async with httpx.AsyncClient(headers=HEADERS, timeout=120.0) as client:
        r = await client.post(
            f"{API_URL}/generate",
            data={"prompt": prompt, "resolution": "1024", "texture_size": "2048"},
        )
        r.raise_for_status()
        job_id = r.json()["job_id"]

        while True:
            st = (await client.get(f"{API_URL}/jobs/{job_id}")).json()
            print(st["status"], st.get("stage"))
            if st["status"] == "completed":
                break
            if st["status"] == "failed":
                raise RuntimeError(st.get("error"))
            await asyncio.sleep(15)

        out = Path(output_path)
        async with client.stream("GET", f"{API_URL}/jobs/{job_id}/download", timeout=300.0) as dl:
            dl.raise_for_status()
            with out.open("wb") as f:
                async for chunk in dl.aiter_bytes():
                    f.write(chunk)
        return out


# asyncio.run(generate_glb_async("a cute ceramic coffee mug"))
```

---

### E. JavaScript / TypeScript (`fetch` + React / Next.js)

```typescript
const API_URL = process.env.NEXT_PUBLIC_PIXAL3D_API_URL || "https://YOUR-SUBDOMAIN.ngrok-free.dev";
const NGROK_HEADERS: Record<string, string> = {
  "ngrok-skip-browser-warning": "true",
};

export interface JobStatus {
  job_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  stage?: string;
  error: string | null;
  output_size_bytes?: number;
}

export async function generate3DModel(params: {
  file?: File | null;
  prompt?: string;
  resolution?: number;
  textureSize?: number;
  onProgress?: (job: JobStatus) => void;
}): Promise<{ jobId: string; blob: Blob; objectUrl: string }> {
  const form = new FormData();
  if (params.file) form.append("image", params.file);
  if (params.prompt?.trim()) form.append("prompt", params.prompt.trim());
  form.append("resolution", String(params.resolution ?? 1024));
  form.append("texture_size", String(params.textureSize ?? 2048));

  const res = await fetch(`${API_URL}/generate`, {
    method: "POST",
    headers: NGROK_HEADERS,
    body: form,
  });
  if (!res.ok) {
    throw new Error(`POST /generate failed (${res.status}): ${await res.text()}`);
  }
  const { job_id } = (await res.json()) as { job_id: string; status: string };

  while (true) {
    const pollRes = await fetch(`${API_URL}/jobs/${job_id}`, { headers: NGROK_HEADERS });
    if (!pollRes.ok) throw new Error(`Poll failed (${pollRes.status})`);
    const job = (await pollRes.json()) as JobStatus;
    params.onProgress?.(job);

    if (job.status === "completed") break;
    if (job.status === "failed") throw new Error(job.error || "3D generation failed");
    await new Promise((r) => setTimeout(r, 10_000));
  }

  const dlRes = await fetch(`${API_URL}/jobs/${job_id}/download`, { headers: NGROK_HEADERS });
  if (!dlRes.ok) throw new Error(`Download failed (${dlRes.status})`);
  const blob = await dlRes.blob();
  return { jobId: job_id, blob, objectUrl: URL.createObjectURL(blob) };
}
```

#### Rendering the Returned `.glb` in HTML / Next.js (`<model-viewer>`)

```html
<script type="module" src="https://unpkg.com/@google/model-viewer/dist/model-viewer.min.js"></script>
<model-viewer
  id="viewer"
  src=""
  alt="Generated 3D Asset"
  auto-rotate
  camera-controls
  shadow-intensity="1"
  style="width: 100%; height: 500px; background: #111;"
></model-viewer>

<script type="module">
  // After calling generate3DModel(...)
  // document.getElementById("viewer").src = objectUrl;
</script>
```

#### Rendering with Three.js (`GLTFLoader`)

```javascript
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

const loader = new GLTFLoader();
loader.load(objectUrl, (gltf) => {
  scene.add(gltf.scene);
});
```

---

### F. Axios (Node.js & Browser)

```javascript
import axios from "axios";

const api = axios.create({
  baseURL: "https://YOUR-SUBDOMAIN.ngrok-free.dev",
  headers: { "ngrok-skip-browser-warning": "true" },
});

export async function runPixal3DWithAxios(file, prompt) {
  const form = new FormData();
  if (file) form.append("image", file);
  if (prompt) form.append("prompt", prompt);
  form.append("resolution", "1024");
  form.append("texture_size", "2048");

  const { data: queued } = await api.post("/generate", form);

  let status;
  do {
    await new Promise((r) => setTimeout(r, 10000));
    ({ data: status } = await api.get(`/jobs/${queued.job_id}`));
    console.log(status.status, status.stage);
    if (status.status === "failed") throw new Error(status.error);
  } while (status.status !== "completed");

  const { data: blob } = await api.get(`/jobs/${queued.job_id}/download`, {
    responseType: "blob",
  });
  return blob;
}
```

---

### G. Flutter / Dart (`http`)

```dart
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

const String apiUrl = 'https://YOUR-SUBDOMAIN.ngrok-free.dev';
const Map<String, String> ngrokHeaders = {'ngrok-skip-browser-warning': 'true'};

Future<File> generate3DModel({
  File? imageFile,
  String? prompt,
  required String saveToPath,
}) async {
  final req = http.MultipartRequest('POST', Uri.parse('$apiUrl/generate'));
  req.headers.addAll(ngrokHeaders);
  req.fields['resolution'] = '1024';
  req.fields['texture_size'] = '2048';
  if (prompt != null && prompt.trim().isNotEmpty) {
    req.fields['prompt'] = prompt.trim();
  }
  if (imageFile != null) {
    req.files.add(await http.MultipartFile.fromPath('image', imageFile.path));
  }

  final streamed = await req.send();
  final body = await streamed.stream.bytesToString();
  if (streamed.statusCode != 200) {
    throw Exception('POST /generate failed (${streamed.statusCode}): $body');
  }
  final jobId = jsonDecode(body)['job_id'] as String;

  while (true) {
    final poll = await http.get(Uri.parse('$apiUrl/jobs/$jobId'), headers: ngrokHeaders);
    final data = jsonDecode(poll.body) as Map<String, dynamic>;
    if (data['status'] == 'completed') break;
    if (data['status'] == 'failed') throw Exception(data['error']);
    await Future.delayed(const Duration(seconds: 15));
  }

  final dl = await http.get(Uri.parse('$apiUrl/jobs/$jobId/download'), headers: ngrokHeaders);
  if (dl.statusCode != 200) throw Exception('Download failed: ${dl.statusCode}');
  final outFile = File(saveToPath);
  await outFile.writeAsBytes(dl.bodyBytes);
  return outFile;
}
```

---

### H. Postman / Insomnia Setup

1. **Health Check:** `GET {{API_URL}}/health`
   - Header: `ngrok-skip-browser-warning: true`
2. **Generate 3D:** `POST {{API_URL}}/generate`
   - Header: `ngrok-skip-browser-warning: true`
   - Body -> `form-data`:
     - `image` *(Type: File)* -> choose PNG/JPG/WEBP *(optional if `prompt` set)*
     - `prompt` *(Type: Text)* -> e.g. `a futuristic gaming helmet` *(optional if `image` set)*
     - `resolution` *(Type: Text)* -> `1024`
     - `texture_size` *(Type: Text)* -> `2048`
3. **Check Status:** `GET {{API_URL}}/jobs/{{job_id}}`
4. **Download GLB:** `GET {{API_URL}}/jobs/{{job_id}}/download` -> click **Send and Download** to save `.glb`.

---

## Other Execution Methods

### 1. External Text-to-Image API (Skip Local `sdxl-turbo`)

To use an external image generator (such as OpenAI Images API, Together, Replicate wrapper, or a custom Flux/SDXL microservice) instead of local `stabilityai/sdxl-turbo`, set these env vars before starting `uvicorn`:

```bash
export TEXT2IMG_API_URL="https://api.openai.com/v1/images/generations"
export TEXT2IMG_API_KEY="sk-..."
```

`server.py` sends a JSON POST (`{"prompt": ..., "n": 1, "size": "512x512", "response_format": "b64_json"}`) and accepts either raw `image/*` bytes or JSON with `data[0].b64_json`, `image_base64`, or `image`.

### 2. Direct CLI Inference (`inference.py`)

Run Pixal3D directly on the Linux/Colab machine without FastAPI:

```bash
cd /content/Pixal3D
source /content/venvs/trellis2/bin/activate

ATTN_BACKEND=sdpa python inference.py \
  --image assets/images/0_img.png \
  --output ./test_output.glb \
  --low_vram \
  --resolution 1024 \
  --texture_size 2048
```

### 3. Direct Python API (`pixal3d_t4_engine.py`)

Invoke the streaming T4 engine from your own Python scripts or batch pipelines:

```python
from pixal3d_t4_engine import run_pixal3d_t4

glb_path = run_pixal3d_t4(
    image_path="/content/Pixal3D/assets/images/0_img.png",
    output_path="/content/my_asset.glb",
    resolution=1024,
    texture_size=2048,
    seed=42,
    on_stage=lambda stage: print("Current stage:", stage),
)
```

---

## Operations & Troubleshooting

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `ERR_NGROK_108` in `/content/Pixal3D/ngrok.log` | Free ngrok accounts allow only **1 simultaneous agent**. Another Colab tab/session is still holding your token. | Close/disconnect the other Colab runtime or stop agents at https://dashboard.ngrok.com/agents, then re-run Cell 5. |
| Browser/fetch receives HTML warning page instead of JSON | Missing ngrok free-tier skip header. | Add header `ngrok-skip-browser-warning: true` to every request. |
| `409 Conflict` on `/jobs/{job_id}/download` | Job is still `queued` or `processing`. | Wait until `GET /jobs/{job_id}` returns `"status": "completed"`. |
| `400 Bad Request` on `/generate` | Missing both `image` and `prompt`, unsupported image format, or `resolution > 1024`. | Provide a valid PNG/JPG/WEBP or non-empty `prompt` and keep `resolution <= 1024`. |
| First `/generate` job takes ~15–17 min instead of ~11–12 min | `PRECACHE_WEIGHTS_NOW=False` downloads ~26 GB HF checkpoints on the first job only. | Normal on job #1; set `PRECACHE_WEIGHTS_NOW=True` in Cell 1 if you want weights pre-cached during startup. |
| Inspect live server or ngrok logs in Colab | Need real-time stage/VRAM logs. | Run `!tail -n 60 /content/Pixal3D/server.log` or `!cat /content/Pixal3D/ngrok.log`. |
