#!/usr/bin/env bash
# Automated T4-Turbo v2.0 (sm_75, CUDA 13.0, Python 3.12) setup for TencentARC/Pixal3D + FastAPI service.
# Downloads precompiled sm_75 extensions from GitHub Releases (~3s) or compiles from source if unavailable.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_REPO="$(cd "${SCRIPT_DIR}/.." && pwd)"
PIXAL3D_DIR="${PIXAL3D_DIR:-/content/Pixal3D}"
TRELLIS2_DIR="${TRELLIS2_DIR:-/content/TRELLIS.2}"
VENV_DIR="${VENV_DIR:-/content/venvs/trellis2}"
RELEASE_URL="${SM75_RELEASE_URL:-https://github.com/msaadakram/Pixal3d-model-on-T4-GPU/releases/download/v1.0.0/pixal3d_sm75_extensions.tar.gz}"

unset UV_SYSTEM_PYTHON || true
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
[ -d "$CUDA_HOME" ] || export CUDA_HOME="/usr/local/cuda"
export TORCH_CUDA_ARCH_LIST="7.5"
export MAX_JOBS=2
export FORCE_CUDA=1

echo "=== 1. Hardware & Compiler Verification ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
nvcc --version | tail -n 2

echo "=== 2. Python 3.12 Venv & PyTorch 2.9.0+cu130 + Prebuilt NATTEN ==="
if [ ! -f /usr/include/python3.12/Python.h ]; then
  apt-get update -qq && apt-get install -y -qq python3.12-dev libjpeg-dev ninja-build >/dev/null
fi
mkdir -p "$(dirname "$VENV_DIR")"
[ -x "${VENV_DIR}/bin/python" ] || uv venv "$VENV_DIR" --python /usr/bin/python3.12 --seed

PY="${VENV_DIR}/bin/python"
PIP="${VENV_DIR}/bin/pip"
SITE="${VENV_DIR}/lib/python3.12/site-packages"

uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.9.0+cu130 torchvision==0.24.0+cu130

uv pip install --python "$PY" \
  "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.5/natten-0.21.5%2Btorch290cu130-cp312-cp312-linux_x86_64.whl"

echo "=== 3. Clone TencentARC/Pixal3D & Install Python Dependencies ==="
if [ ! -d "$PIXAL3D_DIR" ]; then
  git clone --depth 1 https://github.com/TencentARC/Pixal3D.git "$PIXAL3D_DIR"
fi

uv pip install --python "$PY" \
  ninja wheel packaging lpips tensorboard pandas einops safetensors huggingface-hub \
  fastapi "uvicorn[standard]" python-multipart httpx pyngrok scipy psutil pytest \
  "git+https://github.com/microsoft/MoGe.git" \
  pillow==12.0.0 imageio==2.37.2 imageio-ffmpeg==0.6.0 tqdm==4.67.1 easydict==1.13 \
  opencv-python-headless==4.12.0.88 "trimesh>=4.11" transformers==4.57.3 \
  zstandard==0.25.0 kornia==0.8.2 timm==1.0.22 diffusers==0.37.1 accelerate==1.13.0 plyfile==1.1.3

uv pip install --python "$PY" --force-reinstall --no-deps \
  https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl

echo "=== 4. Install sm_75 CUDA Extensions (GitHub Release Fast Path -> Source Fallback) ==="
ARCHIVE="/tmp/pixal3d_sm75_extensions.tar.gz"
if curl -fL --retry 3 -o "$ARCHIVE" "$RELEASE_URL"; then
  echo "Cleaning prior extension folders (e.g. MoGe's transitive flex_gemm) and extracting precompiled sm_75 archive into ${SITE}..."
  rm -rf "${SITE}"/nvdiffrast* "${SITE}"/_nvdiffrast* "${SITE}"/nvdiffrec* "${SITE}"/flex_gemm* "${SITE}"/cumesh* "${SITE}"/o_voxel*
  tar -xzf "$ARCHIVE" -C "$SITE"
  rm -f "$ARCHIVE"
else
  echo "Prebuilt archive unavailable; compiling all 5 CUDA extensions for sm_75..."
  [ -d "$TRELLIS2_DIR" ] || git clone --depth 1 --recursive --shallow-submodules https://github.com/microsoft/TRELLIS.2.git "$TRELLIS2_DIR"
  mkdir -p /tmp/extensions
  [ -d /tmp/extensions/nvdiffrast ] || git clone --depth 1 -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast
  [ -d /tmp/extensions/nvdiffrec ] || git clone --depth 1 -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/extensions/nvdiffrec
  [ -d /tmp/extensions/FlexGEMM ] || git clone --depth 1 --recursive --shallow-submodules https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM
  [ -d /tmp/extensions/CuMesh ] || git clone --depth 1 --recursive --shallow-submodules https://github.com/JeffreyXiang/CuMesh.git /tmp/extensions/CuMesh

  "$PIP" install --no-build-isolation /tmp/extensions/nvdiffrast
  "$PIP" install --no-build-isolation /tmp/extensions/nvdiffrec
  "$PIP" install --no-build-isolation --force-reinstall --no-deps /tmp/extensions/FlexGEMM
  "$PIP" install --no-build-isolation /tmp/extensions/CuMesh
  rm -rf /tmp/extensions/o-voxel && cp -r "${TRELLIS2_DIR}/o-voxel" /tmp/extensions/o-voxel
  "$PIP" install --no-build-isolation /tmp/extensions/o-voxel
fi

echo "=== 5. Overlay T4-Turbo v2.0 Kernels, Engine, Server, GLB Verifier & Patched CLI ==="
cp "${DEPLOY_REPO}/pixal3d_t4_kernels.py" "${PIXAL3D_DIR}/pixal3d_t4_kernels.py"
cp "${DEPLOY_REPO}/pixal3d_t4_engine.py" "${PIXAL3D_DIR}/pixal3d_t4_engine.py"
cp "${DEPLOY_REPO}/server.py" "${PIXAL3D_DIR}/server.py"
cp "${DEPLOY_REPO}/verify_glb.py" "${PIXAL3D_DIR}/verify_glb.py"
sed -i 's|Ruicheng/moge-2-vitl|microsoft/moge-2-vitl|g' "${PIXAL3D_DIR}/inference.py"

# Patch inference.py so --low_vram delegates cleanly to T4-Turbo v2.0 engine on sm_75 GPUs
"$PY" - "${PIXAL3D_DIR}/inference.py" <<'PYEOF'
import sys
from pathlib import Path

p = Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
marker = "# [T4-TURBO-DELEGATE]"
if marker not in txt:
    target = "    # Load models\n    pipeline = init_pipeline(model_path, low_vram=low_vram)"
    replacement = (
        f"    {marker}\n"
        "    if low_vram:\n"
        "        from pixal3d_t4_engine import run_pixal3d_t4\n"
        "        run_pixal3d_t4(\n"
        "            image_path=image_path,\n"
        "            output_path=output_path,\n"
        "            resolution=resolution if resolution > 0 else 1024,\n"
        "            texture_size=2048,\n"
        "            seed=seed,\n"
        "            manual_fov=manual_fov,\n"
        "            model_path=model_path,\n"
        "            max_num_tokens=max_num_tokens,\n"
        "            ss_sampling_steps=ss_sampling_steps,\n"
        "            shape_slat_sampling_steps=shape_slat_sampling_steps,\n"
        "            tex_slat_sampling_steps=tex_slat_sampling_steps,\n"
        "        )\n"
        "        return\n"
        "    # Load models\n"
        "    pipeline = init_pipeline(model_path, low_vram=low_vram)"
    )
    if target in txt:
        txt = txt.replace(target, replacement, 1)
        p.write_text(txt, encoding="utf-8")
        print("Patched inference.py --low_vram to delegate to T4-Turbo v2.0 engine.")
PYEOF

echo "=== 6. Smoke-Test All Extensions & Verify Fused Turing Kernels on GPU ==="
"$PY" -c "
import sys
sys.path.insert(0, '${PIXAL3D_DIR}')
import torch, natten, nvdiffrast.torch, nvdiffrec_render, flex_gemm, cumesh, o_voxel, o_voxel.postprocess, fastapi, pyngrok
from flex_gemm.ops.grid_sample import grid_sample_3d
import pixal3d_t4_kernels
res = pixal3d_t4_kernels.verify_kernels(verbose=True)
assert res['qk_norm_rope']['q_cos'] > 0.99999
assert res['adaln_fp32_to_fp16']['cos'] > 0.99999
print('SETUP COMPLETE (v2.0 Turbo):', torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
"
