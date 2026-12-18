"""FastAPI endpoint, concurrency lock, validation, CORS, and cleanup tests for server.py v2.0."""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (str(REPO_ROOT), "/content/Pixal3D"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import server as srv


def _make_png_bytes(size=(64, 64), color=(120, 180, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _fake_glb_bytes() -> bytes:
    body = b"\x00" * 2048
    total_len = 12 + len(body)
    return b"glTF" + (2).to_bytes(4, "little") + total_len.to_bytes(4, "little") + body


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(srv, "TMP_INPUTS_DIR", tmp_path / "tmp_inputs")
    srv.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    srv.TMP_INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    srv.jobs.clear()
    return TestClient(srv.app)


def test_health_endpoint_and_cors(client):
    r = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"
    body = r.json()
    assert body["status"] == "ok"
    assert body["engine_version"] == "2.0.0"
    assert body["attn_backend"] == "sdpa"
    assert body["max_resolution"] == 1024
    assert "vram_free_gb" in body
    assert "ram_available_gb" in body


def test_generate_validation_errors(client):
    # Neither image nor prompt
    r = client.post("/generate", data={"resolution": "1024"})
    assert r.status_code == 400

    # Resolution > 1024
    r = client.post("/generate", data={"prompt": "mug", "resolution": "1536"})
    assert r.status_code == 400

    # Texture size out of bounds
    r = client.post("/generate", data={"prompt": "mug", "texture_size": "8192"})
    assert r.status_code == 400

    # Decimation out of bounds
    r = client.post("/generate", data={"prompt": "mug", "decimation_target": "500"})
    assert r.status_code == 400

    # Unsupported extension
    r = client.post("/generate", files={"image": ("bad.gif", b"GIF89a", "image/gif")})
    assert r.status_code == 400

    # Corrupted PNG bytes
    r = client.post("/generate", files={"image": ("corrupt.png", b"not_a_png", "image/png")})
    assert r.status_code == 400

    # Empty image bytes
    r = client.post("/generate", files={"image": ("empty.png", b"", "image/png")})
    assert r.status_code == 400


def test_unknown_job_404(client):
    assert client.get("/jobs/nonexistent").status_code == 404
    assert client.get("/jobs/nonexistent/download").status_code == 404


def test_full_image_job_lifecycle_and_cleanup(client):
    fake_glb = _fake_glb_bytes()

    def _mock_engine(image_path, output_path, on_stage=None, timings_out=None, **kw):
        assert os.path.exists(image_path)
        if on_stage:
            on_stage("stage1_sparse_structure")
            on_stage("stage5_decoding_and_glb_export")
        Path(output_path).write_bytes(fake_glb)
        if timings_out is not None:
            timings_out["total_sec"] = 1.23
            timings_out["peak_vram_gb"] = 4.56
        return output_path

    with mock.patch.object(srv, "run_pixal3d_t4", side_effect=_mock_engine):
        r = client.post(
            "/generate",
            files={"image": ("test.png", _make_png_bytes(), "image/png")},
            data={"resolution": "512", "texture_size": "1024", "seed": "7"},
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]

        # Poll until completed
        status_data = None
        for _ in range(50):
            sr = client.get(f"/jobs/{job_id}")
            assert sr.status_code == 200
            status_data = sr.json()
            if status_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status_data["status"] == "completed"
        assert status_data["output_size_bytes"] == len(fake_glb)
        assert status_data["timings"]["total_sec"] == 1.23
        assert status_data["seed"] == 7

        # Temp input file must be cleaned up automatically
        assert list(srv.TMP_INPUTS_DIR.iterdir()) == []

        # Download GLB with exact Content-Type
        dl = client.get(f"/jobs/{job_id}/download")
        assert dl.status_code == 200
        assert dl.headers["content-type"] == "model/gltf-binary"
        assert dl.content == fake_glb

        # List jobs endpoint
        lj = client.get("/jobs")
        assert lj.status_code == 200
        assert lj.json()["count"] >= 1


def test_download_returns_409_while_not_completed(client):
    rec = srv.JobRecord(job_id="inprog123", status="processing", stage="stage3b_shape_1024")
    srv.jobs[rec.job_id] = rec
    r = client.get("/jobs/inprog123/download")
    assert r.status_code == 409
