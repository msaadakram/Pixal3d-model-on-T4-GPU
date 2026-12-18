"""Tests for verify_glb.py: validates real generated GLBs and catches corrupted/invalid files."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import verify_glb as vg


def test_validate_rejects_missing_and_tiny_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        vg.validate_glb(str(tmp_path / "does_not_exist.glb"))

    tiny = tmp_path / "tiny.glb"
    tiny.write_bytes(b"glTF")
    with pytest.raises(ValueError):
        vg.validate_glb(str(tiny))


def test_validate_detects_missing_pbr_on_plain_mesh(tmp_path):
    box = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
    p = tmp_path / "plain_sphere.glb"
    box.export(str(p))
    res = vg.validate_glb(str(p))
    assert res["checks"]["valid_glb_header"] is True
    assert res["checks"]["all_vertices_finite"] is True
    assert res["checks"]["pbr_textures_present"] is False
    assert res["all_passed"] is False


def test_validate_generated_benchmark_glb_if_present():
    cand = Path("/content/bench_outputs/optimized_v2_0_img.glb")
    if not cand.exists():
        pytest.skip("No benchmark GLB found at /content/bench_outputs/optimized_v2_0_img.glb")
    res = vg.validate_glb(str(cand))
    assert res["all_passed"] is True, f"Failed checks: {res['checks']}"
    assert res["num_vertices"] > 100000
    assert res["num_faces"] > 100000
    assert res["pbr"]["baseColorTexture"]["size"] == [2048, 2048]
    assert res["pbr"]["metallicRoughnessTexture"]["size"] == [2048, 2048]
