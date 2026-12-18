"""Reproducible T4 benchmark & 0.5s nvidia-smi GPU telemetry harness for Pixal3D."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

for _cand in ("/content/Pixal3D", str(Path(__file__).resolve().parent.parent)):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import pixal3d_t4_engine as eng


class GPUProfiler:
    def __init__(self, csv_path: Optional[str] = None, interval: float = 0.5):
        self.csv_path = csv_path
        self.interval = interval
        self.stage = "init"
        self._stop = threading.Event()
        self.samples: list[dict] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.t0 = time.time()
        self._thread.start()

    def set_stage(self, stage: str) -> None:
        self.stage = stage

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        if self.csv_path and self.samples:
            os.makedirs(os.path.dirname(os.path.abspath(self.csv_path)), exist_ok=True)
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.samples[0].keys()))
                writer.writeheader()
                writer.writerows(self.samples)

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            ts = time.time() - self.t0
            try:
                out = subprocess.check_output(cmd, text=True).strip()
                parts = [p.strip() for p in out.split(",")]
                self.samples.append({
                    "t_sec": round(ts, 2),
                    "stage": self.stage,
                    "gpu_util_pct": float(parts[0]),
                    "mem_util_pct": float(parts[1]),
                    "mem_used_mb": float(parts[2]),
                    "mem_total_mb": float(parts[3]),
                    "power_w": float(parts[4]),
                    "sm_clock_mhz": float(parts[5]),
                    "temp_c": float(parts[6]),
                })
            except Exception:
                pass
            self._stop.wait(self.interval)

    def summary(self) -> dict:
        if not self.samples:
            return {}
        by_stage: dict[str, list[dict]] = {}
        for s in self.samples:
            by_stage.setdefault(s["stage"], []).append(s)

        def _stats(rows: list[dict]) -> dict:
            utils = [r["gpu_util_pct"] for r in rows]
            mems = [r["mem_used_mb"] for r in rows]
            pwrs = [r["power_w"] for r in rows]
            return {
                "samples": len(rows),
                "mean_gpu_util_pct": round(sum(utils) / len(utils), 1),
                "p50_gpu_util_pct": round(sorted(utils)[len(utils) // 2], 1),
                "p90_gpu_util_pct": round(sorted(utils)[int(len(utils) * 0.9)], 1),
                "pct_time_gpu_ge_90": round(100.0 * sum(1 for u in utils if u >= 90) / len(utils), 1),
                "pct_time_gpu_le_10": round(100.0 * sum(1 for u in utils if u <= 10) / len(utils), 1),
                "max_vram_mb": round(max(mems), 1),
                "mean_power_w": round(sum(pwrs) / len(pwrs), 1),
            }

        return {
            "overall": _stats(self.samples),
            "by_stage": {k: _stats(v) for k, v in by_stage.items()},
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Pixal3D T4-Turbo v2.0 with GPU telemetry.")
    parser.add_argument("--image", default="/content/Pixal3D/assets/images/0_img.png")
    parser.add_argument("--output", default="/content/bench_outputs/bench_out.glb")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--texture-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precache-fp16", action="store_true", help="Pre-build compact FP16 safetensors cache first")
    parser.add_argument("--telemetry-csv", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if args.precache_fp16:
        eng.precache_fp16_checkpoints(include_moge=True)

    profiler = GPUProfiler(csv_path=args.telemetry_csv, interval=0.5)
    timings: dict = {}
    profiler.start()
    try:
        eng.run_pixal3d_t4(
            image_path=args.image,
            output_path=args.output,
            resolution=args.resolution,
            texture_size=args.texture_size,
            seed=args.seed,
            on_stage=profiler.set_stage,
            timings_out=timings,
        )
    finally:
        profiler.stop()

    report = {
        "image": args.image,
        "output": args.output,
        "resolution": args.resolution,
        "texture_size": args.texture_size,
        "seed": args.seed,
        "timings": timings,
        "gpu_telemetry": profiler.summary(),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
