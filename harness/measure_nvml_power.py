#!/usr/bin/env python3
"""
measure_nvml_power.py - Standalone NVIDIA GPU board power and mJ/tok integrator.

Measures GPU board power ONLY (explicitly excludes host CPU, RAM, motherboard, and PSU losses).
Uses pynvml when installed (supporting both hardware nvmlDeviceGetTotalEnergyConsumption
millijoule counters and trapezoidal integration of instantaneous power samples), with an
automatic nvidia-smi subprocess fallback when pynvml is unavailable.

MIT License (applies strictly to this public benchmark harness script).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import subprocess
import threading
import time
from typing import Any


def integrate_trapezoidal_j(samples: list[dict[str, float]]) -> float:
    """Compute gross energy in Joules via trapezoidal rule over strictly monotonic (elapsed_s, power_w) samples."""
    if len(samples) < 2:
        return 0.0
    total_j = 0.0
    for idx, (a, b) in enumerate(zip(samples, samples[1:]), start=1):
        t_a = float(a["elapsed_s"])
        t_b = float(b["elapsed_s"])
        if t_b < t_a:
            raise ValueError(
                f"Non-monotonic elapsed_s detected at sample {idx}: {t_b} < {t_a} "
                "(check for concatenated runs in CSV)."
            )
        dt = t_b - t_a
        total_j += 0.5 * (float(a["power_w"]) + float(b["power_w"])) * dt
    return total_j


def compute_energy_summary(
    samples: list[dict[str, float]],
    total_tokens: int,
    idle_w: float = 0.0,
    hw_energy_j: float | None = None,
    usd_per_kwh: float = 0.15,
) -> dict[str, Any]:
    """Compute standardized GPU board-power metrics (mJ/tok, kWh/1M tok, $/1M tok)."""
    if not samples:
        raise ValueError("No power samples recorded.")
    wall_s = max(1e-6, float(samples[-1]["elapsed_s"]) - float(samples[0]["elapsed_s"]))
    trap_j = integrate_trapezoidal_j(samples)
    total_j_gross = float(hw_energy_j) if hw_energy_j is not None else trap_j
    total_j_net = max(0.0, total_j_gross - float(idle_w) * wall_s)
    mean_w = total_j_gross / wall_s
    peak_w = max(float(s["power_w"]) for s in samples)
    peak_vram_mib = max(float(s.get("vram_used_mib", 0.0)) for s in samples)
    peak_temp_c = max(float(s.get("temp_c", 0.0)) for s in samples)

    toks = max(1, int(total_tokens))
    gross_mj_per_tok = (total_j_gross * 1000.0) / toks
    net_mj_per_tok = (total_j_net * 1000.0) / toks
    gross_kwh_1m = (gross_mj_per_tok * 1_000_000.0) / 3.6e9
    net_kwh_1m = (net_mj_per_tok * 1_000_000.0) / 3.6e9

    return {
        "power_scope": "NVML GPU board power only (excludes CPU/RAM/PSU)",
        "method": "nvml_hw_energy_counter" if hw_energy_j is not None else "trapezoidal_power_integration",
        "n_samples": len(samples),
        "wall_s": round(wall_s, 4),
        "total_tokens": int(total_tokens),
        "agg_tok_per_s": round(int(total_tokens) / wall_s, 2),
        "idle_w": round(float(idle_w), 4),
        "mean_w": round(mean_w, 3),
        "peak_w": round(peak_w, 2),
        "total_j_gross": round(total_j_gross, 3),
        "total_j_trapezoidal_check": round(trap_j, 3),
        "total_j_net": round(total_j_net, 3),
        "gross_mJ_per_tok": round(gross_mj_per_tok, 4),
        "net_mJ_per_tok": round(net_mj_per_tok, 4),
        "gross_kWh_per_1M_tok": round(gross_kwh_1m, 6),
        "net_kWh_per_1M_tok": round(net_kwh_1m, 6),
        "gross_usd_1M_at_015_kwh": round(gross_kwh_1m * usd_per_kwh, 6),
        "net_usd_1M_at_015_kwh": round(net_kwh_1m * usd_per_kwh, 6),
        "peak_vram_MiB": round(peak_vram_mib, 1),
        "peak_temp_C": round(peak_temp_c, 1),
    }


class NvmlPowerSampler:
    """Background GPU board-power sampler supporting pynvml or nvidia-smi fallback."""

    def __init__(self, gpu_index: int = 0, interval_s: float = 0.05):
        self.gpu_index = int(gpu_index)
        self.interval_s = float(interval_s)
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pynvml = None
        self._handle = None
        self._e0_mj: int | None = None
        self._e1_mj: int | None = None
        self._t0 = 0.0

        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:
            self._pynvml = None
            self._handle = None

    def _read_once(self) -> dict[str, Any]:
        ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        elapsed_s = round(time.perf_counter() - self._t0, 4)
        if self._pynvml is not None and self._handle is not None:
            p_w = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
            mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            temp = float(self._pynvml.nvmlDeviceGetTemperature(self._handle, self._pynvml.NVML_TEMPERATURE_GPU))
            return {
                "ts_utc": ts_utc,
                "elapsed_s": elapsed_s,
                "power_w": round(p_w, 3),
                "vram_used_mib": round(float(mem.used) / (1024.0 * 1024.0), 1),
                "vram_total_mib": round(float(mem.total) / (1024.0 * 1024.0), 1),
                "gpu_util_pct": float(util.gpu),
                "temp_c": round(temp, 1),
            }
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={self.gpu_index}",
                "--query-gpu=power.draw,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3.0,
        ).strip()
        parts = [float(x.strip()) for x in out.split(",")]
        return {
            "ts_utc": ts_utc,
            "elapsed_s": elapsed_s,
            "power_w": round(parts[0], 3),
            "vram_used_mib": round(parts[1], 1),
            "vram_total_mib": round(parts[2], 1),
            "gpu_util_pct": parts[3],
            "temp_c": round(parts[4], 1),
        }

    def _hw_energy_mj(self) -> int | None:
        if self._pynvml is None or self._handle is None:
            return None
        try:
            return int(self._pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))
        except Exception:
            return None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._e0_mj = self._hw_energy_mj()
        self.samples.append(self._read_once())
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.samples.append(self._read_once())
            except Exception:
                pass

    def stop(self) -> float | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        try:
            self.samples.append(self._read_once())
        except Exception:
            pass
        self._e1_mj = self._hw_energy_mj()
        if self._e0_mj is not None and self._e1_mj is not None and self._e1_mj >= self._e0_mj:
            return (self._e1_mj - self._e0_mj) / 1000.0
        return None

    def write_csv(self, path: pathlib.Path) -> None:
        fields = ["ts_utc", "elapsed_s", "power_w", "vram_used_mib", "vram_total_mib", "gpu_util_pct", "temp_c"]
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(self.samples)

    def close(self) -> None:
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._pynvml = None


def run_self_test() -> None:
    # Linear ramp from 100 W to 200 W over 10.0 s -> exact area = 1,500.0 J
    synth = [
        {"elapsed_s": float(t), "power_w": 100.0 + 10.0 * t, "vram_used_mib": 8192.0, "temp_c": 62.0}
        for t in range(11)
    ]
    j = integrate_trapezoidal_j(synth)
    assert abs(j - 1500.0) < 1e-9, f"Expected 1500.0 J, got {j}"
    s = compute_energy_summary(synth, total_tokens=10000, idle_w=10.0, hw_energy_j=None)
    assert abs(s["gross_mJ_per_tok"] - 150.0) < 1e-6
    assert abs(s["net_mJ_per_tok"] - 140.0) < 1e-6
    assert abs(s["mean_w"] - 150.0) < 1e-6
    assert abs(s["gross_kWh_per_1M_tok"] - (150.0 * 1e6 / 3.6e9)) < 1e-6
    # Verify non-monotonic elapsed_s (e.g. concatenated dual-run CSV) fails loudly
    bad_concat = [{"elapsed_s": 10.0, "power_w": 100.0}, {"elapsed_s": 0.04, "power_w": 50.0}]
    try:
        integrate_trapezoidal_j(bad_concat)
        raise AssertionError("Expected ValueError on non-monotonic elapsed_s")
    except ValueError:
        pass
    print("SELF_TEST_PASS: measure_nvml_power.py (trapezoidal integration + monotonic guard verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone NVML GPU board power meter.")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--duration-s", type=float, default=10.0)
    ap.add_argument("--interval-s", type=float, default=0.1)
    ap.add_argument("--tokens", type=int, default=1000)
    ap.add_argument("--idle-w", type=float, default=0.0)
    ap.add_argument("--csv-out", type=pathlib.Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    sampler = NvmlPowerSampler(gpu_index=args.gpu, interval_s=args.interval_s)
    try:
        sampler.start()
        time.sleep(args.duration_s)
        hw_j = sampler.stop()
        if args.csv_out:
            sampler.write_csv(args.csv_out)
        summary = compute_energy_summary(sampler.samples, total_tokens=args.tokens, idle_w=args.idle_w, hw_energy_j=hw_j)
        print(json.dumps(summary, indent=2, allow_nan=False))
    finally:
        sampler.close()


if __name__ == "__main__":
    main()
