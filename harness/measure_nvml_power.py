#!/usr/bin/env python3
"""
measure_nvml_power.py - Standalone NVIDIA GPU board power and mJ/tok integrator.

Measures GPU board power ONLY (explicitly excludes host CPU, RAM, motherboard, and PSU losses).
Supports single-GPU local metering via pynvml (both hardware nvmlDeviceGetTotalEnergyConsumption
millijoule counters and trapezoidal integration of instantaneous power samples) with automatic
nvidia-smi fallback, multi-GPU local metering, and remote SSH host GPU metering (streaming
nvidia-smi over a single SSH session for multi-host RPC setups such as Track 02).

MIT License (applies strictly to this public benchmark harness script).
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import subprocess
import threading
import time
from typing import Any, Sequence


def _safe_float(raw: str, default: float = 0.0) -> float:
    s = raw.strip()
    if not s or s.upper() in {"N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"}:
        return default
    return float(s)


def parse_nvidia_smi_csv_line(line: str, ts_utc: str, elapsed_s: float) -> dict[str, Any] | None:
    """Parse one `nvidia-smi --query-gpu=power.draw,memory.used,memory.total,utilization.gpu,temperature.gpu` CSV row."""
    raw = line.strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) < 5:
        return None
    try:
        power_w = _safe_float(parts[0])
        vram_used = _safe_float(parts[1])
        vram_total = _safe_float(parts[2])
        gpu_util = _safe_float(parts[3])
        temp_c = _safe_float(parts[4])
    except ValueError:
        return None
    return {
        "ts_utc": ts_utc,
        "elapsed_s": round(float(elapsed_s), 4),
        "power_w": round(power_w, 3),
        "vram_used_mib": round(vram_used, 1),
        "vram_total_mib": round(vram_total, 1),
        "gpu_util_pct": gpu_util,
        "temp_c": round(temp_c, 1),
    }


def parse_remote_nvml_spec(spec: str) -> tuple[str, int]:
    """Parse `SSH_HOST[:GPU_IDX]` (defaults to GPU index 0 when omitted)."""
    s = spec.strip()
    if not s:
        raise ValueError("Empty remote NVML spec.")
    if ":" in s:
        host, idx_str = s.rsplit(":", 1)
        host = host.strip()
        if not host:
            raise ValueError(f"Missing SSH host in remote NVML spec: {spec!r}")
        try:
            gpu_idx = int(idx_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid GPU index in remote NVML spec: {spec!r}") from exc
        if gpu_idx < 0:
            raise ValueError(f"GPU index must be >= 0 in remote NVML spec: {spec!r}")
        return host, gpu_idx
    return s, 0


def _sanitize_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("_") or "gpu"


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


class RemoteSshNvmlSampler:
    """Background GPU board-power sampler over a single persistent SSH nvidia-smi stream."""

    def __init__(self, ssh_host: str, gpu_index: int = 0, interval_ms: int = 250):
        self.ssh_host = str(ssh_host).strip()
        self.gpu_index = int(gpu_index)
        self.interval_ms = max(50, int(interval_ms))
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._t0 = 0.0
        self.last_error: str | None = None

    def _build_cmd(self) -> list[str]:
        remote_cmd = (
            f"nvidia-smi --id={self.gpu_index} "
            "--query-gpu=power.draw,memory.used,memory.total,utilization.gpu,temperature.gpu "
            f"--format=csv,noheader,nounits --loop-ms={self.interval_ms}"
        )
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            self.ssh_host,
            remote_cmd,
        ]

    def start(self) -> None:
        self.samples.clear()
        self.last_error = None
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            self._build_cmd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                elapsed_s = time.perf_counter() - self._t0
                row = parse_nvidia_smi_csv_line(line, ts_utc=ts_utc, elapsed_s=elapsed_s)
                if row is not None:
                    self.samples.append(row)
        except Exception as exc:
            self.last_error = str(exc)

    def stop(self) -> float | None:
        self._stop.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            if proc.stderr is not None:
                try:
                    err_txt = proc.stderr.read().strip()
                    if err_txt and not self.samples:
                        self.last_error = err_txt
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        return None

    def write_csv(self, path: pathlib.Path) -> None:
        fields = ["ts_utc", "elapsed_s", "power_w", "vram_used_mib", "vram_total_mib", "gpu_util_pct", "temp_c"]
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(self.samples)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


def combine_energy_summaries(
    per_gpu_summaries: dict[str, dict[str, Any]],
    total_tokens: int,
    idle_w: float = 0.0,
    usd_per_kwh: float = 0.15,
    wall_s: float | None = None,
) -> dict[str, Any]:
    """Aggregate per-GPU board-power summaries across multiple local and/or remote GPUs."""
    if not per_gpu_summaries:
        raise ValueError("No per-GPU energy summaries provided.")
    eff_wall_s = (
        max(1e-6, float(wall_s))
        if wall_s is not None
        else max(1e-6, max(float(s["wall_s"]) for s in per_gpu_summaries.values()))
    )
    total_j_gross = sum(float(s["total_j_gross"]) for s in per_gpu_summaries.values())
    total_j_trap = sum(float(s["total_j_trapezoidal_check"]) for s in per_gpu_summaries.values())
    total_j_net = max(0.0, total_j_gross - float(idle_w) * eff_wall_s)
    combined_mean_w = total_j_gross / eff_wall_s
    sum_peak_w = sum(float(s["peak_w"]) for s in per_gpu_summaries.values())
    combined_peak_vram_mib = sum(float(s["peak_vram_MiB"]) for s in per_gpu_summaries.values())
    max_temp_c = max(float(s["peak_temp_C"]) for s in per_gpu_summaries.values())
    total_samples = sum(int(s["n_samples"]) for s in per_gpu_summaries.values())

    toks = max(1, int(total_tokens))
    gross_mj_per_tok = (total_j_gross * 1000.0) / toks
    net_mj_per_tok = (total_j_net * 1000.0) / toks
    gross_kwh_1m = (gross_mj_per_tok * 1_000_000.0) / 3.6e9
    net_kwh_1m = (net_mj_per_tok * 1_000_000.0) / 3.6e9

    return {
        "power_scope": "Combined multi-GPU NVML board power only (excludes CPU/RAM/PSU)",
        "method": "multi_gpu_combined",
        "gpu_count": len(per_gpu_summaries),
        "n_samples_total": total_samples,
        "wall_s": round(eff_wall_s, 4),
        "total_tokens": int(total_tokens),
        "agg_tok_per_s": round(int(total_tokens) / eff_wall_s, 2),
        "idle_w": round(float(idle_w), 4),
        "combined_mean_w": round(combined_mean_w, 3),
        "sum_of_gpu_peak_w": round(sum_peak_w, 2),
        "total_j_gross": round(total_j_gross, 3),
        "total_j_trapezoidal_check": round(total_j_trap, 3),
        "total_j_net": round(total_j_net, 3),
        "gross_mJ_per_tok": round(gross_mj_per_tok, 4),
        "net_mJ_per_tok": round(net_mj_per_tok, 4),
        "gross_kWh_per_1M_tok": round(gross_kwh_1m, 6),
        "net_kWh_per_1M_tok": round(net_kwh_1m, 6),
        "gross_usd_1M_at_015_kwh": round(gross_kwh_1m * usd_per_kwh, 6),
        "net_usd_1M_at_015_kwh": round(net_kwh_1m * usd_per_kwh, 6),
        "combined_peak_vram_MiB": round(combined_peak_vram_mib, 1),
        "max_temp_C": round(max_temp_c, 1),
        "per_gpu": per_gpu_summaries,
    }


class MultiGpuPowerSampler:
    """Synchronized board-power sampler across local NVML GPUs and optional remote SSH GPUs."""

    def __init__(
        self,
        local_gpu_indices: Sequence[int] = (),
        remote_specs: Sequence[str] = (),
        interval_s: float = 0.05,
        remote_interval_ms: int = 250,
    ):
        self.samplers: list[tuple[str, Any]] = []
        self._hw_j: dict[str, float | None] = {}
        seen: set[str] = set()
        for idx in local_gpu_indices:
            label = f"local:gpu{int(idx)}"
            if label not in seen:
                seen.add(label)
                self.samplers.append((label, NvmlPowerSampler(gpu_index=int(idx), interval_s=interval_s)))
        for spec in remote_specs:
            host, idx = parse_remote_nvml_spec(spec)
            label = f"remote:{host}:gpu{idx}"
            if label not in seen:
                seen.add(label)
                self.samplers.append(
                    (label, RemoteSshNvmlSampler(ssh_host=host, gpu_index=idx, interval_ms=remote_interval_ms))
                )

    @property
    def target_labels(self) -> list[str]:
        return [label for label, _ in self.samplers]

    def start(self) -> None:
        self._hw_j.clear()
        for _, sampler in self.samplers:
            sampler.start()

    def stop(self) -> dict[str, float | None]:
        self._hw_j = {}
        for label, sampler in self.samplers:
            self._hw_j[label] = sampler.stop()
        return dict(self._hw_j)

    def write_csvs(self, base_path: pathlib.Path) -> list[pathlib.Path]:
        written: list[pathlib.Path] = []
        if len(self.samplers) == 1:
            _, sampler = self.samplers[0]
            if sampler.samples:
                sampler.write_csv(base_path)
                written.append(base_path)
            return written
        for label, sampler in self.samplers:
            if sampler.samples:
                out_path = base_path.with_name(f"{base_path.stem}_{_sanitize_label(label)}{base_path.suffix}")
                sampler.write_csv(out_path)
                written.append(out_path)
        return written

    def summarize(
        self,
        total_tokens: int,
        idle_w: float = 0.0,
        usd_per_kwh: float = 0.15,
        wall_s: float | None = None,
    ) -> dict[str, Any] | None:
        per_gpu: dict[str, dict[str, Any]] = {}
        for label, sampler in self.samplers:
            if not sampler.samples:
                err = getattr(sampler, "last_error", None)
                if err:
                    raise RuntimeError(f"No NVML samples collected from {label}: {err}")
                continue
            per_gpu[label] = compute_energy_summary(
                sampler.samples,
                total_tokens=total_tokens,
                idle_w=idle_w if len(self.samplers) == 1 else 0.0,
                hw_energy_j=self._hw_j.get(label),
                usd_per_kwh=usd_per_kwh,
            )
        if not per_gpu:
            return None
        if len(self.samplers) == 1:
            return next(iter(per_gpu.values()))
        return combine_energy_summaries(
            per_gpu,
            total_tokens=total_tokens,
            idle_w=idle_w,
            usd_per_kwh=usd_per_kwh,
            wall_s=wall_s,
        )

    def close(self) -> None:
        for _, sampler in self.samplers:
            sampler.close()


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
    # Verify remote CSV row & spec parsers
    row = parse_nvidia_smi_csv_line("142.50, 11629, 16303, 98, 64", ts_utc="2026-12-16T00:00:00Z", elapsed_s=1.25)
    assert row is not None and row["power_w"] == 142.5 and row["vram_used_mib"] == 11629.0
    assert parse_remote_nvml_spec("rpc-worker") == ("rpc-worker", 0)
    assert parse_remote_nvml_spec("rpc-worker:1") == ("rpc-worker", 1)
    # Verify dual-GPU combined energy summary (e.g. local GPU 0 + remote RPC host GPU 0)
    synth_gpu0 = [
        {"elapsed_s": float(t), "power_w": 100.0 + 10.0 * t, "vram_used_mib": 11629.0, "temp_c": 61.0}
        for t in range(11)
    ]
    synth_gpu1 = [
        {"elapsed_s": float(t), "power_w": 100.0, "vram_used_mib": 13302.0, "temp_c": 58.0}
        for t in range(11)
    ]
    s0 = compute_energy_summary(synth_gpu0, total_tokens=10000, idle_w=0.0, hw_energy_j=None)
    s1 = compute_energy_summary(synth_gpu1, total_tokens=10000, idle_w=0.0, hw_energy_j=None)
    comb = combine_energy_summaries({"local:gpu0": s0, "remote:rpc-worker:gpu0": s1}, total_tokens=10000, idle_w=25.0)
    assert comb["gpu_count"] == 2
    assert abs(comb["total_j_gross"] - 2500.0) < 1e-6
    assert abs(comb["total_j_net"] - 2250.0) < 1e-6
    assert abs(comb["combined_mean_w"] - 250.0) < 1e-6
    assert abs(comb["combined_peak_vram_MiB"] - 24931.0) < 1e-6
    assert abs(comb["gross_mJ_per_tok"] - 250.0) < 1e-6
    assert abs(comb["net_mJ_per_tok"] - 225.0) < 1e-6
    print("SELF_TEST_PASS: measure_nvml_power.py (single + multi-GPU + remote SSH parser + monotonic guard verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone NVML GPU board power meter (local + optional remote SSH).")
    ap.add_argument("--gpu", type=int, default=0, help="Single local GPU index (default 0; ignored if --gpus is set)")
    ap.add_argument("--gpus", type=str, default="", help="Comma-separated local GPU indices (e.g. 0,1)")
    ap.add_argument(
        "--remote-nvml",
        action="append",
        default=[],
        help="Remote SSH GPU target(s) as SSH_HOST[:GPU_IDX] (repeatable or comma-separated)",
    )
    ap.add_argument("--duration-s", type=float, default=10.0)
    ap.add_argument("--interval-s", type=float, default=0.1)
    ap.add_argument("--remote-interval-ms", type=int, default=250)
    ap.add_argument("--tokens", type=int, default=1000)
    ap.add_argument("--idle-w", type=float, default=0.0)
    ap.add_argument("--csv-out", type=pathlib.Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    local_gpus = (
        [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        if args.gpus.strip()
        else ([args.gpu] if args.gpu >= 0 else [])
    )
    remote_specs = [part.strip() for item in args.remote_nvml for part in item.split(",") if part.strip()]

    sampler = MultiGpuPowerSampler(
        local_gpu_indices=local_gpus,
        remote_specs=remote_specs,
        interval_s=args.interval_s,
        remote_interval_ms=args.remote_interval_ms,
    )
    try:
        sampler.start()
        time.sleep(args.duration_s)
        sampler.stop()
        if args.csv_out:
            sampler.write_csvs(args.csv_out)
        summary = sampler.summarize(total_tokens=args.tokens, idle_w=args.idle_w)
        print(json.dumps(summary, indent=2, allow_nan=False))
    finally:
        sampler.close()


if __name__ == "__main__":
    main()
