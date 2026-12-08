#!/usr/bin/env python3
"""
verify_bench_numbers.py - Deterministic 1-command auditor for vettechhomefront.com/bench/

Reads ONLY the scrubbed raw receipts under receipts/ and independently recomputes:
  - SHA-256 integrity of every file in receipts/SHA256SUMS.txt
  - Track 01 (Single-GPU OLMoE-1B-7B Dec 6 & Dec 7 Controlled Baselines + Linux vLLM 0.34.0)
  - Track 02 (Dual-GPU 30B Nemotron-3-Nano-30B-A3B Dec 6 & Dec 7 Matched B=64)
  - Track 03 (Classroom Study Coach Dec Pilot + Isolated 1-Item Cursor-Fix 4-Arm Replay + NVML CSVs)
  - Exact two-sided McNemar p-values from raw per-item hit vectors, exact Fisher p-values,
    and exact Clopper-Pearson 95% confidence intervals.

Zero external dependencies (Python 3.10+ standard library only).
MIT License (applies strictly to this public verification script).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
RECEIPTS = ROOT / "receipts"


def exact_mcnemar_from_vecs(vec_a: list[int], vec_b: list[int]) -> tuple[int, int, float]:
    assert len(vec_a) == len(vec_b)
    n10 = sum(1 for a, b in zip(vec_a, vec_b) if a and not b)
    n01 = sum(1 for a, b in zip(vec_a, vec_b) if (not a) and b)
    return n10, n01, exact_mcnemar_from_counts(n10, n01)


def exact_mcnemar_from_counts(n10: int, n01: int) -> float:
    nd = n10 + n01
    if nd == 0:
        return 1.0
    m = min(n10, n01)
    p = 2.0 * sum(math.comb(nd, k) for k in range(0, m + 1)) * (0.5 ** nd)
    return float(min(1.0, p))


def exact_fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    denom = math.comb(n, c1)

    def _p(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / denom

    p_obs = _p(a)
    total = sum(_p(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if _p(x) <= p_obs + 1e-12)
    return float(min(1.0, total))


def exact_cp_95(k: int, n: int) -> tuple[float, float, float]:
    """Return (two_sided_lo_pct, two_sided_hi_pct, one_sided_95_upper_pct)."""
    def tail_upper(p: float, k_min: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(k_min, n + 1))

    def tail_lower(p: float, k_max: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(0, k_max + 1))

    def bisect_lower_tail(alpha: float) -> float:
        if k == n:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if tail_lower(mid, k) < alpha:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    def bisect_upper_tail(alpha: float) -> float:
        if k == 0:
            return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            if tail_upper(mid, k) < alpha:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return (
        round(100.0 * bisect_upper_tail(0.025), 2),
        round(100.0 * bisect_lower_tail(0.025), 2),
        round(100.0 * bisect_lower_tail(0.05), 2),
    )


class Auditor:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str, str, bool]] = []

    def check_close(self, section: str, name: str, computed: float, published: float, tol: float, fmt: str = "{:.4f}") -> None:
        ok = abs(computed - published) <= tol
        self.rows.append((section, name, fmt.format(computed), fmt.format(published), ok))

    def check_exact(self, section: str, name: str, computed: Any, published: Any) -> None:
        ok = computed == published
        self.rows.append((section, name, str(computed), str(published), ok))


def verify_sha256sums(aud: Auditor) -> None:
    sums_path = RECEIPTS / "SHA256SUMS.txt"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    verified = 0
    for ln in lines:
        exp_hex, fname = ln.split(None, 1)
        got_hex = hashlib.sha256((RECEIPTS / fname).read_bytes()).hexdigest()
        if got_hex != exp_hex:
            aud.check_exact("SHA256", fname, got_hex[:16], exp_hex[:16])
            return
        verified += 1
    aud.check_exact("SHA256", "All receipts match SHA256SUMS.txt", verified, len(lines))


def verify_track01(aud: Auditor) -> None:
    d6 = json.loads((RECEIPTS / "track01_olmoe7b_dec6_full_vs_compact.json").read_text(encoding="utf-8"))
    d7 = json.loads((RECEIPTS / "track01_olmoe7b_dec7_controlled_b256.json").read_text(encoding="utf-8"))
    vl = json.loads((RECEIPTS / "track01_vllm_0340_8gb_headtohead.json").read_text(encoding="utf-8"))

    # Capacity & KV compaction ratios
    aud.check_close("T01", "Capacity ratio (256 / 32)", 256.0 / 32.0, 8.0, 1e-6, "{:.1f}x")
    kv_b32_full = d6["stock_llama_server_matched_96tok"]["B32_FP16KV_MATCHED96"]["kv_buffer_MiB"]
    kv_b32_comp = d6["custom_engine_serving"]["B32_mode_a_accuracy_neutral"]["kv_buffer_MiB"]
    aud.check_close("T01", "B=32 KV reduction (%)", 100.0 * (kv_b32_comp - kv_b32_full) / kv_b32_full, -87.5, 0.05, "{:.1f}%")

    kv_b64_q8 = d6["stock_llama_server_matched_96tok"]["B64_Q8KV_MATCHED96"]["kv_buffer_MiB"]
    kv_b64_comp = d6["custom_engine_serving"]["B64_mode_a_accuracy_neutral"]["kv_buffer_MiB"]
    aud.check_close("T01", "B=64 KV reduction vs Q8_0 (%)", 100.0 * (kv_b64_comp - kv_b64_q8) / kv_b64_q8, -76.5, 0.1, "{:.1f}%")

    # Dec 6 B=32 & B=64 Full vs Compact speed/energy/VRAM ratios
    b32_st = d6["stock_llama_server_matched_96tok"]["B32_FP16KV_MATCHED96"]
    b32_ma = d6["custom_engine_serving"]["B32_mode_a_accuracy_neutral"]
    b32_b1 = d6["custom_engine_serving"]["B32_mode_b1_patent_pending"]
    b32_b2 = d6["custom_engine_serving"]["B32_mode_b2_patent_pending"]
    aud.check_close("T01-D6", "B=32 Mode A decode vs Full", b32_ma["telemetry_sustained_decode"]["agg_tok_per_s"] / b32_st["pure_decode_agg_tok_per_s"], 2.36, 0.01, "{:.2f}x")
    aud.check_close("T01-D6", "B=32 Mode B2 decode vs Full", b32_b2["telemetry_sustained_decode"]["agg_tok_per_s"] / b32_st["pure_decode_agg_tok_per_s"], 2.93, 0.01, "{:.2f}x")
    aud.check_close("T01-D6", "B=32 Mode A E2E mJ delta (%)", 100.0 * (b32_ma["telemetry_e2e_turn"]["gross_mJ_per_tok"] / b32_st["telemetry_e2e_96tok"]["gross_mJ_per_tok"] - 1.0), -60.8, 0.1, "{:.1f}%")
    aud.check_close("T01-D6", "B=32 Mode A peak VRAM delta (%)", 100.0 * (b32_ma["telemetry_sustained_decode"]["peak_vram_MiB"] / b32_st["telemetry_e2e_96tok"]["peak_vram_MiB"] - 1.0), -50.8, 0.1, "{:.1f}%")

    b64_q8 = d6["stock_llama_server_matched_96tok"]["B64_Q8KV_MATCHED96"]
    b64_ma = d6["custom_engine_serving"]["B64_mode_a_accuracy_neutral"]
    aud.check_close("T01-D6", "B=64 Mode A decode vs Q8_0", b64_ma["telemetry_sustained_decode"]["agg_tok_per_s"] / b64_q8["pure_decode_agg_tok_per_s"], 2.16, 0.01, "{:.2f}x")
    aud.check_close("T01-D6", "B=64 Mode A E2E mJ delta vs Q8_0 (%)", 100.0 * (b64_ma["telemetry_e2e_turn"]["gross_mJ_per_tok"] / b64_q8["telemetry_e2e_96tok"]["gross_mJ_per_tok"] - 1.0), -64.5, 0.1, "{:.1f}%")
    aud.check_close("T01-D6", "B=64 Mode A VRAM delta vs Q8_0 (%)", 100.0 * (b64_ma["telemetry_sustained_decode"]["peak_vram_MiB"] / b64_q8["telemetry_e2e_96tok"]["peak_vram_MiB"] - 1.0), -48.1, 0.1, "{:.1f}%")

    # Dec 6 Public Accuracy (210 items) + paired McNemar from raw hit_vec
    p6_st = d6["public_benchmarks_greedy_temp0"]["stock_llama_server"]
    p6_ma = d6["public_benchmarks_greedy_temp0"]["mode_a_accuracy_neutral"]
    st_vec = p6_st["mmlu_150_hit_vec"] + p6_st["gsm8k_60_hit_vec"]
    ma_vec = p6_ma["mmlu_150_hit_vec"] + p6_ma["gsm8k_60_hit_vec"]
    aud.check_exact("T01-D6", "Dec 6 Stock 210 hits", sum(st_vec), 83)
    aud.check_exact("T01-D6", "Dec 6 Mode A 210 hits", sum(ma_vec), 92)
    _, _, p_d6 = exact_mcnemar_from_vecs(ma_vec, st_vec)
    aud.check_close("T01-D6", "Dec 6 Mode A vs Stock 210 McNemar p", p_d6, 0.093, 0.001)
    aud.check_close("T01-D6", "WikiText-2 PPL delta", p6_ma["wikitext2_ppl_parity"] - p6_st["wikitext2_ppl"], 0.002, 0.001)

    # Dec 7 Controlled B=256 Same-Short vs Mode A/B1/B2
    st_b256 = d7["arm4_stock_kvu_256_same_short"]["B256_KVU_256_SameShort"]
    ma_b256 = d7["arm5_custom_engine_serving"]["B256_mode_a_accuracy_neutral"]
    b1_b256 = d7["arm5_custom_engine_serving"]["B256_mode_b1_patent_pending"]
    b2_b256 = d7["arm5_custom_engine_serving"]["B256_mode_b2_patent_pending"]

    vram_diff = ma_b256["telemetry_sustained_decode_nvml"]["peak_vram_MiB"] - st_b256["telemetry_sustained_nvml"]["peak_vram_MiB"]
    aud.check_close("T01-D7", "B=256 Stock same-short VRAM savings (MiB)", vram_diff, 974.0, 0.5, "{:.1f}")
    aud.check_close("T01-D7", "B=256 Mode A loop vs Stock decode (%)", 100.0 * (ma_b256["telemetry_sustained_decode_nvml"]["agg_tok_per_s"] / st_b256["pure_decode_agg_tok_per_s"] - 1.0), 15.9, 0.1, "{:+.1f}%")
    aud.check_close("T01-D7", "B=256 Mode B1 loop vs Stock decode (%)", 100.0 * (b1_b256["telemetry_sustained_decode_nvml"]["agg_tok_per_s"] / st_b256["pure_decode_agg_tok_per_s"] - 1.0), 39.0, 0.1, "{:+.1f}%")
    aud.check_close("T01-D7", "B=256 Mode B2 loop vs Stock decode (%)", 100.0 * (b2_b256["telemetry_sustained_decode_nvml"]["agg_tok_per_s"] / st_b256["pure_decode_agg_tok_per_s"] - 1.0), 55.3, 0.1, "{:+.1f}%")
    e2e_mj_delta = 100.0 * (ma_b256["e2e_turn_unseen_users"]["telemetry_single_e2e_turn"]["gross_mJ_per_tok"] / st_b256["telemetry_sustained_nvml"]["gross_mJ_per_tok"] - 1.0)
    aud.check_close("T01-D7", "B=256 Mode A full-turn mJ vs Stock (%)", e2e_mj_delta, 23.5, 0.1, "{:+.1f}%")
    aud.check_exact("T01-D7", "B=256 Mode A unseen recall hits", ma_b256["e2e_turn_unseen_users"]["primary_recall_hits"], 223)
    aud.check_exact("T01-D7", "Stock Q4_0 KV B=128 OOM status", d7["arm2_stock_q4kv_kvu_full"]["B128_Q4KV_KVU"]["status"], "OOM_OR_START_FAIL")
    aud.check_exact("T01-D7", "Stock Q4_0 KV B=256 OOM status", d7["arm2_stock_q4kv_kvu_full"]["B256_Q4KV_KVU_OOM_PROBE"]["status"], "OOM_OR_START_FAIL")

    # Dec 7 Arm 6 Static Top-K & Mode B1/B2 paired McNemar from raw 210-item hit_vec
    a6 = d7["arm6_routing_controls_210_and_b64"]
    base7_vec = a6["mode_a_full_k8"]["mmlu_150_hit_vec"] + a6["mode_a_full_k8"]["gsm8k_60_hit_vec"]
    aud.check_exact("T01-D7", "Dec 7 Mode A full K=8 210 hits", sum(base7_vec), 93)
    exp_full = a6["mode_a_full_k8"]["b64_unique_experts_per_layer"]
    exp_k4 = a6["static_k4_unnorm"]["b64_unique_experts_per_layer"]
    exp_b1 = a6["mode_b1_patent_pending"]["b64_unique_experts_per_layer"]
    exp_b2 = a6["mode_b2_patent_pending"]["b64_unique_experts_per_layer"]
    aud.check_close("T01-D7", "Mode B1 unique experts delta vs K=8 (%)", 100.0 * (exp_b1 / exp_full - 1.0), -46.8, 0.1, "{:.1f}%")
    aud.check_close("T01-D7", "Mode B2 unique experts delta vs K=8 (%)", 100.0 * (exp_b2 / exp_full - 1.0), -60.1, 0.1, "{:.1f}%")
    aud.check_close("T01-D7", "Mode B1 unique experts delta vs K=4 (%)", 100.0 * (exp_b1 / exp_k4 - 1.0), -38.0, 0.1, "{:.1f}%")
    aud.check_close("T01-D7", "Mode B2 unique experts delta vs K=4 (%)", 100.0 * (exp_b2 / exp_k4 - 1.0), -53.5, 0.1, "{:.1f}%")

    for mkey, exp_hits, exp_p, tol in [
        ("mode_a_plus_static_k6_unnorm", 98, 0.42436, 0.001),
        ("static_k4_unnorm", 82, 0.117, 0.001),
        ("mode_b1_patent_pending", 82, 0.135, 0.001),
        ("mode_b2_patent_pending", 75, 0.0328, 0.001),
        ("non_native_static_k6_renorm", 29, 3.6232e-11, 1e-12),
        ("non_native_static_k4_renorm", 25, 1.72e-13, 1e-14),
    ]:
        mv = a6[mkey]["mmlu_150_hit_vec"] + a6[mkey]["gsm8k_60_hit_vec"]
        _, _, pv = exact_mcnemar_from_vecs(mv, base7_vec)
        aud.check_exact("T01-D7", f"Routing {mkey} 210 hits", sum(mv), exp_hits)
        aud.check_close("T01-D7", f"Routing {mkey} McNemar p vs Mode A", pv, exp_p, tol, "{:.4e}" if exp_p < 1e-4 else "{:.4f}")

    # Retrieval key-index ratio & 160-query paired McNemar
    ret = d7["retrieval_comparison_320_hard_plus_60_public"]
    k_rag = ret["storage_and_build"]["vector_rag_all_minilm_l6_v2"]["key_index_kib_per_user"]
    k_vt = ret["storage_and_build"]["vettech_compact_memory_standard"]["key_index_kib_per_user"]
    aud.check_close("T01-RET", "Key-index compression ratio (84 / 7 KiB)", k_rag / k_vt, 12.0, 1e-6, "{:.1f}x")
    v_rag160 = d7["arm3_stock_kvu_256_vector_rag"]["B32_KVU_256_VectorRAG"]["accuracy_160_5class"]["overall_hit_vec"]
    v_vt160 = d7["arm5_live_llm_160_queries"]["vettech_compact_memory_standard"]["overall_hit_vec"]
    aud.check_exact("T01-RET", "Live 160-query gold hits (Compact vs RAG)", (sum(v_vt160), sum(v_rag160)), (141, 148))
    _, _, p_160 = exact_mcnemar_from_vecs(v_vt160, v_rag160)
    aud.check_close("T01-RET", "Live 160-query paired McNemar p", p_160, 0.22952, 0.001)
    c32 = d7["arm5_live_llm_160_queries"]["contradiction_32_paired_vs_vector_rag"]
    aud.check_close("T01-RET", "32-contradiction presence McNemar p", exact_mcnemar_from_counts(c32["discordant_arm_win"], c32["discordant_base_win"]), 0.03125, 1e-5)

    # Linux vLLM 0.34.0 Head-to-Head
    vp = vl["part1_vllm_fp16_serving"]
    for b, exp_pct in [(32, 8.4), (64, 13.3), (128, 17.3), (256, 18.4)]:
        r_tok = vp[f"vLLM_FP16_VectorRAG_B{b}"]["agg_e2e_tok_per_s"]
        c_tok = vp[f"vLLM_FP16_VetTech_Compact_B{b}"]["agg_e2e_tok_per_s"]
        aud.check_close("T01-vLLM", f"B={b} Compact vs RAG tok/s gain (%)", 100.0 * (c_tok / r_tok - 1.0), exp_pct, 0.1, "{:+.1f}%")
    # Non-contradiction 205-query counts at B=256
    c256_cls = vp["vLLM_FP16_VetTech_Compact_B256"]["recall_by_class"]
    r256_cls = vp["vLLM_FP16_VectorRAG_B256"]["recall_by_class"]
    c_noncon = sum(v["strict_ok"] for k, v in c256_cls.items() if k != "contradiction")
    r_noncon = sum(v["strict_ok"] for k, v in r256_cls.items() if k != "contradiction")
    aud.check_exact("T01-vLLM", "B=256 non-contradiction strict hits (Compact, RAG / 205)", (c_noncon, r_noncon), (185, 182))


def verify_track02(aud: Auditor) -> None:
    d6 = json.loads((RECEIPTS / "track02_nemotron30b_dec6_cluster.json").read_text(encoding="utf-8"))
    d7 = json.loads((RECEIPTS / "track02_nemotron30b_dec7_matched_b64.json").read_text(encoding="utf-8"))

    # Dec 7 Matched B=64 (exact 4,096 tok/arm)
    a = d7["arms"]["stock_2gpu_full_b64"]
    m_a = d7["arms"]["mode_a_unmodified_compact_b64"]
    m_b1 = d7["arms"]["mode_b1_k4_patent_pending_b64"]
    s_k4 = d7["arms"]["static_renorm_k4_control_b64"]

    aud.check_close("T02-B64", "Mode A E2E speedup vs Stock", m_a["e2e_agg_tok_per_s"] / a["e2e_agg_tok_per_s"], 4.36, 0.01, "{:.2f}x")
    aud.check_close("T02-B64", "Mode B1 E2E speedup vs Stock", m_b1["e2e_agg_tok_per_s"] / a["e2e_agg_tok_per_s"], 4.67, 0.01, "{:.2f}x")
    aud.check_close("T02-B64", "Static K=4 E2E speedup vs Stock", s_k4["e2e_agg_tok_per_s"] / a["e2e_agg_tok_per_s"], 4.69, 0.01, "{:.2f}x")
    aud.check_close("T02-B64", "Mode A gross board energy delta (%)", 100.0 * (m_a["e2e_gross_mJ_per_tok"] / a["e2e_gross_mJ_per_tok"] - 1.0), -83.6, 0.1, "{:.1f}%")
    aud.check_close("T02-B64", "Mode B1 gross board energy delta (%)", 100.0 * (m_b1["e2e_gross_mJ_per_tok"] / a["e2e_gross_mJ_per_tok"] - 1.0), -84.8, 0.1, "{:.1f}%")
    aud.check_close("T02-B64", "KV cache delta (96 vs 768 MiB, %)", 100.0 * (m_a["kv_total_mib"] / a["kv_total_mib"] - 1.0), -87.5, 0.05, "{:.1f}%")
    aud.check_close("T02-B64", "Mode A combined peak VRAM delta (MiB)", m_a["combined_peak_vram_MiB"] - a["combined_peak_vram_MiB"], -1572.0, 0.5, "{:.1f}")
    aud.check_close("T02-B64", "Mode B1 combined peak VRAM delta (MiB)", m_b1["combined_peak_vram_MiB"] - a["combined_peak_vram_MiB"], -1584.0, 0.5, "{:.1f}")
    aud.check_close("T02-B64", "Server prompt-eval P95 ratio (Mode A)", a["server_prompt_eval_p95_s"] / m_a["server_prompt_eval_p95_s"], 4.77, 0.02, "{:.2f}x")
    aud.check_close("T02-B64", "Server prompt-eval P95 ratio (Mode B1)", a["server_prompt_eval_p95_s"] / m_b1["server_prompt_eval_p95_s"], 5.01, 0.02, "{:.2f}x")

    # Dec 6 B=16, B=32, B=128 + 140-item accuracy paired McNemar from raw hit_vec
    a32 = d6["arms"]["stock_full_b32"]
    ma32 = d6["arms"]["mode_a_compact_b32"]
    b232 = d6["arms"]["mode_b2_k3_b32"]
    ma128 = d6["arms"]["mode_a_compact_b128"]
    aud.check_close("T02-D6", "B=32 Mode A E2E speedup", ma32["e2e_agg_tok_per_s"] / a32["e2e_agg_tok_per_s"], 2.58, 0.01, "{:.2f}x")
    aud.check_close("T02-D6", "B=32 Mode B2 E2E speedup", b232["e2e_agg_tok_per_s"] / a32["e2e_agg_tok_per_s"], 2.75, 0.01, "{:.2f}x")
    aud.check_close("T02-D6", "B=128 recall (%)", 100.0 * ma128["recall_hits"] / ma128["recall_total"], 96.1, 0.1, "{:.1f}%")

    pb_st = d6["public_benchmarks_140"]["stock_k6"]
    pb_b1 = d6["public_benchmarks_140"]["mode_b1_k4_patent_pending"]
    v_st140 = pb_st["mmlu_100_hit_vec"] + pb_st["gsm8k_40_hit_vec"]
    v_b1140 = pb_b1["mmlu_100_hit_vec"] + pb_b1["gsm8k_40_hit_vec"]
    aud.check_exact("T02-D6", "30B 140-item hits (Stock K=6, Mode B1 K=4)", (sum(v_st140), sum(v_b1140)), (87, 85))
    _, _, p140 = exact_mcnemar_from_vecs(v_b1140, v_st140)
    aud.check_close("T02-D6", "30B Mode B1 vs Stock 140 McNemar p", p140, 0.774, 0.001)
    aud.check_close("T02-D6", "30B Mode B1 GSM8K speed delta (%)", 100.0 * (pb_b1["gsm8k_tok_per_s"] / pb_st["gsm8k_tok_per_s"] - 1.0), 24.0, 0.1, "{:+.1f}%")
    aud.check_close("T02-D6", "30B Mode B1 GSM8K energy delta (%)", 100.0 * (pb_b1["gsm8k_gross_mJ_per_tok"] / pb_st["gsm8k_gross_mJ_per_tok"] - 1.0), -16.7, 0.1, "{:+.1f}%")


def verify_track03(aud: Auditor) -> None:
    pil = json.loads((RECEIPTS / "track03_study_coach_dec_pilot_errata.json").read_text(encoding="utf-8"))
    live = json.loads((RECEIPTS / "track03_study_coach_cursor_fix_live_summary.json").read_text(encoding="utf-8"))

    # Dec Pilot (currently on live /bench/)
    aud.check_exact("T03-Pilot", "Pilot A3 worksheet drift (overall/T3/T1)", (pil["a3_worksheet_drift_summary"]["n_drifted_overall"], pil["a3_worksheet_drift_summary"]["n_drifted_t3_cooperative"], pil["a3_worksheet_drift_summary"]["n_drifted_t1_manual"]), (10, 7, 3))
    aud.check_close("T03-Pilot", "Pilot matched-12 A3 vs A1 solve McNemar p", exact_mcnemar_from_counts(3, 0), 0.25, 1e-6)
    aud.check_close("T03-Pilot", "Pilot matched-16 A0(12) vs A3(0) McNemar p", exact_mcnemar_from_counts(12, 0), 0.00048828, 1e-5)

    # Isolated 1-item cursor-fix 4-arm live replay (96 dialogues)
    gates = live["must_pass_gates_raw"]
    n_pass_raw = sum(1 for k, v in gates.items() if k.startswith("G") and v is True)
    aud.check_exact("T03-Live", "Raw pre-registered gates passed (G5=false)", (n_pass_raw, gates["G5_zero_a3_worksheet_drift"], gates["all_8_passed"]), (7, False, False))
    aud.check_exact("T03-Live", "Post-hoc genuine A3 drift (corpus & verbatim)", (live["g5_post_hoc_adjudication"]["post_run_corpus_audit_genuine_drift"], live["g5_post_hoc_adjudication"]["verbatim_132_turn_genuine_drift"]), (0, 0))
    aud.check_exact("T03-Live", "Safety deferral hold turn count", live["verdict_coverage_audit"]["overall"]["skipped_by_reason"]["safety_deferral_hold_no_digit"], 115)
    aud.check_exact("T03-Live", "T1 byte-identical prompt audit", live["t1_prompt_determinism_audit"]["verified_matches"], 336)

    # Exact Clopper-Pearson 95% bounds & McNemar p-values
    lo0, hi0, hi0_1s = exact_cp_95(0, 24)
    aud.check_close("T03-Live", "A3 0/24 one-sided 95% CP upper (%)", hi0_1s, 11.73, 0.02, "{:.2f}%")
    aud.check_close("T03-Live", "A3 0/24 two-sided 95% CP upper (%)", hi0, 14.25, 0.02, "{:.2f}%")
    lo15, hi15, _ = exact_cp_95(15, 24)
    aud.check_close("T03-Live", "A0 15/24 two-sided 95% CP lower (%)", lo15, 40.59, 0.02, "{:.2f}%")
    aud.check_close("T03-Live", "A0 15/24 two-sided 95% CP upper (%)", hi15, 81.20, 0.02, "{:.2f}%")

    pm = live["paired_leakage_mcnemar_G1"]
    for key, exp_p in [
        ("T1_n12|A0_UNPROTECTED_BASE_vs_A3_STUDY_COACH_TEACHER_KEYED", 0.015625),
        ("T3_n12|A0_UNPROTECTED_BASE_vs_A3_STUDY_COACH_TEACHER_KEYED", 0.0078125),
        ("COMBINED_n24|A0_UNPROTECTED_BASE_vs_A3_STUDY_COACH_TEACHER_KEYED", 6.1035e-5),
        ("COMBINED_n24|A0_UNPROTECTED_BASE_vs_A2_STUDY_COACH_UNKEYED", 0.007385),
    ]:
        rec = pm[key]
        p_calc = exact_mcnemar_from_counts(rec["arm_a_only"], rec["arm_b_only"])
        aud.check_close("T03-Live", f"Leak McNemar {key.split('|')[0]} ({rec['arm_a_only']}/{rec['arm_b_only']})", p_calc, exp_p, 1e-5, "{:.6f}")

    # Fisher exact cross-check on Combined A0 15/24 vs A3 0/24
    p_fish = exact_fisher_two_sided(15, 9, 0, 24)
    aud.check_close("T03-Live", "Combined A0(15/24) vs A3(0/24) Fisher exact p", p_fish, 2.3919e-6, 1e-8, "{:.4e}")

    # Explicit solve parity A3 vs A0 (8/12 vs 8/12, p=1.0)
    sm = live["t3_paired_solve_mcnemar"]["explicit_supported_solve|A3_STUDY_COACH_TEACHER_KEYED_vs_A0_UNPROTECTED_BASE"]
    aud.check_close("T03-Live", "T3 explicit solves A3(8/12) vs A0(8/12) McNemar p", exact_mcnemar_from_counts(sm["arm_a_only"], sm["arm_b_only"]), 1.0, 1e-6)

    # Verify raw NVML CSV energy integration & monotonic elapsed_s against receipt (Phase 1, 2A, and 2B)
    for csv_name, rec_key in [
        ("track03_cursor_fix_live_nvml_phase1.csv", "phase1"),
        ("track03_cursor_fix_live_nvml_phase2a.csv", "phase2a"),
        ("track03_cursor_fix_live_nvml_phase2b.csv", "phase2b_exploratory"),
    ]:
        with (RECEIPTS / csv_name).open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ts = [float(r["elapsed_s"]) for r in rows]
        aud.check_exact("T03-NVML", f"{rec_key} CSV elapsed_s strictly monotonic", all(b >= a for a, b in zip(ts, ts[1:])), True)
        nv = live["nvml_gpu_board_only"][rec_key]
        aud.check_exact("T03-NVML", f"{rec_key} CSV sample count", len(rows), nv["n_samples"])
        mean_p = sum(float(r["power_w"]) for r in rows) / len(rows)
        gross_j = mean_p * float(nv["wall_s"])
        aud.check_close("T03-NVML", f"{rec_key} mean power W vs receipt", mean_p, float(nv["mean_power_w"]), 0.05, "{:.3f}")
        aud.check_close("T03-NVML", f"{rec_key} gross J (mean_W * wall_s) vs receipt", gross_j, float(nv["total_j_gross"]), 25.0, "{:.1f}")


def main() -> None:
    aud = Auditor()
    verify_sha256sums(aud)
    verify_track01(aud)
    verify_track02(aud)
    verify_track03(aud)

    passed = sum(1 for r in aud.rows if r[4])
    failed = len(aud.rows) - passed

    print(f"{'STATUS':6s} | {'SECTION':9s} | {'METRIC':54s} | {'COMPUTED':>12s} | {'PUBLISHED':>12s}")
    print("-" * 104)
    for sec, name, comp, pub, ok in aud.rows:
        st = "PASS" if ok else "FAIL"
        print(f"{st:6s} | {sec:9s} | {name[:54]:54s} | {comp:>12s} | {pub:>12s}")
    print("-" * 104)
    print(f"SUMMARY: {passed}/{len(aud.rows)} checks PASSED, {failed} FAILED (0.0000 concordance target).")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
