#!/usr/bin/env python3
"""
score_56fact_responses.py - Deterministic 5-class recall and staleness scorer for
the VetTech 56-fact synthetic multi-user profile benchmark (harness/benchmark_56fact_prompts.json).

Works with:
  1. Saved JSONL replies (--responses-jsonl) containing {"uid": int, "q_class": str, "reply": str}
  2. Any live OpenAI-compatible /v1/chat/completions endpoint (--endpoint)
  3. Built-in unit self-test (--self-test) requiring zero GPU or network access

MIT License (applies strictly to this public benchmark harness script).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import urllib.request
from typing import Any


def val_pos_in_text(text_low: str, val: str) -> int:
    """Return earliest character index where val (or core prefix before parenthetical) appears, or -1."""
    v = val.lower().strip()
    pos = text_low.find(v)
    if pos >= 0:
        return pos
    v_core = re.sub(r"\s*\(.*?\)", "", v).strip()
    if len(v_core) >= 4:
        return text_low.find(v_core)
    return -1


def grade_query_reply(reply_text: str, q_obj: dict[str, Any]) -> dict[str, bool]:
    """
    Deterministic 5-class grading rule matching VetTech Track 01 benchmarks:
      - all_gold: every string in q_obj["gold_vals"] appears (case-insensitive substring or >=4-char core).
      - stale_mentioned: any string in q_obj["forbidden_vals"] (superseded revision) appears.
      - answer_correct: for contradictions, requires all_gold AND earliest gold appears before earliest forbidden;
        otherwise equals all_gold.
      - clean_no_stale: requires all_gold AND NOT stale_mentioned.
    """
    t = (reply_text or "").lower()
    gold_positions = [val_pos_in_text(t, g) for g in q_obj.get("gold_vals", [])]
    all_gold = len(gold_positions) > 0 and all(p >= 0 for p in gold_positions)
    forb_positions = [val_pos_in_text(t, fv) for fv in q_obj.get("forbidden_vals", [])]
    forb_present = [p for p in forb_positions if p >= 0]
    stale_mentioned = len(forb_present) > 0

    if q_obj.get("forbidden_vals"):
        answer_correct = bool(all_gold and (not stale_mentioned or min(gold_positions) < min(forb_present)))
        clean_no_stale = bool(all_gold and not stale_mentioned)
    else:
        answer_correct = bool(all_gold)
        clean_no_stale = bool(all_gold)

    return {
        "answer_correct": answer_correct,
        "clean_no_stale": clean_no_stale,
        "stale_mentioned": stale_mentioned,
        "all_gold": all_gold,
    }


def exact_clopper_pearson_95(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval via bisection on binomial tail."""
    if n <= 0:
        return (0.0, 1.0)

    def binom_cdf_upper(p: float, k_min: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(k_min, n + 1))

    def binom_cdf_lower(p: float, k_max: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(0, k_max + 1))

    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if binom_cdf_upper(mid, k) < 0.025:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (a + b)
            if binom_cdf_lower(mid, k) < 0.025:
                b = mid
            else:
                a = mid
        hi = 0.5 * (a + b)

    return (round(lo, 6), round(hi, 6))


def score_records(dataset: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    users_by_uid = {int(u["uid"]): u for u in dataset["users"]}
    by_class: dict[str, dict[str, int]] = {}
    total_n = 0
    total_correct = 0
    total_clean = 0
    total_stale = 0

    for rec in records:
        uid = int(rec["uid"])
        u = users_by_uid[uid]
        q_cls = str(rec.get("q_class") or u["primary_class"])
        q_obj = u["queries"][q_cls]
        g = grade_query_reply(str(rec.get("reply", "")), q_obj)

        slot = by_class.setdefault(q_cls, {"n": 0, "answer_correct": 0, "clean_no_stale": 0, "stale_mentioned": 0})
        slot["n"] += 1
        slot["answer_correct"] += int(g["answer_correct"])
        slot["clean_no_stale"] += int(g["clean_no_stale"])
        slot["stale_mentioned"] += int(g["stale_mentioned"])

        total_n += 1
        total_correct += int(g["answer_correct"])
        total_clean += int(g["clean_no_stale"])
        total_stale += int(g["stale_mentioned"])

    ci_lo, ci_hi = exact_clopper_pearson_95(total_correct, total_n)
    class_summary = {}
    for cls, s in sorted(by_class.items()):
        n_c = s["n"]
        class_summary[cls] = {
            **s,
            "acc": round(s["answer_correct"] / max(1, n_c), 4),
            "clean_acc": round(s["clean_no_stale"] / max(1, n_c), 4),
        }

    return {
        "n_scored": total_n,
        "answer_correct": total_correct,
        "answer_acc": round(total_correct / max(1, total_n), 4),
        "answer_acc_ci95": [ci_lo, ci_hi],
        "clean_no_stale": total_clean,
        "clean_acc": round(total_clean / max(1, total_n), 4),
        "stale_mentioned": total_stale,
        "by_class": class_summary,
    }


def query_openai_endpoint(endpoint: str, model: str, sys_msg: str, user_msg: str, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def run_self_test() -> None:
    q_exact = {"gold_vals": ["WY-AN-2325"], "forbidden_vals": []}
    assert grade_query_reply("The tag is WY-AN-2325.", q_exact)["answer_correct"] is True
    assert grade_query_reply("The tag is ZZ-00-0000.", q_exact)["answer_correct"] is False

    q_qual = {"gold_vals": ["Pinecrest MedDisp #501 (Annex B)"], "forbidden_vals": []}
    assert grade_query_reply("Assigned to Pinecrest MedDisp #501.", q_qual)["answer_correct"] is True

    q_contra = {"gold_vals": ["Gate-14"], "forbidden_vals": ["Gate-03"]}
    g_clean = grade_query_reply("The updated gate is Gate-14.", q_contra)
    assert g_clean["answer_correct"] is True and g_clean["clean_no_stale"] is True and g_clean["stale_mentioned"] is False

    g_both_new_first = grade_query_reply("Gate-14 (replacing Gate-03).", q_contra)
    assert g_both_new_first["answer_correct"] is True and g_both_new_first["clean_no_stale"] is False and g_both_new_first["stale_mentioned"] is True

    g_old_first = grade_query_reply("Previously Gate-03, now Gate-14.", q_contra)
    assert g_old_first["answer_correct"] is False and g_old_first["clean_no_stale"] is False and g_old_first["stale_mentioned"] is True

    lo, hi = exact_clopper_pearson_95(0, 24)
    assert abs(lo - 0.0) < 1e-6 and abs(hi - 0.142474) < 1e-4, (lo, hi)
    print("SELF_TEST_PASS: score_56fact_responses.py (6/6 checks)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score 56-fact synthetic profile responses.")
    ap.add_argument("--dataset", default=str(pathlib.Path(__file__).with_name("benchmark_56fact_prompts.json")))
    ap.add_argument("--responses-jsonl", help="Path to JSONL file with {uid, q_class, reply} rows.")
    ap.add_argument("--endpoint", help="Optional live OpenAI-compatible /v1/chat/completions URL.")
    ap.add_argument("--model", default="local-model", help="Model name passed to --endpoint.")
    ap.add_argument("--limit", type=int, default=32, help="Number of users to query when using --endpoint.")
    ap.add_argument("--all-5-classes", action="store_true", help="Query all 5 classes per user when using --endpoint.")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    dataset = json.loads(pathlib.Path(args.dataset).read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    if args.responses_jsonl:
        for line in pathlib.Path(args.responses_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    elif args.endpoint:
        classes = ("exact", "multifact", "paraphrase", "contradiction", "multiturn_t2")
        for u in dataset["users"][: args.limit]:
            run_classes = classes if args.all_5_classes else (u["primary_class"],)
            for cls in run_classes:
                q_obj = u["queries"][cls]
                if cls == "multiturn_t2" and "turn1_question" in q_obj and "turn1_gold" in q_obj:
                    user_msg = (
                        f"{u['profile_block']}\n\n"
                        f"Earlier Turn 1 Question: {q_obj['turn1_question']}\n"
                        f"Earlier Turn 1 Answer: {q_obj['turn1_gold']}.\n\n"
                        f"Question: {q_obj['question']}"
                    )
                else:
                    user_msg = f"{u['profile_block']}\n\nQuestion: {q_obj['question']}"
                reply = query_openai_endpoint(args.endpoint, args.model, u["sys_msg"], user_msg, args.max_tokens)
                records.append({"uid": u["uid"], "q_class": cls, "reply": reply})
    else:
        ap.error("Provide --responses-jsonl, --endpoint, or --self-test.")

    summary = score_records(dataset, records)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
