#!/usr/bin/env python3
"""
run_stock_baselines.py - Public reproducible benchmark client for Stock llama-server and vLLM.

Drives any running OpenAI-compatible /v1/chat/completions endpoint against the 256 synthetic
56-fact multi-user profiles in harness/benchmark_56fact_prompts.json across three public modes:
  1. full_profile : Sends the full ~1,405-token 56-fact dossier per user (reproducing Stock FP16 / Q8_0 / Q4_0 KV).
  2. vector_rag   : Standard top-2 dense cosine retrieval using public sentence-transformers/all-MiniLM-L6-v2
                    (reproducing the Standard Vector RAG baseline).
  3. short_oracle : Sends only the target card(s) to isolate serving-engine behavior on short (~100-tok) prompts.

Measures concurrent E2E throughput, per-request TTFT / latency P50/P95, optional NVML GPU board power
(via measure_nvml_power.py), and 5-class recall + staleness (via score_56fact_responses.py).

MIT License (applies strictly to this public benchmark harness script).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import statistics
import sys
import time
import urllib.request
from typing import Any

_HARNESS_DIR = str(pathlib.Path(__file__).resolve().parent)
if _HARNESS_DIR not in sys.path:
    sys.path.insert(0, _HARNESS_DIR)

from measure_nvml_power import MultiGpuPowerSampler
from score_56fact_responses import score_records


def _iter_user_queries(users: list[dict[str, Any]], all_5_classes: bool) -> list[tuple[dict[str, Any], str, dict[str, Any]]]:
    classes = ("exact", "multifact", "paraphrase", "contradiction", "multiturn_t2")
    out: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    if all_5_classes:
        for cls in classes:
            for u in users:
                out.append((u, cls, u["queries"][cls]))
    else:
        for u in users:
            cls = u["primary_class"]
            out.append((u, cls, u["queries"][cls]))
    return out


def _format_full_profile_msg(u: dict[str, Any], cls: str, q_obj: dict[str, Any]) -> str:
    if cls == "multiturn_t2" and "turn1_question" in q_obj and "turn1_gold" in q_obj:
        return (
            f"{u['profile_block']}\n\n"
            f"Earlier Turn 1 Question: {q_obj['turn1_question']}\n"
            f"Earlier Turn 1 Answer: {q_obj['turn1_gold']}.\n\n"
            f"Question: {q_obj['question']}"
        )
    return f"{u['profile_block']}\n\nQuestion: {q_obj['question']}"


def build_vector_rag_prompts(
    users: list[dict[str, Any]],
    all_5_classes: bool = False,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> list[tuple[dict[str, Any], str, str]]:
    """Build standard top-2 cosine Vector RAG prompts without revision metadata (reproducing public RAG baseline)."""
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "vector_rag mode requires `pip install sentence-transformers numpy`. "
            "Use --mode full_profile or --mode short_oracle for zero-dependency runs."
        ) from exc

    enc = SentenceTransformer(model_name, device="cpu")
    card_embs: dict[int, Any] = {}
    for u in users:
        card_texts = [c["text"] for c in u["cards"]]
        card_embs[int(u["uid"])] = (card_texts, enc.encode(card_texts, normalize_embeddings=True, show_progress_bar=False))

    prompts: list[tuple[dict[str, Any], str, str]] = []
    for u, cls, q_obj in _iter_user_queries(users, all_5_classes):
        q_txt = q_obj["question"]
        card_texts, c_emb = card_embs[int(u["uid"])]
        q_emb = enc.encode([q_txt], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = np.dot(c_emb, q_emb)
        top2 = [int(i) for i in np.argsort(-scores)[:2]]
        ctx = "\n".join(f"- {card_texts[i]}" for i in top2)
        user_msg = f"Dossier Facts:\n{ctx}\n\nQuestion: {q_txt}"
        prompts.append((u, cls, user_msg))
    return prompts


def build_prompts(
    users: list[dict[str, Any]],
    mode: str,
    rag_model: str,
    all_5_classes: bool = False,
) -> list[tuple[dict[str, Any], str, str]]:
    if mode == "vector_rag":
        return build_vector_rag_prompts(users, all_5_classes=all_5_classes, model_name=rag_model)
    out: list[tuple[dict[str, Any], str, str]] = []
    for u, cls, q_obj in _iter_user_queries(users, all_5_classes):
        q_txt = q_obj["question"]
        if mode == "full_profile":
            user_msg = _format_full_profile_msg(u, cls, q_obj)
        elif mode == "short_oracle":
            pos = q_obj.get("target_positions", [])
            chosen = [u["cards"][i]["text"] for i in pos if 0 <= i < len(u["cards"])]
            ctx = "\n".join(f"- {t}" for t in chosen)
            user_msg = f"Dossier Facts:\n{ctx}\n\nQuestion: {q_txt}"
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out.append((u, cls, user_msg))
    return out


def build_payload(
    model: str,
    sys_msg: str,
    user_msg: str,
    max_tokens: int,
    ignore_eos: bool,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def send_one(
    endpoint: str,
    model: str,
    sys_msg: str,
    user_msg: str,
    max_tokens: int,
    ignore_eos: bool,
    timeout_s: float = 1200.0,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    payload = build_payload(
        model=model,
        sys_msg=sys_msg,
        user_msg=user_msg,
        max_tokens=max_tokens,
        ignore_eos=ignore_eos,
        disable_thinking=disable_thinking,
    )

    t0 = time.perf_counter()
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    content = str(body["choices"][0]["message"]["content"])
    usage = body.get("usage", {})
    comp_toks = int(usage.get("completion_tokens") or max_tokens)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    return {
        "reply": content,
        "latency_ms": round(dt_ms, 2),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
    }


def parse_nvml_targets(nvml_gpu: int, nvml_gpus: str, remote_nvml: list[str]) -> tuple[list[int], list[str]]:
    """Resolve local GPU indices and remote SSH GPU targets without duplicates."""
    local_indices: list[int] = []
    if nvml_gpus.strip():
        for raw in nvml_gpus.split(","):
            tok = raw.strip()
            if tok:
                idx = int(tok)
                if idx < 0:
                    raise ValueError(f"Local GPU index must be >= 0: {idx}")
                if idx not in local_indices:
                    local_indices.append(idx)
    if nvml_gpu >= 0 and nvml_gpu not in local_indices:
        local_indices.insert(0, int(nvml_gpu))

    remotes: list[str] = []
    for item in remote_nvml:
        for raw in item.split(","):
            tok = raw.strip()
            if tok and tok not in remotes:
                remotes.append(tok)
    return local_indices, remotes


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run reproducible Stock baselines against an OpenAI-compatible server.")
    ap.add_argument("--endpoint", default="", help="e.g. http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="local-model")
    ap.add_argument("--mode", choices=["full_profile", "vector_rag", "short_oracle"], default="full_profile")
    ap.add_argument("--batch-size", type=int, default=32, help="Concurrent users in batch (32, 64, 128, or 256)")
    ap.add_argument("--all-5-classes", action="store_true", help="Evaluate all 5 query classes per user (e.g. 32x5 = 160 queries)")
    ap.add_argument("--waves", type=int, default=1, help="Number of back-to-back waves (use >=2 for >=10 s NVML windows)")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--ignore-eos", action="store_true", help="Force exact max-tokens generation length for throughput/energy parity")
    ap.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking=false (used in Track 02 Nemotron-3-Nano-30B runs)",
    )
    ap.add_argument(
        "--timeout-s",
        type=float,
        default=1200.0,
        help="Per-request HTTP response timeout in seconds (default 1200.0 so slow B=64 30B ~604 s P95 prompts do not time out)",
    )
    ap.add_argument("--dataset", default=str(pathlib.Path(__file__).with_name("benchmark_56fact_prompts.json")))
    ap.add_argument("--rag-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--nvml-gpu", type=int, default=-1, help="Single local GPU index to meter via NVML (-1 disables)")
    ap.add_argument("--nvml-gpus", type=str, default="", help="Comma-separated local GPU indices to meter via NVML (e.g. 0,1)")
    ap.add_argument(
        "--remote-nvml",
        action="append",
        default=[],
        help="Remote SSH GPU target(s) as SSH_HOST[:GPU_IDX] (repeatable or comma-separated, e.g. --remote-nvml rpc-worker:0)",
    )
    ap.add_argument(
        "--remote-nvml-interval-ms",
        type=int,
        default=250,
        help="Polling interval in ms for remote SSH nvidia-smi streams (default 250)",
    )
    ap.add_argument("--idle-w", type=float, default=0.0, help="Pre-measured combined GPU board idle Watts for net energy")
    ap.add_argument("--out-json", type=pathlib.Path, help="Optional output JSON receipt path")
    ap.add_argument("--nvml-csv", type=pathlib.Path, help="Optional raw NVML CSV output path (per-GPU suffixes added for multi-GPU)")
    ap.add_argument("--self-test", action="store_true", help="Run offline CLI, timeout, payload, and multi-GPU target unit tests")
    return ap


def run_self_test() -> None:
    ap = build_arg_parser()
    # Default timeout comfortably covers Track 02 B=64 30B ~604 s P95 full-profile prompt processing
    a_def = ap.parse_args(["--endpoint", "http://127.0.0.1:8080/v1/chat/completions"])
    assert a_def.timeout_s == 1200.0, f"Unexpected default timeout_s={a_def.timeout_s}"
    # Dual-host RPC CLI invocation (local GPU 0 + remote RPC host GPU 0 + custom timeout + disable-thinking)
    a_dual = ap.parse_args(
        [
            "--endpoint",
            "http://127.0.0.1:8080/v1/chat/completions",
            "--batch-size",
            "64",
            "--max-tokens",
            "64",
            "--ignore-eos",
            "--disable-thinking",
            "--timeout-s",
            "1800",
            "--nvml-gpu",
            "0",
            "--remote-nvml",
            "rpc-worker:0",
        ]
    )
    assert a_dual.timeout_s == 1800.0
    assert a_dual.disable_thinking is True
    loc, rem = parse_nvml_targets(a_dual.nvml_gpu, a_dual.nvml_gpus, a_dual.remote_nvml)
    assert loc == [0] and rem == ["rpc-worker:0"]
    # Local 2-GPU invocation
    a_loc2 = ap.parse_args(["--endpoint", "http://127.0.0.1:8080/v1/chat/completions", "--nvml-gpus", "0,1"])
    loc2, rem2 = parse_nvml_targets(a_loc2.nvml_gpu, a_loc2.nvml_gpus, a_loc2.remote_nvml)
    assert loc2 == [0, 1] and rem2 == []
    # Payload check with disable_thinking and ignore_eos
    pl = build_payload("nemotron-30b", "sys", "usr", max_tokens=64, ignore_eos=True, disable_thinking=True)
    assert pl["ignore_eos"] is True
    assert pl["chat_template_kwargs"] == {"enable_thinking": False}
    print("SELF_TEST_PASS: run_stock_baselines.py (timeout_s, disable_thinking, local + remote multi-GPU CLI verified)")


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.endpoint:
        ap.error("--endpoint is required unless --self-test is specified.")
    if args.timeout_s <= 0:
        ap.error("--timeout-s must be > 0.")

    dataset = json.loads(pathlib.Path(args.dataset).read_text(encoding="utf-8"))
    users = dataset["users"][: args.batch_size]
    prompts = build_prompts(users, args.mode, args.rag_model, all_5_classes=args.all_5_classes)

    local_gpus, remote_specs = parse_nvml_targets(args.nvml_gpu, args.nvml_gpus, args.remote_nvml)
    sampler = (
        MultiGpuPowerSampler(
            local_gpu_indices=local_gpus,
            remote_specs=remote_specs,
            remote_interval_ms=args.remote_nvml_interval_ms,
        )
        if (local_gpus or remote_specs)
        else None
    )
    latencies: list[float] = []
    scored_records: list[dict[str, Any]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    if sampler is not None:
        sampler.start()
    t0 = time.perf_counter()
    wall_s = 1e-6
    try:
        for w_idx in range(args.waves):
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.batch_size) as ex:
                futs = [
                    (
                        u,
                        cls,
                        ex.submit(
                            send_one,
                            args.endpoint,
                            args.model,
                            u["sys_msg"],
                            umsg,
                            args.max_tokens,
                            args.ignore_eos,
                            args.timeout_s,
                            args.disable_thinking,
                        ),
                    )
                    for (u, cls, umsg) in prompts
                ]
                for u, cls, fut in futs:
                    res = fut.result()
                    latencies.append(res["latency_ms"])
                    total_prompt_tokens += res["prompt_tokens"]
                    total_completion_tokens += res["completion_tokens"]
                    if w_idx == 0:
                        scored_records.append({"uid": u["uid"], "q_class": cls, "reply": res["reply"]})
        wall_s = max(1e-6, time.perf_counter() - t0)
        if sampler is not None:
            sampler.stop()
    finally:
        if sampler is not None:
            if args.nvml_csv:
                sampler.write_csvs(args.nvml_csv)
            sampler.close()

    recall = score_records(dataset, scored_records)
    report: dict[str, Any] = {
        "mode": args.mode,
        "endpoint": args.endpoint,
        "model": args.model,
        "batch_size": args.batch_size,
        "waves": args.waves,
        "max_tokens": args.max_tokens,
        "ignore_eos": bool(args.ignore_eos),
        "disable_thinking": bool(args.disable_thinking),
        "timeout_s": float(args.timeout_s),
        "nvml_targets": sampler.target_labels if sampler is not None else [],
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "agg_e2e_tok_per_s": round(total_completion_tokens / wall_s, 2),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "p50": pct(latencies, 50),
            "p95": pct(latencies, 95),
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "recall_wave1": recall,
    }
    if sampler is not None:
        nvml_summary = sampler.summarize(total_tokens=total_completion_tokens, idle_w=args.idle_w, wall_s=wall_s)
        if nvml_summary is not None:
            report["nvml_gpu_board_only"] = nvml_summary

    txt = json.dumps(report, indent=2, allow_nan=False)
    print(txt)
    if args.out_json:
        args.out_json.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
