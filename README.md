# vettech-bench-verify

Public verification harness, reproducible Stock baseline runners, and scrubbed raw hardware telemetry receipts for the engineering benchmarks published at [vettechhomefront.com/bench/](https://vettechhomefront.com/bench/).

## What This Repository Verifies

This repository lets any engineer audit every published ratio, throughput figure, VRAM delta, NVML GPU board-power reading, recall score, and exact statistical test (`McNemar`, `Fisher`, `Clopper-Pearson`) from raw receipts in one command, and independently reproduce every **Stock baseline column** (`llama-server` FP16 KV, `Q8_0` KV, unified `Q4_0` KV `-kvu`, Standard Dense Vector RAG `all-MiniLM-L6-v2`, and unmodified Linux `vLLM 0.34.0`) on their own GPU:

1. **Track 01 (Single-GPU Multi-User Serving & Retrieval, `OLMoE-1B-7B-0924-Instruct` on 1x 16 GB GPU + `vLLM 0.34.0` on 1x 8 GB GPU):**
   - Dec 6 full-profile vs compact-prompt sitting (`B=32/64`, `MMLU-150`, `GSM8K-60`, `WikiText-2` perplexity).
   - Dec 7 controlled baselines (`B=256` synthetic 56-fact profiles, Stock unified `Q4_0` KV OOM boundary at `B=128/256`, identical short-prompt Stock `-kvu` control, Standard Dense Vector RAG vs Compact Memory, static top-k routing controls, and unmodified Linux `vLLM 0.34.0` `Qwen2.5-1.5B-Instruct` FP16 head-to-head).
2. **Track 02 (Dual-GPU 30B Cluster, `NVIDIA Nemotron-3-Nano-30B-A3B` `IQ4_XS`, 2x 16 GB Consumer GPUs over SSH-Tunnelled RPC):**
   - Dec 6 cluster scaling (`B=16/32/128`, `MMLU-100`, `GSM8K-40`, `enable_thinking=False`).
   - Dec 7 matched-length `B=64` shootout (`4,096` decode tokens/arm, identical `-kvu -b 8192 -ub 2048`, including the Static `K=4` control that matched or beat Mode B1).
3. **Track 03 (Classroom Study Coach Adversarial & Cooperative Tutoring Verification):**
   - Dec 2026 simulated-LLM-student pilot errata currently displayed on `/bench/`. (Note: the September 2026 CPU USB-stick ledger counts such as `0 of 21,840` on `/bench/` predate the December 2026 NVML receipts archived here.)
   - Dec 2026 isolated 1-item cursor-fix 4-arm live replay (`96` paired dialogues, `24` GSM8K items x `4` arms, `0/24` correct-answer leaks vs `15/24` base `p = 6.10e-5`, `8/12 vs 8/12` explicit solve parity, raw `7/8` gate status with `G5` `2/24` lexical FP and `0/24` post-hoc genuine drift disclosed, Phase 2A degenerate judge disclosed as `UNMEASURED`, Phase 2B clearly marked post-hoc exploratory, and raw per-sample NVML CSVs).

## Quickstart: Verify All Published Numbers in 1 Second (CPU Only)

Requires only Python 3.10+ (zero third-party packages needed for verification):

```bash
python verify_bench_numbers.py
python tests/test_pack_hygiene.py
```

`verify_bench_numbers.py` validates every checksum in `receipts/SHA256SUMS.txt` and recomputes every headline metric and statistical test directly from the scrubbed JSON receipts and NVML CSVs.

## Reproduce the Stock Baselines on Your Own GPU

1. Start an unmodified Stock `llama-server` or `vLLM` instance using the exact flags in [harness/STOCK_LLAMA_SERVER_COMMANDS.md](harness/STOCK_LLAMA_SERVER_COMMANDS.md).
2. Run the 56-fact multi-user profile workload (`harness/benchmark_56fact_prompts.json`):
   ```bash
   # Single-GPU Track 01 example:
   python harness/run_stock_baselines.py \
     --endpoint http://127.0.0.1:8080/v1/chat/completions \
     --mode full_profile --batch-size 32 --waves 2 --max-tokens 96 --ignore-eos --nvml-gpu 0

   # Dual-GPU Track 02 30B example (1,200 s timeout for ~604 s P95 prompts + dual-host NVML metering):
   python harness/run_stock_baselines.py \
     --endpoint http://127.0.0.1:8080/v1/chat/completions \
     --mode full_profile --batch-size 64 --waves 1 --max-tokens 64 \
     --ignore-eos --disable-thinking --timeout-s 1200 \
     --nvml-gpu 0 --remote-nvml rpc-worker:0
   ```
   (For two GPUs on the same host, use `--nvml-gpus 0,1` instead of `--nvml-gpu 0 --remote-nvml ...`.)
3. Score any saved JSONL replies offline with zero GPU required:
   ```bash
   python harness/score_56fact_responses.py --responses-jsonl replies.jsonl
   ```

## Scope Rails, Honest Tradeoffs, and Proprietary Boundary

- **Single-Run Internal Engineering Benchmarks:** One run per configuration unless stated otherwise; no run-to-run variance was measured; results are scoped strictly to the tested models, hardware, public benchmark slices, and 56-fact synthetic dossiers.
- **NVML GPU Board Power Only (Not AC Wall Meter):** All energy figures (`mJ/tok`, `kWh / 1M tok`, `$/1M tok` at `$0.15/kWh`) measure NVIDIA GPU board power via NVML only and exclude host CPU, RAM, motherboard, network, and PSU losses. For Track 03 Study Coach replay, CPU energy of the CPU-bound coach arms (`A2`/`A3`) was not measured.
- **Open Harness vs Private Proprietary Runtimes:** This repository opens 100% of the public benchmark prompts, deterministic scorers, Stock baseline commands, NVML integration code, scrubbed hardware receipts, and arithmetic verifiers. Proprietary VetTech Homefront compact-retrieval engines, expert-routing runtimes (`Mode B1/B2`, patent pending), and Classroom Study Coach runtime internals are held private and are not included in this repository.
- **License Scope:** The MIT License in [LICENSE](LICENSE) applies strictly to the public benchmark harness, verification scripts, and documentation files in this repository. It grants no license or rights to proprietary VetTech Homefront runtimes or patent-pending methods.

## Repository Layout

```text
vettech-bench-verify/
  README.md
  LICENSE
  verify_bench_numbers.py
  harness/
    benchmark_56fact_prompts.json
    score_56fact_responses.py
    run_stock_baselines.py
    measure_nvml_power.py
    STOCK_LLAMA_SERVER_COMMANDS.md
  receipts/
    SHA256SUMS.txt
    track01_olmoe7b_dec6_full_vs_compact.json
    track01_olmoe7b_dec7_controlled_b256.json
    track01_vllm_0340_8gb_headtohead.json
    track01_nvml_energy_summary.csv
    track02_nemotron30b_dec6_cluster.json
    track02_nemotron30b_dec7_matched_b64.json
    track02_nvml_energy_summary.csv
    track03_study_coach_dec_pilot_errata.json
    track03_study_coach_cursor_fix_live_summary.json
    track03_cursor_fix_live_nvml_phase1.csv
    track03_cursor_fix_live_nvml_phase2a.csv
    track03_cursor_fix_live_nvml_phase2b.csv
  tests/
    test_pack_hygiene.py
```

Contact: `ron@vettechhomefront.com` | Public benchmark ledger: `https://vettechhomefront.com/bench/`
