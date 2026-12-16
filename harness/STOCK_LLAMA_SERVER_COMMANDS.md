# Reproducible Stock Baseline Server Commands

Every Stock baseline column reported on `vettechhomefront.com/bench/` runs on **unmodified public `llama-server` (llama.cpp)** or **unmodified public `vLLM 0.34.0`**. Any engineer with a 16 GB or 8 GB NVIDIA GPU can reproduce the Stock baseline numbers using the commands below together with `harness/run_stock_baselines.py`.

---

## 1. Track 01: Single-GPU `OLMoE-1B-7B-0924-Instruct` (`Q4_K_M`, 1x 16 GB GPU)

### 1A. Stock FP16 KV Full-Profile Baseline (`B=32`, 2,048 ctx/slot -> 65,536 total ctx)
```bash
llama-server -m OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -np 32 -c 65536 --host 127.0.0.1 --port 8080 --metrics
```
Run workload:
```bash
python harness/run_stock_baselines.py \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --mode full_profile --batch-size 32 --waves 2 --max-tokens 96 --ignore-eos --nvml-gpu 0
```
*Observed OOM boundary at `B=64` (16,384 MiB FP16 KV requested on 16,303 MiB card):*
```bash
llama-server -m OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -np 64 -c 131072 --host 127.0.0.1 --port 8080 --metrics
# Fails startup with cudaMalloc out of memory (16,384 MiB KV buffer)
```

### 1B. Stock `Q8_0` KV Full-Profile Baseline (`B=64`, 2,048 ctx/slot -> 131,072 total ctx)
```bash
llama-server -m OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -np 64 -c 131072 -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080 --metrics
```

### 1C. Stock Unified `Q4_0` KV Full-Profile Baseline (`-kvu -ctk q4_0 -ctv q4_0`)
```bash
# B=32 (fits: 2,304 MiB KV, 7,467 MiB peak)
llama-server -m OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -kvu -ctk q4_0 -ctv q4_0 -np 32 -c 65536 --host 127.0.0.1 --port 8080 --metrics

# B=64 (fits: 4,608 MiB KV, 10,347 MiB peak)
llama-server -m OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -kvu -ctk q4_0 -ctv q4_0 -np 64 -c 131072 --host 127.0.0.1 --port 8080 --metrics

# B=128 & B=256 (default batch settings at 2,048 ctx/slot -> OOM on 16 GB card)
llama-server -m OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -kvu -ctk q4_0 -ctv q4_0 -np 128 -c 262144 --host 127.0.0.1 --port 8080 --metrics
```

### 1D. Stock Unified KV (`-kvu`) on Short Prompts (`256` ctx/slot) and Standard Vector RAG
```bash
# B=32 (1,024 MiB KV, 5,661 MiB peak): -np 32 -c 8192
# B=64 (2,048 MiB KV, 6,693 MiB peak): -np 64 -c 16384
# B=256 (8,192 MiB KV, 12,887 MiB peak): -np 256 -c 65536
llama-server -m OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
  -ngl 99 -fa on -kvu -np 256 -c 65536 --host 127.0.0.1 --port 8080 --metrics
```
Run Standard Dense Vector RAG (`all-MiniLM-L6-v2` top-2 cosine retrieval):
```bash
python harness/run_stock_baselines.py \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --mode vector_rag --batch-size 64 --waves 3 --max-tokens 96 --ignore-eos --nvml-gpu 0
```
Run Same-Short-Prompt Control (`short_oracle`):
```bash
python harness/run_stock_baselines.py \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --mode short_oracle --batch-size 256 --waves 1 --max-tokens 96 --ignore-eos --nvml-gpu 0
```

---

## 2. Track 01: Unmodified Linux `vLLM 0.34.0` (`Qwen2.5-1.5B-Instruct` FP16, 1x 8 GB GPU)

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name qwen25-1.5b-fp16 \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --host 127.0.0.1 --port 8000
```
Drive `B=32`, `B=64`, `B=128`, or `B=256` with `full_profile`, `vector_rag`, or `short_oracle`:
```bash
python harness/run_stock_baselines.py \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model qwen25-1.5b-fp16 \
  --mode vector_rag --batch-size 256 --waves 1 --max-tokens 96 --ignore-eos --nvml-gpu 0
```

---

## 3. Track 02: Dual-GPU 30B `Nemotron-3-Nano-30B-A3B` (`IQ4_XS`, 2x 16 GB GPUs via RPC)

On secondary GPU host (RPC worker, tunnelled over SSH to local port `50052`):
```bash
rpc-server --host 127.0.0.1 --port 50052
```
On primary GPU host (Matched `B=64`, 64 tok/u, `enable_thinking=False`):
```bash
# Stock Full-Profile Baseline (2,048 ctx/slot -> 131,072 total ctx, 768 MiB unified KV)
llama-server -m Nemotron-3-Nano-30B-A3B-IQ4_XS.gguf \
  -ngl 99 -sm layer --rpc 127.0.0.1:50052 --tensor-split 0.50,0.50 \
  -c 131072 -np 64 -b 8192 -ub 2048 -fa on -kvu --cache-ram 0 \
  --host 127.0.0.1 --port 8080 --no-webui

# Compact-Prompt Mode A Control (unmodified llama-server, 256 ctx/slot -> 16,384 total ctx, 96 MiB unified KV)
llama-server -m Nemotron-3-Nano-30B-A3B-IQ4_XS.gguf \
  -ngl 99 -sm layer --rpc 127.0.0.1:50052 --tensor-split 0.50,0.50 \
  -c 16384 -np 64 -b 8192 -ub 2048 -fa on -kvu --cache-ram 0 \
  --host 127.0.0.1 --port 8080 --no-webui
```

Drive the matched `B=64` full-profile 30B baseline (64 tok/user, `enable_thinking=False`, `--timeout-s 1200` so slow ~604 s P95 full-profile prefill completes cleanly, metering both GPUs across the primary host and SSH RPC worker):
```bash
# Dual-host SSH RPC setup (local GPU 0 + remote RPC host GPU 0):
python harness/run_stock_baselines.py \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --mode full_profile --batch-size 64 --waves 1 --max-tokens 64 \
  --ignore-eos --disable-thinking --timeout-s 1200 \
  --nvml-gpu 0 --remote-nvml rpc-worker:0

# Single-host 2-GPU setup (local GPUs 0 and 1):
python harness/run_stock_baselines.py \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --mode full_profile --batch-size 64 --waves 1 --max-tokens 64 \
  --ignore-eos --disable-thinking --timeout-s 1200 \
  --nvml-gpus 0,1
```

---

## Metering Caveat

All energy figures on `vettechhomefront.com/bench/` are **hardware NVML GPU board power only**, excluding host CPU, RAM, motherboard, network switch, and AC PSU conversion losses. When reproducing on your own machine, measure GPU idle power before the run and use sustained windows of at least 10 seconds (`--waves >= 2` for fast batches).
