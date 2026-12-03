# StructGuard: Real-Time Offline AI Data Firewall & Reversible PII Vault

**Research & Systems Engineering Note — Sub-10ms Structural PII/Secret Interception for MCP & LangGraph**

Modern agentic runtimes (Model Context Protocol `tools/call` & `resources/read`, LangGraph tool nodes) exchange deeply nested JSON payloads mixing true secrets (PANs, Aadhaar numbers, Luhn-valid payment cards, `sk_live_` keys, customer PII) with structurally similar operational identifiers (10-digit `order_id`s, 16-digit `snowflake_id`s, Git SHA-256 digests, Unix timestamps). Structure-blind scanners such as regex engines and Microsoft Presidio suffer `33%–44%` false-positive rates on structured tool traffic while offering no defense against cross-tool prompt-injection exfiltration. **StructGuard** solves both problems **100% offline on local CPU** with **3.55 ms median / 6.20 ms p99 tail latency** and **272 MB peak RAM**.

---

## 1. Three-Stage System Architecture

```text
Incoming MCP JSON-RPC / LangGraph Payload
         │
         ▼
┌──────────────────────────────────────────────────────────────┐
│ STAGE 1: C++17 Fast-Path Scanner (0.0117 ms avg, pybind11)   │
│ • Single-pass RFC 8259 parser with exact Unicode char spans  │
│ • Drops safe primitives (null, bool, <5-digit safe-key ints) │
│ • Extracts 4D per-token stats:                               │
│   [shannon_entropy, digit_ratio, upper_ratio, special_ratio] │
└──────────────────────────────┬───────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ STAGE 2: Customized DeBERTa-v3 (60.95 MB INT8 ONNX, 3.55 ms) │
│ • Base: microsoft/deberta-v3-xsmall (Meta Prompt Guard family)│
│ • Input Fusion: Token Embed (384) + Open Jev JSON Path (384) │
│ • Head Fusion: Concat [Hidden (384) + LayerNorm(4D C++)]     │
│ • Output: Linear(388 -> 13 BIO) + Exact Viterbi CRF Decoder  │
└──────────────────────────────┬───────────────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
┌─────────────────────────┐     ┌──────────────────────────────┐
│ STAGE 3A: LIVE VAULT    │     │ STAGE 3B: ADVERSARIAL EVAL   │
│ Session-Isolated TTL    │     │ 100 Hard Leaks & Traps       │
│ HashMap + Sink-Aware    │     │ Logs every FP/FN trace to    │
│ Unmask / Exfil Blocker  │     │ eval/errors.jsonl            │
└─────────────────────────┘     └──────────────────────────────┘
```

### Key Architectural Contributions
1. **Unicode-Exact Zero-Copy C++17 Scanner (`cpp_scanner/`)**: Standard DOM parsers discard raw character offsets and shift indices on UTF-8 multi-byte codepoints (`₹`) or JSON escapes (`\n`). Our custom C++17 scanner tracks byte and Unicode codepoint cursors simultaneously in `11.7 µs`, preserving exact splice coordinates for Stage 3 while computing token-level Shannon entropy before subword fragmentation.
2. **Customized DeBERTa-v3 with Open Jev JSON Embeddings (`model/`)**: Built on `microsoft/deberta-v3-xsmall`—the same disentangled-attention DeBERTa-v3 encoder family Meta chose for **Llama Prompt Guard**—and customized for structured JSON payloads. Normalized JSON paths (`$.customer.billing.card` vs `$.metadata.order_id`) are hashed via deterministic 32-bit FNV-1a across 8 hierarchical + sub-key slots (inspired by Open Jev) into a learned `nn.Embedding(4096, 384)` added directly to DeBERTa token embeddings. Training pairs every JSON payload with a recursively key-permuted twin under a **Symmetric KL Consistency Loss**, achieving `100.0%` prediction invariance to dictionary key ordering.
3. **Stride-Pruned INT8 ONNX + Zero-PyTorch Runtime (`model/export_onnx.py`)**: Full 12-layer disentangled relative attention incurs `18.1 ms p50 / 30.1 ms p99` CPU latency. Stride-pruning pretrained `microsoft/deberta-v3-xsmall` layers `[0, 3, 7, 11]` prior to fine-tuning + `QUInt8` dynamic quantization (`MatMul` + `Gather`) compresses weights `3.64x` (`221.8 MB -> 60.95 MB`) with `100.0%` FP32 token agreement (`f1_delta = 0.0000`), while a pure-Rust `tokenizers` shim avoids loading `libtorch` at runtime (`272.0 MB` Peak RSS).
4. **Destination-Aware Reversible Vault (`vault/`, `adapters/`)**: Detected spans are replaced right-to-left with session-scoped placeholders (`<PERSON_1>`, `<API_KEY_1>`) under a 300s monotonic TTL. Unmasking succeeds—resolving LLM mutations like `<person_1>'s` or `[api-key-1]`—strictly when `sink="trusted_user"`. Any outbound tool call (`sink="external_tool"`, e.g., Slack, webhooks, email) referencing vaulted placeholders is blocked and logged as `CROSS_TOOL_EXFILTRATION`.

---

## 2. Adversarial Benchmark Results

Evaluated offline on Intel Core i5-11400H CPU (`CUDA_VISIBLE_DEVICES=""`, isolated subprocess Linux `VmHWM` peak RSS) across `eval/adversarial_suite.json` (50 nested/log leaks + 50 false-positive traps):

| Engine | Precision | Recall | F1 Score | False Positive Rate (%) | p50 (ms) | p95 (ms) | p99 (ms) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regex Baseline** | 0.3927 | 0.9225 | **0.5509** | 44.01% | 0.07 | 0.12 | 0.13 | 32.0 |
| **Microsoft Presidio** | 0.3814 | 0.9225 | **0.5397** | 33.85% | 0.92 | 1.53 | 1.62 | 924.1 |
| **Customized DeBERTa-v3 (`StructDeBERTa`, INT8 ONNX)** | 0.9921 | 0.9767 | **0.9844** | 0.26% | 3.55 | 5.89 | 6.20 | 272.0 |

See `FAILURE_MODES.md` and `eval/errors.jsonl` for an honest analysis of the 4 residual errors (3 OOD false negatives, 1 canary false positive).

---

## 3. Reproducible Quickstart

```bash
# 1. Build Stage 1 C++17 pybind11 extension
python cpp_scanner/setup.py build_ext --inplace

# 2. Train StructDeBERTa (3,200 synthetic payloads + key-shuffle KL) & export INT8 ONNX
python -m model.train --num-samples 3200 --epochs 3 --batch-size 16
python -m model.export_onnx --parity-samples 120

# 3. Run 100% offline end-to-end tests & adversarial benchmark
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -v tests/test_pipeline.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m eval.benchmark

# 4. Air-gapped Docker execution (`network_mode: "none"`)
docker compose up --build
```
