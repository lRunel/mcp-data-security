# StructGuard: Offline PII and Secret Firewall for AI Agent Tool Traffic

Sub-10ms structural PII and secret interception for MCP and LangGraph tool calls.

Agent runtimes (Model Context Protocol `tools/call` and `resources/read`, LangGraph tool nodes) pass nested JSON payloads that mix sensitive values (PANs, Aadhaar numbers, Luhn-valid payment cards, `sk_live_` keys, customer PII) with look-alike operational identifiers (10-digit `order_id` values, 16-digit `snowflake_id` values, Git SHA-256 digests, Unix timestamps). Structure-blind scanners such as regex engines and Microsoft Presidio flag 35% to 44% of safe structured fields as false positives and cannot block cross-tool prompt-injection exfiltration. StructGuard runs offline on CPU with 4.08 ms median latency (8.45 ms p99) and 272.2 MB peak RAM.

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
│ STAGE 2: Customized DeBERTa-v3 (60.95 MB INT8 ONNX, 4.08 ms) │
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
│ Session-Isolated TTL    │     │ 100 Adversarial + 24 OOD     │
│ HashMap + Sink-Aware    │     │ Logs every FP/FN trace to    │
│ Unmask / Exfil Blocker  │     │ eval/errors.jsonl            │
└─────────────────────────┘     └──────────────────────────────┘
```

### Key Architectural Details

1. **Unicode-Exact Zero-Copy C++17 Scanner (`cpp_scanner/`):** Standard DOM parsers discard raw character offsets and shift indices on UTF-8 multi-byte codepoints (`₹`) or JSON escapes (`\n`). Our C++17 scanner tracks byte and Unicode codepoint cursors simultaneously in `11.7 µs`, preserving exact splice coordinates for Stage 3 while computing token-level Shannon entropy before subword fragmentation.
2. **Customized DeBERTa-v3 with JSON Path Embeddings (`model/`):** Built on `microsoft/deberta-v3-xsmall`, normalized JSON paths (`$.customer.billing.card` vs. `$.metadata.order_id`) are hashed via deterministic 32-bit FNV-1a across 8 hierarchical and sub-key slots into a learned `nn.Embedding(4096, 384)` added to DeBERTa token embeddings. Training pairs each JSON payload with a recursively key-permuted twin under a Symmetric KL Consistency Loss, achieving 100.0% prediction invariance to dictionary key ordering.
3. **Stride-Pruned INT8 ONNX Runtime (`model/export_onnx.py`):** Full 12-layer disentangled relative attention runs at 18.1 ms p50 / 30.1 ms p99 on CPU. Stride-pruning pretrained `microsoft/deberta-v3-xsmall` layers `[0, 3, 7, 11]` prior to fine-tuning plus `QUInt8` dynamic quantization (`MatMul` + `Gather`) compresses weights 3.64x (`221.8 MB -> 60.95 MB`) with 100.0% FP32 token agreement (`f1_delta = 0.0000`), while a Rust `tokenizers` shim avoids loading `libtorch` at runtime (272.2 MB Peak RSS).
4. **Destination-Aware Reversible Vault (`vault/`, `adapters/`):** Detected spans are replaced right-to-left with session-scoped placeholders (`<PERSON_1>`, `<API_KEY_1>`) under a 300s monotonic TTL. Unmasking succeeds, including LLM-mutated casing or brackets such as `<person_1>'s` or `[api-key-1]`, only when `sink="trusted_user"`. Outbound tool calls (`sink="external_tool"`, such as Slack, webhooks, or email) referencing vaulted placeholders are blocked and logged as `CROSS_TOOL_EXFILTRATION`.

## 2. Adversarial and OOD Benchmark Results

Evaluated offline on an Intel Core i5-11400H CPU (`CUDA_VISIBLE_DEVICES=""`, isolated subprocess Linux `VmHWM` peak RSS). Microsoft Presidio runs with `spaCy` `en_core_web_sm` NER for `PERSON` plus unmodified built-in recognizers (`CreditCardRecognizer`, `EmailRecognizer`, `PhoneRecognizer`, `UsSsnRecognizer`, `InPanRecognizer`, `InAadhaarRecognizer`, `score_threshold=0.4`) and standard API key regexes.

### A. 100-Case Adversarial MCP Suite (`eval/adversarial_suite.json`, 50 Leaks + 50 Traps)

**All 6 Classes (`PERSON`, `CARD`, `PHONE`, `EMAIL`, `GOV_ID`, `API_KEY`):**

| Engine | Precision | Recall | F1 Score | False Positive Rate (%) | p50 (ms) | p95 (ms) | p99 (ms) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regex Baseline** | 0.3927 | 0.9225 | **0.5509** | 44.01% | 0.07 | 0.12 | 0.13 | 32.1 |
| **Microsoft Presidio** | 0.4475 | 0.8915 | **0.5959** | 35.16% | 12.97 | 22.53 | 23.28 | 971.9 |
| **StructDeBERTa (INT8 ONNX)** | 0.9921 | 0.9767 | **0.9844** | 0.26% | 4.08 | 7.58 | 8.45 | 272.2 |

On the 5 structured classes alone (`CARD`, `PHONE`, `EMAIL`, `GOV_ID`, `API_KEY`), `StructDeBERTa` scores **0.9775 F1 / 0.26% FPR** vs. **0.5621 F1 / 33.85% FPR** for Presidio and **0.5072 F1 / 44.01% FPR** for Regex.

### B. 24-Case Unseen OOD MCP Tool Suite (`eval/ood_mcp_suite.json`, 12 Leaks + 12 Traps)

Tested against real-world MCP schemas unseen during training (Stripe, Kubernetes, Postgres, GitHub, Sentry, Jira, Razorpay, AWS STS, PagerDuty, Cloudflare, Linear, Slack):

| Engine (All 6 Classes) | Precision | Recall | F1 Score | False Positive Rate (%) | p50 (ms) | p99 (ms) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regex Baseline** | 0.3902 | 0.9412 | **0.5517** | 38.66% | 0.09 | 0.15 | 31.8 |
| **Microsoft Presidio** | 0.5510 | 0.7941 | **0.6506** | 17.65% | 16.20 | 28.98 | 974.2 |
| **StructDeBERTa (INT8 ONNX)** | 0.6957 | 0.4706 | **0.5614** | 0.84% | 3.89 | 7.93 | 272.1 |

On unseen schemas, StructDeBERTa holds false positives down to **0.84%** (compared with 17.65% for Presidio and 38.66% for Regex), while recall drops to **47.06%** (`44.00%` on structured 5-class) under unfamiliar keys (`env_overrides[*].val`, `receipt_recipient`, `comment_markdown`). See [FAILURE_MODES.md](FAILURE_MODES.md) for the exact OOD error analysis and planned hybrid pre-seeding fix.

## 3. Reproducible Quickstart

```bash
# 1. Build Stage 1 C++17 pybind11 extension
python cpp_scanner/setup.py build_ext --inplace

# 2. Train StructDeBERTa (3,200 synthetic payloads + key-shuffle KL) & export INT8 ONNX
python -m model.train --num-samples 3200 --epochs 3 --batch-size 16
python -m model.export_onnx --parity-samples 120

# 3. Run 100% offline end-to-end tests & adversarial + OOD benchmarks
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -v tests/test_pipeline.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m eval.benchmark

# 4. Air-gapped Docker execution (network_mode: "none")
docker compose up --build
```
