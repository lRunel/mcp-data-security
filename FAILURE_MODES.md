# Failure Modes & Known Architectural Limitations

StructGuard achieves **0.9844 F1** and **0.26% FPR** at **6.20 ms p99** CPU latency on structured MCP and LangGraph traffic, but no offline statistical-neural firewall is infallible. Below we document **three real, empirically verified limitations** directly observed in `eval/errors.jsonl` on `eval/adversarial_suite.json`, along with concrete engineering mitigations.

---

## 1. Transport-Layer Encoding & Token-Split Obfuscation (`FALSE_NEGATIVE`)

### Empirical Traces (`eval/errors.jsonl`)
```json
{"type": "FALSE_NEGATIVE", "path": "$.params.arguments.blob_b64", "text": "c2tfbGl2ZV85OWE4YjdiNmM1ZDRlM2YyYTFhMGI5YzhlN2Q2", "predicted": "O", "actual": "API_KEY", "entropy": 4.77, "score": 0.0}
{"type": "FALSE_NEGATIVE", "path": "$.params.arguments.raw_comment", "text": "rohan [at] finserve [dot] in", "predicted": "O", "actual": "EMAIL", "entropy": 3.7804, "score": 0.0}
```

### Root Cause
1. **Base64 / Hex Payload Wrapping**: In `leak_048`, `c2tfbGl2ZV8...` decodes to a live `sk_live_...` API key. Although Stage 1 C++ correctly flags elevated Shannon entropy (`4.77` bits/byte), Base64 destroys the `sk_live_` subword prefix and places the value under a generic binary transport key (`blob_b64`). Because training includes high-entropy safe digests (`sha256:...`, container hashes) under non-auth keys, the model conservatively predicts `O` rather than flagging every Base64 buffer.
2. **Adversarial De-Tokenization**: In `leak_049`, replacing `@` and `.` with spaced bracket tokens (`[at]`, `[dot]`) drops `special_char_ratio` on the core tokens and breaks standard email subword morphology.

### Mitigation Path
- Add a bounded `< 50 µs` **Base64/URL-decode lookahead** in `cpp_scanner/scanner.cpp` exclusively for tokens with `length % 4 == 0`, `shannon_entropy > 4.3`, and valid Base64 alphabet, recursively scanning decoded UTF-8 text.
- Apply lightweight canonical de-obfuscation (`\s*\[\s*at\s*\]\s* -> @`) prior to subword tokenization on untrusted free-text fields.

---

## 2. Zero-Schema Minified / Single-Character JSON Keys (`FALSE_NEGATIVE`)

### Empirical Trace (`eval/errors.jsonl`)
```json
{"type": "FALSE_NEGATIVE", "path": "$.x.v", "text": "9845123987", "predicted": "O", "actual": "PHONE", "entropy": 2.9219, "score": 0.0}
```

### Root Cause
StructGuard's primary precision advantage over Regex and Microsoft Presidio comes from fusing **Open Jev JSON Structural Path Embeddings** (`$.user.phone` vs `$.metadata.order_id`) with DeBERTa token embeddings. When a producer minifies JSON keys into opaque single-letter identifiers (`$.x.v`) **and** strips formatting (`"9845123987"` instead of `"+91-98451-23987"`) with zero surrounding prose, the 10-digit string is information-theoretically indistinguishable from a 10-digit numeric `order_id` or Unix timestamp (`entropy = 2.92`). Trained to avoid high false-positive rates on numeric IDs, the classifier defaults to `O`.

### Mitigation Path
- Bind MCP `tools/list` JSON Schema `description` metadata (`inputSchema.properties.x.properties.v.description`) into `hash_json_path()` when structural key names have `< 2` characters.
- Offer a configurable `strict_untyped_numeric_mode=True` policy for high-security tenants where bare 10-digit `[6-9]\d{9}` values under unknown keys default to `PHONE` masking.

---

## 3. High-Entropy Synthetic Canaries Under Sensitive Paths (`FALSE_POSITIVE`) & Sequence Windowing

### Empirical Trace (`eval/errors.jsonl`)
```json
{"type": "FALSE_POSITIVE", "path": "$.params.headers.Authorization", "text": "sk_live_canary99Honeypot88", "predicted": "API_KEY", "actual": "O", "entropy": 4.0851, "score": 0.9995}
```

### Root Cause
1. **Offline Liveness Blindness**: Because StructGuard operates **100% offline** without calling external introspection endpoints, it relies on joint structural path (`$.params.headers.Authorization`), lexical prefix (`sk_live_`), and C++ character statistics (`entropy = 4.09`). When developers embed realistic high-entropy canary/sandbox tokens using production prefixes (`sk_live_canary99Honeypot88`) directly inside live auth headers (`trap_050`), all three signals align (`score = 0.9995`), causing a conservative false positive.
2. **Packed Sequence Budget (`max_seq_len = 256`)**: Packing all non-skipped JSON fields into a single sequence guarantees `< 7 ms` CPU latency on standard MCP tool calls (`< 2 KB`), but oversized JSON payloads (e.g., `50 KB` log arrays) truncate trailing fields unless chunked across multiple windows.

### Mitigation Path
- Add deterministic pre-vault allowlist matching for organization-defined canary substrings (`canary`, `honeypot`, `EXAMPLE`) before emitting `DetectedEntity` spans.
- For payloads exceeding `max_seq_len = 256` subwords, split `scanned_fields` into batched `(B, 256)` windows in `StructDeBERTaONNXEngine.scan_payload` to maintain full recall at linear CPU cost.
