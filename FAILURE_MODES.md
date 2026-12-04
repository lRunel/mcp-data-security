# Failure Modes and Architectural Limitations

StructGuard achieves 0.9844 F1 (all 6 classes; 0.9775 structured 5-class) with 0.26% FPR at 8.45 ms p99 CPU latency on the 100-case adversarial MCP suite, while also exposing concrete generalization limits when tested on unseen MCP schemas. Below are the four verified failure modes observed in `eval/errors.jsonl` and `eval/ood_mcp_suite.json`, along with planned engineering mitigations.

## 1. Out-of-Distribution JSON Keys and Free-Text Tool Fields (`FALSE_NEGATIVE`)

### Empirical Observation (`eval/ood_mcp_suite.json`)
On 24 unseen MCP tool payloads (Stripe, Kubernetes, Postgres, GitHub, Sentry, Jira, Razorpay, AWS STS, PagerDuty, Cloudflare, Linear, Slack), StructDeBERTa keeps false positives at **0.84%** (vs. 17.65% for spaCy-backed Microsoft Presidio), but recall drops from 97.67% to **47.06%** (44.00% on the 5 structured classes). Missed entities cluster in two cases:
- **Unfamiliar generic key names:** Values like `sk_live_...` under `$.params.arguments.env_overrides[1].val`, `kavya.menon@shopgrid.in` under `$.params.arguments.receipt_recipient`, or `9880123456` under `$.params.arguments.responder.sms_number`.
- **Unseen prose wrappers:** Multi-entity markdown or breadcrumb strings under keys such as `$.params.arguments.comment_markdown` or `$.params.arguments.text`.

### Root Cause
With only 3,200 synthetic training payloads built from 8 template families, the model learns strong priors on seen path sub-tokens (`phone`, `card`, `pan`, `email`, `Authorization`). When a leaf key changes to a synonym unseen during training (`val`, `receipt_recipient`, `sms_number`), the hashed JSON path bucket shifts and suppresses recall even when lexical prefixes (`sk_live_`, `@`) are clear.

### Mitigation Path
- Expand training generator key-path diversity (random schema synonym sampling + key-dropout augmentation where 25% of training payloads replace leaf keys with generic names like `val`, `data`, `payload`, `text`).
- Add deterministic high-precision regex/checksum hints (`sk_live_`, `ghp_`, `xoxb-`, RFC 5322 email) as auxiliary binary features in Stage 1 alongside Shannon entropy so the classifier does not lose obvious token formats under unfamiliar keys.

## 2. Transport-Layer Encoding and Token-Split Obfuscation (`FALSE_NEGATIVE`)

### Empirical Traces (`eval/errors.jsonl`)
```json
{"type": "FALSE_NEGATIVE", "path": "$.params.arguments.blob_b64", "text": "c2tfbGl2ZV85OWE4YjdiNmM1ZDRlM2YyYTFhMGI5YzhlN2Q2", "predicted": "O", "actual": "API_KEY", "entropy": 4.77, "score": 0.0}
{"type": "FALSE_NEGATIVE", "path": "$.params.arguments.raw_comment", "text": "rohan [at] finserve [dot] in", "predicted": "O", "actual": "EMAIL", "entropy": 3.7804, "score": 0.0}
```

### Root Cause
1. **Base64 / Hex Payload Wrapping:** In `leak_048`, `c2tfbGl2ZV8...` decodes to a live `sk_live_...` API key. Although Stage 1 C++ computes elevated Shannon entropy (`4.77` bits/byte), Base64 removes the `sk_live_` prefix and puts the value under a generic key (`blob_b64`). Because training includes high-entropy safe digests (`sha256:...`, container hashes) under non-auth keys, the classifier predicts `O`.
2. **Adversarial De-Tokenization:** In `leak_049`, replacing `@` and `.` with spaced bracket tokens (`[at]`, `[dot]`) drops `special_char_ratio` and breaks email subword patterns.

### Mitigation Path
- Add a bounded `< 50 us` Base64/URL-decode lookahead in `cpp_scanner/scanner.cpp` for tokens with `length % 4 == 0`, `shannon_entropy > 4.3`, and valid Base64 characters, recursively scanning decoded UTF-8 text.
- Normalize obfuscated separators (`\s*\[\s*at\s*\]\s* -> @`) prior to subword tokenization on free-text fields.

## 3. Zero-Schema Minified / Single-Character JSON Keys (`FALSE_NEGATIVE`)

### Empirical Trace (`eval/errors.jsonl`)
```json
{"type": "FALSE_NEGATIVE", "path": "$.x.v", "text": "9845123987", "predicted": "O", "actual": "PHONE", "entropy": 2.9219, "score": 0.0}
```

### Root Cause
StructGuard separates a 10-digit phone number from a 10-digit `order_id` by combining Open Jev JSON path embeddings (`$.user.phone` vs. `$.metadata.order_id`) with token embeddings. When a caller minifies keys into single-letter identifiers (`$.x.v`) and strips formatting (`"9845123987"` instead of `"+91-98451-23987"`) without surrounding text, the 10-digit number is indistinguishable from a numeric `order_id` or timestamp (`entropy = 2.92`), so the model defaults to `O`.

### Mitigation Path
- Hash MCP `tools/list` JSON Schema `description` metadata (`inputSchema.properties.x.properties.v.description`) into `hash_json_path()` whenever key names have `< 2` characters.
- Add an optional `strict_untyped_numeric_mode=True` policy for high-sensitivity tenants where bare 10-digit `[6-9]\d{9}` values under unknown keys default to `PHONE` masking.

## 4. Synthetic Canaries Under Sensitive Paths (`FALSE_POSITIVE`) and Sequence Windowing

### Empirical Trace (`eval/errors.jsonl`)
```json
{"type": "FALSE_POSITIVE", "path": "$.params.headers.Authorization", "text": "sk_live_canary99Honeypot88", "predicted": "API_KEY", "actual": "O", "entropy": 4.0851, "score": 0.9995}
```

### Root Cause
1. **Offline Liveness Blindness:** Because StructGuard runs 100% offline without calling external token introspection endpoints, it relies on structural path (`$.params.headers.Authorization`), lexical prefix (`sk_live_`), and character statistics (`entropy = 4.09`). When a developer embeds a high-entropy canary token with a live prefix inside an auth header (`trap_050`), all three signals align (`score = 0.9995`).
2. **Packed Sequence Budget (`max_seq_len = 256`):** Packing non-skipped JSON fields into a single 256-token window keeps CPU latency under 7 ms on standard MCP payloads (`< 2 KB`), but oversized JSON payloads (such as 50 KB log arrays) truncate trailing fields unless chunked across batched windows.

### Mitigation Path
- Add deterministic pre-vault allowlist matching for organization-defined canary substrings (`canary`, `honeypot`, `EXAMPLE`) before emitting `DetectedEntity` spans.
- Split oversized `scanned_fields` lists into batched `(B, 256)` windows in `StructDeBERTaONNXEngine.scan_payload` to preserve recall across large payloads.
