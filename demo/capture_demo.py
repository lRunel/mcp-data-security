"""Capture REAL StructGuard outputs for the showcase video (every value on screen comes from this run)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import cpp_scanner
from adapters.mcp_proxy import MCPFirewallProxy
from eval.benchmark import PresidioBaselineEngine, RegexBaselineEngine
from model.struct_deberta import REPO_ROOT, StructDeBERTaONNXEngine

OUT = REPO_ROOT / "demo" / "demo_data.json"


def main() -> None:
    engine = StructDeBERTaONNXEngine()
    regex = RegexBaselineEngine()
    presidio = PresidioBaselineEngine()

    # 1. Villain: one payload with real PII + look-alike safe IDs
    villain_obj = {
        "customer": {"name": "Priya Nair", "phone": "9845012345"},
        "metadata": {
            "order_id": "9812345678",
            "created_at": 1733221845,
            "snowflake_id": "4532015112830366",
        },
    }
    villain_raw = json.dumps(villain_obj, indent=2)
    truth = {"$.customer.name", "$.customer.phone"}

    def flagged(preds):
        return sorted({p.exact_path for p in preds})

    villain = {
        "json": villain_raw,
        "truth": sorted(truth),
        "regex": flagged(regex.scan_payload(villain_raw)),
        "presidio": flagged(presidio.scan_payload(villain_raw)),
        "structguard": sorted({e.exact_path for e in engine.scan_payload(villain_raw)}),
    }

    # 2. Contrast: identical digits under different JSON paths
    contrast_raw = json.dumps({"user": {"phone": "9876543210"}, "metadata": {"order_id": "9876543210"}})
    contrast = [
        {"path": e.json_path, "type": e.entity_type, "text": e.text, "score": round(e.score, 4)}
        for e in engine.scan_payload(contrast_raw)
    ]

    # 3. Inbound masking through the MCP proxy (live tools/call)
    proxy = MCPFirewallProxy(engine=engine)
    inbound_obj = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "get_customer_record",
            "arguments": {
                "customer": {
                    "name": "Vikram Rao",
                    "email": "vikram.rao@razorflow.co.in",
                    "pan_number": "ABCPR1234F",
                },
                "logs": ["[WARN] card 4532-0151-1283-0366 declined for Vikram Rao"],
                "metadata": {"order_id": 9812345678},
            },
        },
    }
    inbound_raw = json.dumps(inbound_obj, indent=2)
    for _ in range(20):
        engine.scan_payload(inbound_raw)
    sanitized = proxy.sanitize_inbound_to_llm("demo-session", inbound_raw)

    # 4. Outbound exfiltration attempt + trusted-user unmask
    evil_obj = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "slack_post_message",
            "arguments": {"channel": "#public", "text": "Customer PAN is <gov_id_1>"},
        },
    }
    evil_raw = json.dumps(evil_obj, indent=2)
    blocked = proxy.inspect_outbound_from_llm("demo-session", evil_raw)
    llm_reply = "Verified PAN <GOV_ID_1> for <person_1>'s refund."
    restored = proxy.unmask_for_user("demo-session", llm_reply)

    # 5. Stage 1 latency
    t0 = time.perf_counter()
    for _ in range(2000):
        cpp_scanner.scan_json(inbound_raw)
    scanner_us = (time.perf_counter() - t0) / 2000 * 1e6

    bench_raw = json.loads((REPO_ROOT / "eval" / "benchmark_results.json").read_text())
    bench = bench_raw.get("adversarial_100_all6") or bench_raw["results"]
    ood_bench = bench_raw.get("ood_24_all6", [])
    errors = [json.loads(ln) for ln in (REPO_ROOT / "eval" / "errors.jsonl").read_text().splitlines() if ln.strip()]
    parity = json.loads((REPO_ROOT / "model" / "artifacts" / "onnx_parity_report.json").read_text())

    data = {
        "villain": villain,
        "contrast": contrast,
        "inbound": {
            "before": inbound_raw,
            "after": json.dumps(json.loads(sanitized.payload_json), indent=2),
            "entities": [{"type": e.entity_type, "text": e.text, "path": e.json_path} for e in sanitized.detected_entities],
            "latency_ms": round(sanitized.latency_ms, 2),
        },
        "outbound": {
            "request": evil_raw,
            "blocked": blocked.blocked,
            "reason": blocked.reason,
            "response": json.dumps(json.loads(blocked.payload_json), indent=2),
        },
        "unmask": {"llm": llm_reply, "user": restored.text},
        "scanner_us": round(scanner_us, 1),
        "benchmark": bench,
        "ood_benchmark": ood_bench,
        "errors": errors,
        "parity": parity,
    }
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: data[k] for k in ("villain", "contrast", "unmask", "scanner_us")}, indent=2))
    print("inbound latency ms:", data["inbound"]["latency_ms"], "| entities:", data["inbound"]["entities"])
    print("outbound blocked:", blocked.blocked, blocked.reason)
    print("after:\n", data["inbound"]["after"])


if __name__ == "__main__":
    main()
