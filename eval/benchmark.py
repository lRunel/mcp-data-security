"""Benchmark comparing Regex Baseline vs Microsoft Presidio vs StructDeBERTa (INT8 ONNX)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import psutil

import cpp_scanner
from eval.error_logger import ErrorTraceLogger
from model.struct_deberta import REPO_ROOT, StructDeBERTaONNXEngine

SUITE_PATH = REPO_ROOT / "eval" / "adversarial_suite.json"
OOD_SUITE_PATH = REPO_ROOT / "eval" / "ood_mcp_suite.json"
ERRORS_PATH = REPO_ROOT / "eval" / "errors.jsonl"
RESULTS_JSON_PATH = REPO_ROOT / "eval" / "benchmark_results.json"

STRUCTURED_ENTITIES: Set[str] = {"CARD", "PHONE", "EMAIL", "GOV_ID", "API_KEY"}


@dataclass(frozen=True)
class PredSpan:
    exact_path: str
    json_path: str
    entity_type: str
    text: str
    score: float = 1.0


# ---------------------------------------------------------------------------
# Engine 1: Regex Baseline
# ---------------------------------------------------------------------------


class RegexBaselineEngine:
    """Classical compiled regex PII/secret scanner operating over flattened JSON string/number fields."""

    def __init__(self) -> None:
        self.patterns: List[Tuple[str, re.Pattern[str]]] = [
            ("API_KEY", re.compile(r"\b(?:sk_live_[A-Za-z0-9_]{14,}|sk_test_[A-Za-z0-9_]{14,}|rk_live_[A-Za-z0-9_]{14,}|ghp_[A-Za-z0-9_]{18,}|AKIA_?[A-Z0-9]{14,16}|xoxb[\-_][0-9]{6,}[\-_][A-Za-z0-9_]{14,}|[0-9a-f]{32,40})\b")),
            ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
            ("CARD", re.compile(r"\b(?:\d{4}[\s\-]?){3}\d{4}\b")),
            ("GOV_ID", re.compile(r"\b(?:[A-Z]{5}\d{4}[A-Z]|\d{3}-\d{2}-\d{4}|[2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4})\b")),
            ("PHONE", re.compile(r"(?:\+\d{1,2}[\s\-]?)?(?:\(\d{3}\)\s*\d{3}[\s\-]\d{4}|\b[6-9]\d{9}\b|\b\d{3}[\s\-]\d{3}[\s\-]\d{4}\b|\b\d{5}[\s\-]\d{5}\b)")),
            ("PERSON", re.compile(r"\b[A-Z][a-z]{2,15}\s+(?:[A-Z]\.\s+)?[A-Z][a-z]{2,15}\b")),
        ]

    def scan_payload(self, raw_json: str) -> List[PredSpan]:
        fields = cpp_scanner.scan_json(raw_json)
        preds: List[PredSpan] = []
        for f in fields:
            if f.fast_skip or not f.value:
                continue
            if f.json_path in ("$.jsonrpc", "$.method"):
                continue
            occupied: List[Tuple[int, int]] = []
            for ent_type, pat in self.patterns:
                for m in pat.finditer(f.value):
                    s, e = m.span()
                    if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                        continue
                    occupied.append((s, e))
                    preds.append(
                        PredSpan(
                            exact_path=f.exact_path,
                            json_path=f.json_path,
                            entity_type=ent_type,
                            text=m.group(0).strip(),
                            score=0.85,
                        )
                    )
        return preds


# ---------------------------------------------------------------------------
# Engine 2: Microsoft Presidio (`presidio_analyzer.AnalyzerEngine`)
# ---------------------------------------------------------------------------


class _LightweightOfflineNlpEngine:
    """Minimal offline NlpEngine adapter for Microsoft Presidio when spaCy Cython wheels are absent."""

    _STOPWORDS = frozenset(
        {"the", "and", "for", "with", "from", "this", "that", "after", "into", "on", "in", "at", "to", "by"}
    )

    def __init__(self) -> None:
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def is_loaded(self) -> bool:
        return self._loaded

    def get_supported_entities(self) -> List[str]:
        return []

    def get_supported_languages(self) -> List[str]:
        return ["en"]

    def is_stopword(self, word: str, language: str = "en") -> bool:
        return word.lower() in self._STOPWORDS

    def is_punct(self, word: str, language: str = "en") -> bool:
        return all(not c.isalnum() for c in word) if word else False

    def process_text(self, text: str, language: str = "en") -> Any:
        from presidio_analyzer.nlp_engine import NlpArtifacts

        tokens_indices = [m.start() for m in re.finditer(r"\S+", text)]
        lemmas = [m.group(0).lower() for m in re.finditer(r"\S+", text)]
        return NlpArtifacts(
            entities=[],
            tokens=None,
            tokens_indices=tokens_indices,
            lemmas=lemmas,
            nlp_engine=self,
            language=language,
        )

    def process_batch(self, texts: Sequence[str], language: str = "en", **kwargs: Any) -> Any:
        for t in texts:
            yield t, self.process_text(t, language=language)


class PresidioBaselineEngine:
    """Microsoft Presidio AnalyzerEngine configured with built-in Indian + Global PII recognizers."""

    _PRESIDIO_TO_STRUCT = {
        "CREDIT_CARD": "CARD",
        "PHONE_NUMBER": "PHONE",
        "EMAIL_ADDRESS": "EMAIL",
        "US_SSN": "GOV_ID",
        "IN_PAN": "GOV_ID",
        "IN_AADHAAR": "GOV_ID",
        "API_KEY": "API_KEY",
        "PERSON": "PERSON",
    }

    def __init__(self) -> None:
        import spacy.util
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngine, SpacyNlpEngine
        from presidio_analyzer.predefined_recognizers import (
            CreditCardRecognizer,
            EmailRecognizer,
            InAadhaarRecognizer,
            InPanRecognizer,
            PhoneRecognizer,
            SpacyRecognizer,
            UsSsnRecognizer,
        )

        # Prefer a real spaCy NER model when installed; otherwise fall back to an
        # offline NlpEngine without injecting a synthetic PERSON regex.
        spacy_model: str | None = None
        for candidate in ("en_core_web_lg", "en_core_web_md", "en_core_web_sm"):
            if spacy.util.is_package(candidate):
                spacy_model = candidate
                break

        registry = RecognizerRegistry()
        registry.add_recognizer(CreditCardRecognizer())
        registry.add_recognizer(EmailRecognizer())
        registry.add_recognizer(PhoneRecognizer(supported_regions=("IN", "US", "GB")))
        registry.add_recognizer(UsSsnRecognizer())
        registry.add_recognizer(InPanRecognizer())
        registry.add_recognizer(InAadhaarRecognizer())

        if spacy_model is not None:
            nlp_engine: Any = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": spacy_model}])
            nlp_engine.load()
            registry.add_recognizer(SpacyRecognizer(supported_entities=["PERSON"], ner_strength=0.85))
            self.has_person_ner = True
        else:
            class OfflinePresidioNlp(_LightweightOfflineNlpEngine, NlpEngine):
                pass

            nlp_engine = OfflinePresidioNlp()
            self.has_person_ner = False

        api_key_rec = PatternRecognizer(
            supported_entity="API_KEY",
            patterns=[
                Pattern("stripe_or_openai", r"\b(?:sk_live_|sk_test_|rk_live_|sk-proj-)[A-Za-z0-9_\-]{14,}\b", 0.9),
                Pattern("github_pat", r"\bghp_[A-Za-z0-9_]{18,}\b", 0.9),
                Pattern("aws_akia", r"\bAKIA_?[A-Z0-9]{14,16}\b", 0.9),
                Pattern("slack_xoxb", r"\bxoxb[\-_][0-9]{6,}[\-_][A-Za-z0-9_]{14,}\b", 0.9),
            ],
        )
        registry.add_recognizer(api_key_rec)

        self.analyzer = AnalyzerEngine(
            registry=registry,
            nlp_engine=nlp_engine,
            supported_languages=["en"],
        )
        self.target_entities = [
            k for k, v in self._PRESIDIO_TO_STRUCT.items()
            if self.has_person_ner or v != "PERSON"
        ]

    def scan_payload(self, raw_json: str) -> List[PredSpan]:
        fields = cpp_scanner.scan_json(raw_json)
        preds: List[PredSpan] = []
        for f in fields:
            if f.fast_skip or not f.value:
                continue
            if f.json_path in ("$.jsonrpc", "$.method"):
                continue
            results = self.analyzer.analyze(
                text=f.value,
                language="en",
                entities=self.target_entities,
                score_threshold=0.4,
            )
            # Deduplicate overlapping Presidio spans by highest score / length
            results_sorted = sorted(
                results,
                key=lambda r: (r.start, -(r.end - r.start), -r.score),
            )
            occupied: List[Tuple[int, int]] = []
            for r in results_sorted:
                if any(not (r.end <= os_ or r.start >= oe_) for os_, oe_ in occupied):
                    continue
                occupied.append((r.start, r.end))
                mapped_type = self._PRESIDIO_TO_STRUCT.get(r.entity_type)
                if mapped_type:
                    preds.append(
                        PredSpan(
                            exact_path=f.exact_path,
                            json_path=f.json_path,
                            entity_type=mapped_type,
                            text=f.value[r.start : r.end].strip(),
                            score=float(r.score),
                        )
                    )
        return preds


# ---------------------------------------------------------------------------
# Engine 3: StructDeBERTa (INT8 ONNX)
# ---------------------------------------------------------------------------


class StructDeBERTaBenchmarkAdapter:
    def __init__(self) -> None:
        self.engine = StructDeBERTaONNXEngine()

    def scan_payload(self, raw_json: str) -> List[PredSpan]:
        ents = self.engine.scan_payload(raw_json)
        return [
            PredSpan(
                exact_path=e.exact_path,
                json_path=e.json_path,
                entity_type=e.entity_type,
                text=e.text.strip(),
                score=e.score,
            )
            for e in ents
        ]


# ---------------------------------------------------------------------------
# Evaluation Logic & Isolated RAM Profiler
# ---------------------------------------------------------------------------


def _normalize_span_text(t: str) -> str:
    return t.strip()


def evaluate_engine(
    engine_key: str,
    suite: List[Dict[str, Any]],
    log_errors: bool = False,
    allowed_entities: Set[str] | None = None,
) -> Dict[str, Any]:
    if engine_key == "regex":
        engine: Any = RegexBaselineEngine()
        display_name = "Regex Baseline"
        has_person_ner = True
    elif engine_key == "presidio":
        engine = PresidioBaselineEngine()
        has_person_ner = engine.has_person_ner
        display_name = "Microsoft Presidio" if has_person_ner else "Microsoft Presidio (Structured)"
    elif engine_key == "struct_deberta":
        engine = StructDeBERTaBenchmarkAdapter()
        display_name = "StructDeBERTa (INT8 ONNX)"
        has_person_ner = True
    else:
        raise ValueError(f"Unknown engine_key: {engine_key}")

    raw_payloads = [json.dumps(case["payload"], ensure_ascii=False) for case in suite]

    # Warmup passes
    for raw in raw_payloads[:10]:
        engine.scan_payload(raw)

    tp = 0
    fp = 0
    fn = 0
    safe_fields_total = 0
    safe_fields_flagged = 0
    trap_cases_total = 0
    trap_cases_flagged = 0

    err_logger = ErrorTraceLogger(ERRORS_PATH) if log_errors else None
    latencies_ms: List[float] = []

    # Run 3 timed passes over the payload suite for stable p50/p95/p99
    all_preds_first_pass: List[List[PredSpan]] = []
    for pass_idx in range(3):
        for idx, raw in enumerate(raw_payloads):
            t0 = time.perf_counter()
            preds = engine.scan_payload(raw)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if pass_idx == 0:
                all_preds_first_pass.append(preds)

    for case, raw, raw_preds in zip(suite, raw_payloads, all_preds_first_pass):
        gt_items = [
            g for g in case["ground_truth"]
            if allowed_entities is None or g["entity_type"] in allowed_entities
        ]
        preds = [
            p for p in raw_preds
            if allowed_entities is None or p.entity_type in allowed_entities
        ]
        gt_set: Set[Tuple[str, str, str]] = {
            (g["exact_path"], g["entity_type"], _normalize_span_text(g["text"]))
            for g in gt_items
        }
        pred_map: Dict[Tuple[str, str, str], PredSpan] = {
            (p.exact_path, p.entity_type, _normalize_span_text(p.text)): p
            for p in preds
        }
        pred_set = set(pred_map.keys())

        # Count non-PII candidate fields for field-level False Positive Rate (FPR = FP / (FP + TN))
        scanned = cpp_scanner.scan_json(raw)
        all_gt_paths = {g["exact_path"] for g in case["ground_truth"]}
        pred_paths = {p.exact_path for p in preds}
        for f in scanned:
            if f.fast_skip or f.json_path in ("$.jsonrpc", "$.method"):
                continue
            if f.exact_path not in all_gt_paths:
                safe_fields_total += 1
                if f.exact_path in pred_paths:
                    safe_fields_flagged += 1

        if not case["ground_truth"]:
            trap_cases_total += 1
            if preds:
                trap_cases_flagged += 1

        matched = gt_set & pred_set
        tp += len(matched)
        false_pos = pred_set - gt_set
        false_neg = gt_set - pred_set
        fp += len(false_pos)
        fn += len(false_neg)

        if err_logger is not None:
            # Map exact_path -> normalized json_path for clean error reporting
            norm_path_lookup = {f.exact_path: f.json_path for f in scanned}
            for g in gt_items:
                norm_path_lookup[g["exact_path"]] = g["path"]

            for exact_p, p_type, p_text in sorted(false_pos):
                pspan = pred_map[(exact_p, p_type, p_text)]
                # Check if there was a ground-truth entity on the same path with different label/span
                actual_lbl = "O"
                for g in gt_items:
                    if g["exact_path"] == exact_p and (
                        g["text"] in p_text or p_text in g["text"]
                    ):
                        actual_lbl = g["entity_type"]
                        break
                err_logger.log_false_positive(
                    path=norm_path_lookup.get(exact_p, pspan.json_path),
                    text=p_text,
                    predicted=p_type,
                    actual=actual_lbl,
                    score=pspan.score,
                )

            for exact_p, g_type, g_text in sorted(false_neg):
                pred_lbl = "O"
                pred_score = 0.0
                for p in preds:
                    if p.exact_path == exact_p and (
                        p.text in g_text or g_text in p.text
                    ):
                        pred_lbl = p.entity_type
                        pred_score = p.score
                        break
                err_logger.log_false_negative(
                    path=norm_path_lookup.get(exact_p, exact_p),
                    text=g_text,
                    actual=g_type,
                    predicted=pred_lbl,
                    score=pred_score,
                )

    if err_logger is not None:
        err_logger.flush()

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    fpr_pct = (safe_fields_flagged / max(1, safe_fields_total)) * 100.0
    trap_fpr_pct = (trap_cases_flagged / max(1, trap_cases_total)) * 100.0

    peak_ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    status_file = Path("/proc/self/status")
    if status_file.exists():
        for line in status_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
                peak_ram_mb = max(peak_ram_mb, hwm_kb / 1024.0)
                break

    return {
        "engine": display_name,
        "engine_key": engine_key,
        "scope": "structured_5class" if allowed_entities == STRUCTURED_ENTITIES else "all_6class",
        "has_person_ner": has_person_ner,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr_pct": round(fpr_pct, 2),
        "trap_payload_fpr_pct": round(trap_fpr_pct, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
        "peak_ram_mb": round(peak_ram_mb, 1),
    }


def format_markdown_table(rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Engine | Precision | Recall | F1 Score | False Positive Rate (%) | p50 (ms) | p95 (ms) | p99 (ms) | Peak RAM (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| **{r['engine']}** | {r['precision']:.4f} | {r['recall']:.4f} | **{r['f1']:.4f}** | "
            f"{r['fpr_pct']:.2f}% | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['peak_ram_mb']:.1f} |"
        )
    return "\n".join(lines)


def _run_suite_isolated(suite_path: Path, structured_only: bool, log_errors: bool) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = ""

    for eng in ("regex", "presidio", "struct_deberta"):
        eng_env = dict(env)
        eng_env["USE_TORCH"] = "0"
        cmd = [
            sys.executable,
            "-m",
            "eval.benchmark",
            "--single-engine",
            eng,
            "--suite",
            str(suite_path),
        ]
        if structured_only:
            cmd.append("--structured-only")
        if log_errors and eng == "struct_deberta":
            cmd.append("--log-errors")
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=eng_env, capture_output=True, text=True, check=True)
        last_json_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")][-1]
        results.append(json.loads(last_json_line))
    return results


def run_isolated_benchmark() -> Dict[str, Any]:
    """Run each engine in its own clean Python subprocess for unpolluted Peak Process RAM measurement."""
    adv_structured = _run_suite_isolated(SUITE_PATH, structured_only=True, log_errors=False)
    adv_full = _run_suite_isolated(SUITE_PATH, structured_only=False, log_errors=True)
    ood_structured = _run_suite_isolated(OOD_SUITE_PATH, structured_only=True, log_errors=False)
    ood_full = _run_suite_isolated(OOD_SUITE_PATH, structured_only=False, log_errors=False)

    print("\n### StructGuard Adversarial Benchmark (100 Payloads, Structured 5-Class Apples-to-Apples)\n")
    print(format_markdown_table(adv_structured))
    print("\n### StructGuard Adversarial Benchmark (100 Payloads, All 6 Classes)\n")
    print(format_markdown_table(adv_full))
    print("\n### StructGuard Unseen OOD MCP Tool Benchmark (24 Payloads, Structured 5-Class)\n")
    print(format_markdown_table(ood_structured))
    print("\n### StructGuard Unseen OOD MCP Tool Benchmark (24 Payloads, All 6 Classes)\n")
    print(format_markdown_table(ood_full))
    print(f"\nDetailed StructDeBERTa FP/FN traces written to: {ERRORS_PATH}")

    payload = {
        "adversarial_100_structured": adv_structured,
        "adversarial_100_all6": adv_full,
        "ood_24_structured": ood_structured,
        "ood_24_all6": ood_full,
        "markdown_table": format_markdown_table(adv_structured),
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StructGuard Adversarial Benchmark")
    parser.add_argument("--single-engine", choices=["regex", "presidio", "struct_deberta"], default=None)
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    parser.add_argument("--structured-only", action="store_true")
    parser.add_argument("--log-errors", action="store_true")
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    if args.single_engine:
        allowed = STRUCTURED_ENTITIES if args.structured_only else None
        metrics = evaluate_engine(
            args.single_engine,
            suite,
            log_errors=args.log_errors,
            allowed_entities=allowed,
        )
        print(json.dumps(metrics))
    else:
        run_isolated_benchmark()


if __name__ == "__main__":
    main()
