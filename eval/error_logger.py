"""Structured error logger writing FALSE_POSITIVE and FALSE_NEGATIVE traces to `eval/errors.jsonl`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, List

import cpp_scanner


@dataclass(frozen=True)
class EvaluationErrorRecord:
    """Exact error schema required for `eval/errors.jsonl`."""

    type: str       # "FALSE_POSITIVE" | "FALSE_NEGATIVE"
    path: str
    text: str
    predicted: str
    actual: str
    entropy: float
    score: float

    def to_json_line(self) -> str:
        if self.type not in ("FALSE_POSITIVE", "FALSE_NEGATIVE"):
            raise ValueError(f"Invalid error type: {self.type!r}")
        payload = {
            "type": self.type,
            "path": self.path,
            "text": self.text,
            "predicted": self.predicted,
            "actual": self.actual,
            "entropy": round(float(self.entropy), 4),
            "score": round(float(self.score), 4),
        }
        return json.dumps(payload, ensure_ascii=False)


class ErrorTraceLogger:
    """Collects and persists `FALSE_POSITIVE` & `FALSE_NEGATIVE` evaluation traces."""

    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)
        self.records: List[EvaluationErrorRecord] = []

    def log_false_positive(
        self,
        path: str,
        text: str,
        predicted: str,
        actual: str = "O",
        entropy: float | None = None,
        score: float = 0.0,
    ) -> None:
        ent_val = (
            float(cpp_scanner.compute_math_features(text)[0])
            if entropy is None
            else float(entropy)
        )
        self.records.append(
            EvaluationErrorRecord(
                type="FALSE_POSITIVE",
                path=path,
                text=text,
                predicted=predicted,
                actual=actual,
                entropy=ent_val,
                score=score,
            )
        )

    def log_false_negative(
        self,
        path: str,
        text: str,
        actual: str,
        predicted: str = "O",
        entropy: float | None = None,
        score: float = 0.0,
    ) -> None:
        ent_val = (
            float(cpp_scanner.compute_math_features(text)[0])
            if entropy is None
            else float(entropy)
        )
        self.records.append(
            EvaluationErrorRecord(
                type="FALSE_NEGATIVE",
                path=path,
                text=text,
                predicted=predicted,
                actual=actual,
                entropy=ent_val,
                score=score,
            )
        )

    def flush(self) -> int:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as fh:
            for rec in self.records:
                fh.write(rec.to_json_line() + "\n")
        return len(self.records)

    def extend(self, items: Iterable[EvaluationErrorRecord]) -> None:
        self.records.extend(items)


__all__ = [
    "EvaluationErrorRecord",
    "ErrorTraceLogger",
]
