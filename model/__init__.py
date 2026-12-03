"""Stage 2: StructDeBERTa custom model, synthetic adversarial dataset, training, and ONNX INT8 export."""

from __future__ import annotations

BIO_LABELS = [
    "O",
    "B-PERSON",
    "I-PERSON",
    "B-PHONE",
    "I-PHONE",
    "B-EMAIL",
    "I-EMAIL",
    "B-API_KEY",
    "I-API_KEY",
    "B-GOV_ID",
    "I-GOV_ID",
    "B-CARD",
    "I-CARD",
]

LABEL2ID = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(BIO_LABELS)}
ENTITY_TYPES = ["PERSON", "PHONE", "EMAIL", "API_KEY", "GOV_ID", "CARD"]

__all__ = [
    "BIO_LABELS",
    "LABEL2ID",
    "ID2LABEL",
    "ENTITY_TYPES",
]
