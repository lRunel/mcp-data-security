"""Stage 3: Session-scoped Reversible PII Vault & Destination-Aware Span Replacer."""

from vault.session_vault import (
    CrossToolExfiltrationError,
    ExfiltrationEvent,
    SessionVault,
    UnmaskResult,
)
from vault.span_replacer import (
    MaskResult,
    detect_placeholder_mentions,
    mask_json_spans,
    restore_placeholders_fuzzy,
)

__all__ = [
    "CrossToolExfiltrationError",
    "ExfiltrationEvent",
    "MaskResult",
    "SessionVault",
    "UnmaskResult",
    "detect_placeholder_mentions",
    "mask_json_spans",
    "restore_placeholders_fuzzy",
]
