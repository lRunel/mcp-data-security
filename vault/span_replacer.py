"""Exact character-offset JSON span replacement & fuzzy LLM placeholder restoration."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Sequence, Tuple

from model.struct_deberta import DetectedEntity


@dataclass(frozen=True)
class MaskResult:
    """Result of masking detected PII/secret spans in a raw JSON payload."""

    masked_json: str
    replacements: Dict[str, str]  # canonical placeholder -> real secret value
    masked_count: int


def _select_non_overlapping(entities: Sequence[DetectedEntity]) -> List[DetectedEntity]:
    """Resolve overlapping detections by preferring longer spans and higher confidence scores."""
    if not entities:
        return []
    # Sort by start ascending, length descending, score descending
    ordered = sorted(
        entities,
        key=lambda e: (e.raw_start, -(e.raw_end - e.raw_start), -e.score),
    )
    chosen: List[DetectedEntity] = []
    last_end = -1
    for ent in ordered:
        if ent.raw_end <= ent.raw_start:
            continue
        if ent.raw_start >= last_end:
            chosen.append(ent)
            last_end = ent.raw_end
    return chosen


def mask_json_spans(
    raw_json: str,
    entities: Sequence[DetectedEntity],
    placeholder_allocator: callable,
) -> MaskResult:
    """
    Replace detected spans inside `raw_json` using exact Unicode character offsets.
    Splices in reverse offset order so earlier offsets never shift.
    """
    non_overlapping = _select_non_overlapping(entities)
    if not non_overlapping:
        return MaskResult(masked_json=raw_json, replacements={}, replacements_count=0) if False else MaskResult(
            masked_json=raw_json,
            replacements={},
            masked_count=0,
        )

    # Allocate canonical placeholders in forward reading order for deterministic numbering (<PERSON_1>, <PERSON_2>)
    allocated: List[Tuple[DetectedEntity, str]] = []
    replacements: Dict[str, str] = {}
    for ent in non_overlapping:
        placeholder = placeholder_allocator(ent.entity_type, ent.text)
        allocated.append((ent, placeholder))
        replacements[placeholder] = ent.text

    # Splice from right to left so character indices remain 100% exact
    buf = raw_json
    for ent, placeholder in reversed(allocated):
        if ent.is_string:
            replacement_token = placeholder
        else:
            # Unquoted JSON primitive (e.g. {"phone": 9876543210}) must become a valid JSON string
            replacement_token = f'"{placeholder}"'
        buf = buf[: ent.raw_start] + replacement_token + buf[ent.raw_end :]

    return MaskResult(
        masked_json=buf,
        replacements=replacements,
        masked_count=len(allocated),
    )


def _build_fuzzy_pattern_for_key(canonical_placeholder: str) -> re.Pattern[str]:
    """
    Build a safe regex matching canonical `<ENTITY_TYPE_N>` AND minor LLM formatting mutations:
      - `<person_1>`, `<PERSON_1>`, `< PERSON_1 >`, `<<PERSON_1>>`
      - `[PERSON_1]`, `{PERSON_1}`, `` `PERSON_1` ``
      - `PERSON_1` (bare token with strict word boundaries so `PERSON_1` never matches `PERSON_10`)
      - Hyphen/space mutations like `<API-KEY-1>` or `api_key_1`
      - Preserves trailing suffixes such as `'s` (`<PERSON_1>'s` -> `Rohan Sharma's`) automatically!
    """
    inner = canonical_placeholder.strip("<>").strip()
    parts = inner.split("_")
    idx_str = parts[-1]
    type_parts = parts[:-1]
    type_pattern = r"[_\-\s]+".join(re.escape(p) for p in type_parts)
    core = rf"{type_pattern}[_\-\s]*{re.escape(idx_str)}"

    pattern = (
        rf"(?:"
        rf"<<\s*{core}\s*>>"
        rf"|<\s*{core}\s*>"
        rf"|\[\s*{core}\s*\]"
        rf"|\{{\s*{core}\s*\}}"
        rf"|`\s*{core}\s*`"
        rf"|(?<![A-Za-z0-9_]){core}(?![A-Za-z0-9_])"
        rf")"
    )
    return re.compile(pattern, flags=re.IGNORECASE)


def detect_placeholder_mentions(text: str, mapping: Dict[str, str]) -> List[str]:
    """Detect any canonical or LLM-mutated references to vaulted session placeholders inside `text`."""
    if not text or not mapping:
        return []
    found: List[str] = []
    # Sort descending by placeholder length so `_10` is checked before `_1`
    for canonical in sorted(mapping.keys(), key=len, reverse=True):
        pat = _build_fuzzy_pattern_for_key(canonical)
        if pat.search(text):
            found.append(canonical)
    return found


def restore_placeholders_fuzzy(
    text: str,
    mapping: Dict[str, str],
    escape_for_json: bool = False,
) -> Tuple[str, List[str]]:
    """
    Restore vaulted values into `text`, handling minor LLM case/bracket/possessive mutations.
    Returns `(restored_text, list_of_restored_placeholders)`.
    """
    if not text or not mapping:
        return text, []

    out = text
    restored: List[str] = []

    # Sort descending by key length so `<PERSON_12>` is replaced before `<PERSON_1>`
    for canonical in sorted(mapping.keys(), key=len, reverse=True):
        real_val = mapping[canonical]
        if escape_for_json:
            safe_val = (
                real_val.replace("\\", "\\\\")
                .replace('"', '\\"')
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t")
            )
        else:
            safe_val = real_val

        pat = _build_fuzzy_pattern_for_key(canonical)
        out, n_subs = pat.subn(lambda _m, rv=safe_val: rv, out)
        if n_subs > 0:
            restored.append(canonical)

    return out, restored


__all__ = [
    "MaskResult",
    "mask_json_spans",
    "detect_placeholder_mentions",
    "restore_placeholders_fuzzy",
]
