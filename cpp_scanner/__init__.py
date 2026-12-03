"""Stage 1 Fast-Path JSON Scanner (C++17 pybind11 extension with pure-Python fallback)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Dict, List, Tuple

USING_CPP_BACKEND = False

try:
    from . import _cpp_scanner as _ext  # type: ignore[attr-defined]

    USING_CPP_BACKEND = True
except ImportError:
    try:
        import _cpp_scanner as _ext  # type: ignore[no-redef]

        USING_CPP_BACKEND = True
    except ImportError:
        _ext = None


@dataclass(frozen=True)
class PyTokenSpan:
    text: str
    rel_start: int
    rel_end: int
    raw_start: int
    raw_end: int
    features: Tuple[float, float, float, float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "rel_start": self.rel_start,
            "rel_end": self.rel_end,
            "raw_start": self.raw_start,
            "raw_end": self.raw_end,
            "features": list(self.features),
        }


@dataclass(frozen=True)
class PyScannedField:
    json_path: str
    exact_path: str
    key: str
    value: str
    char_start: int
    char_end: int
    value_type: str
    is_string: bool
    fast_skip: bool
    features: Tuple[float, float, float, float]
    tokens: List[PyTokenSpan] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "json_path": self.json_path,
            "exact_path": self.exact_path,
            "key": self.key,
            "value": self.value,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "value_type": self.value_type,
            "is_string": self.is_string,
            "fast_skip": self.fast_skip,
            "features": list(self.features),
            "tokens": [t.to_dict() for t in self.tokens],
        }


_SENSITIVE_SHORT_NUM_HINTS = (
    "cvv",
    "cvc",
    "pin",
    "otp",
    "passcode",
    "ssn",
    "secret",
    "security_code",
)


def _is_sensitive_short_num_key(key: str) -> bool:
    low = key.lower()
    return any(h in low for h in _SENSITIVE_SHORT_NUM_HINTS)


def _py_compute_math_features(text: str) -> Tuple[float, float, float, float]:
    if not text:
        return (0.0, 0.0, 0.0, 0.0)
    raw = text.encode("utf-8")
    b_len = len(raw)
    counts: Dict[int, int] = {}
    for b in raw:
        counts[b] = counts.get(b, 0) + 1
    entropy = 0.0
    for cnt in counts.values():
        p = cnt / b_len
        entropy -= p * math.log2(p)

    c_len = len(text)
    digits = sum(1 for ch in text if ch.isascii() and ch.isdigit())
    uppers = sum(1 for ch in text if ch.isascii() and ch.isupper())
    specials = sum(
        1
        for ch in text
        if ch.isascii() and not ch.isalnum() and not ch.isspace()
    )
    return (
        float(entropy),
        float(digits / c_len),
        float(uppers / c_len),
        float(specials / c_len),
    )


class _FallbackJsonScanner:
    """Pure-Python recursive-descent scanner matching C++17 semantics and exact char spans."""

    def __init__(self, src: str) -> None:
        self.src = src
        self.n = len(src)
        self.pos = 0
        self.fields: List[PyScannedField] = []

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos] in " \t\n\r":
            self.pos += 1

    def _parse_string(self, track_map: bool) -> Tuple[str, int, int, List[int], List[int]]:
        if self.pos >= self.n or self.src[self.pos] != '"':
            raise ValueError("Expected '\"'")
        self.pos += 1
        c_start = self.pos
        chars: List[str] = []
        raw_starts: List[int] = []
        raw_ends: List[int] = []

        while self.pos < self.n:
            ch = self.src[self.pos]
            if ch == '"':
                c_end = self.pos
                self.pos += 1
                return "".join(chars), c_start, c_end, raw_starts, raw_ends
            if ord(ch) < 0x20:
                raise ValueError("Unescaped control character in JSON string")
            if ch == "\\":
                esc_start = self.pos
                self.pos += 1
                if self.pos >= self.n:
                    raise ValueError("Unterminated escape")
                esc = self.src[self.pos]
                self.pos += 1
                mapping = {
                    '"': '"',
                    "\\": "\\",
                    "/": "/",
                    "b": "\b",
                    "f": "\f",
                    "n": "\n",
                    "r": "\r",
                    "t": "\t",
                }
                if esc in mapping:
                    chars.append(mapping[esc])
                elif esc == "u":
                    hex_part = self.src[self.pos : self.pos + 4]
                    if len(hex_part) != 4:
                        raise ValueError("Invalid \\uXXXX escape")
                    cp = int(hex_part, 16)
                    self.pos += 4
                    if 0xD800 <= cp <= 0xDBFF and self.src[self.pos : self.pos + 2] == "\\u":
                        low = int(self.src[self.pos + 2 : self.pos + 6], 16)
                        if 0xDC00 <= low <= 0xDFFF:
                            self.pos += 6
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00))
                    chars.append(chr(cp))
                else:
                    raise ValueError(f"Invalid escape \\{esc}")
                if track_map:
                    raw_starts.append(esc_start)
                    raw_ends.append(self.pos)
            else:
                chars.append(ch)
                if track_map:
                    raw_starts.append(self.pos)
                    raw_ends.append(self.pos + 1)
                self.pos += 1
        raise ValueError("Unterminated JSON string")

    def _extract_tokens(
        self, decoded: str, raw_starts: List[int], raw_ends: List[int]
    ) -> List[PyTokenSpan]:
        tokens: List[PyTokenSpan] = []
        i = 0
        m = len(decoded)
        while i < m:
            while i < m and decoded[i].isspace():
                i += 1
            if i >= m:
                break
            start = i
            while i < m and not decoded[i].isspace():
                i += 1
            end = i
            sub = decoded[start:end]
            r_start = raw_starts[start] if raw_starts else 0
            r_end = raw_ends[end - 1] if raw_ends else 0
            tokens.append(
                PyTokenSpan(
                    text=sub,
                    rel_start=start,
                    rel_end=end,
                    raw_start=r_start,
                    raw_end=r_end,
                    features=_py_compute_math_features(sub),
                )
            )
        return tokens

    def _parse_value(self, norm_path: str, exact_path: str, key: str, depth: int) -> None:
        if depth > 128:
            raise ValueError("JSON nesting depth exceeds maximum limit (128)")
        self._skip_ws()
        if self.pos >= self.n:
            raise ValueError("Unexpected end of JSON input")
        ch = self.src[self.pos]
        if ch == "{":
            self.pos += 1
            self._skip_ws()
            if self.pos < self.n and self.src[self.pos] == "}":
                self.pos += 1
                return
            while self.pos < self.n:
                self._skip_ws()
                k, _, _, _, _ = self._parse_string(False)
                self._skip_ws()
                if self.pos >= self.n or self.src[self.pos] != ":":
                    raise ValueError("Expected ':'")
                self.pos += 1
                self._parse_value(f"{norm_path}.{k}", f"{exact_path}.{k}", k, depth + 1)
                self._skip_ws()
                if self.pos < self.n and self.src[self.pos] == ",":
                    self.pos += 1
                    continue
                if self.pos < self.n and self.src[self.pos] == "}":
                    self.pos += 1
                    return
                raise ValueError("Expected ',' or '}'")
            raise ValueError("Unterminated object")
        if ch == "[":
            self.pos += 1
            self._skip_ws()
            if self.pos < self.n and self.src[self.pos] == "]":
                self.pos += 1
                return
            idx = 0
            while self.pos < self.n:
                self._parse_value(f"{norm_path}[*]", f"{exact_path}[{idx}]", key, depth + 1)
                idx += 1
                self._skip_ws()
                if self.pos < self.n and self.src[self.pos] == ",":
                    self.pos += 1
                    continue
                if self.pos < self.n and self.src[self.pos] == "]":
                    self.pos += 1
                    return
                raise ValueError("Expected ',' or ']'")
            raise ValueError("Unterminated array")
        if ch == '"':
            decoded, c_start, c_end, r_starts, r_ends = self._parse_string(True)
            tokens = self._extract_tokens(decoded, r_starts, r_ends)
            fast_skip = False
            if not tokens:
                fast_skip = True
            elif len(decoded) <= 4 and not _is_sensitive_short_num_key(key):
                if decoded.isdigit() or decoded in {
                    "true",
                    "false",
                    "null",
                    "none",
                    "ok",
                    "yes",
                    "no",
                }:
                    fast_skip = True
            self.fields.append(
                PyScannedField(
                    json_path=norm_path,
                    exact_path=exact_path,
                    key=key,
                    value=decoded,
                    char_start=c_start,
                    char_end=c_end,
                    value_type="string",
                    is_string=True,
                    fast_skip=fast_skip,
                    features=_py_compute_math_features(decoded),
                    tokens=tokens,
                )
            )
            return
        if self.src.startswith("true", self.pos):
            s = self.pos
            self.pos += 4
            self.fields.append(
                PyScannedField(
                    norm_path, exact_path, key, "true", s, self.pos, "boolean", False, True, _py_compute_math_features("true")
                )
            )
            return
        if self.src.startswith("false", self.pos):
            s = self.pos
            self.pos += 5
            self.fields.append(
                PyScannedField(
                    norm_path, exact_path, key, "false", s, self.pos, "boolean", False, True, _py_compute_math_features("false")
                )
            )
            return
        if self.src.startswith("null", self.pos):
            s = self.pos
            self.pos += 4
            self.fields.append(
                PyScannedField(
                    norm_path, exact_path, key, "null", s, self.pos, "null", False, True, _py_compute_math_features("null")
                )
            )
            return
        if ch == "-" or ch.isdigit():
            s = self.pos
            digits = 0
            if self.src[self.pos] == "-":
                self.pos += 1
            while self.pos < self.n and self.src[self.pos].isdigit():
                digits += 1
                self.pos += 1
            if self.pos < self.n and self.src[self.pos] == ".":
                self.pos += 1
                while self.pos < self.n and self.src[self.pos].isdigit():
                    digits += 1
                    self.pos += 1
            if self.pos < self.n and self.src[self.pos] in "eE":
                self.pos += 1
                if self.pos < self.n and self.src[self.pos] in "+-":
                    self.pos += 1
                while self.pos < self.n and self.src[self.pos].isdigit():
                    digits += 1
                    self.pos += 1
            val = self.src[s : self.pos]
            json.loads(val)  # validate edge cases
            fast_skip = (digits < 5) and not _is_sensitive_short_num_key(key)
            feats = _py_compute_math_features(val)
            toks = (
                []
                if fast_skip
                else [PyTokenSpan(val, 0, len(val), s, self.pos, feats)]
            )
            self.fields.append(
                PyScannedField(
                    norm_path, exact_path, key, val, s, self.pos, "number", False, fast_skip, feats, toks
                )
            )
            return
        raise ValueError(f"Unexpected token at char {self.pos}")

    def scan(self) -> List[PyScannedField]:
        self._skip_ws()
        if self.pos >= self.n:
            raise ValueError("Empty JSON payload")
        self._parse_value("$", "$", "", 0)
        self._skip_ws()
        if self.pos != self.n:
            raise ValueError("Trailing characters after JSON root value")
        return self.fields


def compute_math_features(text: str):
    """Compute [shannon_entropy, digit_ratio, uppercase_ratio, special_char_ratio]."""
    if USING_CPP_BACKEND and _ext is not None:
        return _ext.compute_math_features(text)
    return list(_py_compute_math_features(text))


def scan_json(raw_json: str):
    """Scan raw JSON string into flattened records with exact char offsets & 4D token features."""
    if USING_CPP_BACKEND and _ext is not None:
        return _ext.scan_json(raw_json)
    return _FallbackJsonScanner(raw_json).scan()


__all__ = [
    "USING_CPP_BACKEND",
    "compute_math_features",
    "scan_json",
    "PyScannedField",
    "PyTokenSpan",
]
