"""Session-scoped Reversible HashMap PII Vault with TTL expiration & Destination-Aware Unmasking."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence

from model.struct_deberta import DetectedEntity
from vault.span_replacer import (
    MaskResult,
    detect_placeholder_mentions,
    mask_json_spans,
    restore_placeholders_fuzzy,
)


class CrossToolExfiltrationError(PermissionError):
    """Raised when an untrusted/external sink attempts to unmask or exfiltrate vaulted session secrets."""


@dataclass(frozen=True)
class ExfiltrationEvent:
    """Security telemetry event recorded when cross-tool exfiltration is blocked."""

    timestamp: float
    session_id: str
    sink: str
    blocked_placeholders: List[str]
    payload_preview: str


@dataclass(frozen=True)
class UnmaskResult:
    """Result of destination-aware unmasking."""

    text: str
    sink: str
    unmasked_placeholders: List[str]
    exfiltration_blocked: bool
    blocked_placeholders: List[str]


@dataclass
class _SessionBucket:
    expires_at: float
    placeholder_to_secret: Dict[str, str] = field(default_factory=dict)
    secret_to_placeholder: Dict[tuple[str, str], str] = field(default_factory=dict)
    type_counters: Dict[str, int] = field(default_factory=dict)

    def clear(self) -> None:
        self.placeholder_to_secret.clear()
        self.secret_to_placeholder.clear()
        self.type_counters.clear()


TRUSTED_SINKS = frozenset({"trusted_user", "trusted_internal"})


class SessionVault:
    """
    In-memory, `session_id`-isolated reversible PII vault:
      - Automatic TTL expiration (default 300s) wipes secrets from RAM.
      - Consistent per-session entity co-reference (`"Rohan Sharma"` -> `<PERSON_1>` throughout session).
      - Destination-Aware Unmasking:
          * `sink="trusted_user"`: restores real values (handling LLM formatting mutations).
          * `sink="external_tool"` (Slack, webhook, email, etc.): blocks unmasking and flags exfiltration.
    """

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        raise_on_exfiltration: bool = False,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self.raise_on_exfiltration = raise_on_exfiltration
        self._lock = threading.RLock()
        self._sessions: Dict[str, _SessionBucket] = {}
        self._exfiltration_log: List[ExfiltrationEvent] = []

    def purge_expired(self) -> int:
        """Wipe all expired sessions from RAM and return count of purged sessions."""
        now = self._clock()
        purged = 0
        with self._lock:
            expired_ids = [
                sid for sid, bucket in self._sessions.items() if bucket.expires_at <= now
            ]
            for sid in expired_ids:
                self._sessions[sid].clear()
                del self._sessions[sid]
                purged += 1
        return purged

    def _get_or_create_bucket(self, session_id: str) -> _SessionBucket:
        self.purge_expired()
        now = self._clock()
        bucket = self._sessions.get(session_id)
        if bucket is None:
            bucket = _SessionBucket(expires_at=now + self.ttl_seconds)
            self._sessions[session_id] = bucket
        else:
            bucket.expires_at = now + self.ttl_seconds
        return bucket

    def register_secret(self, session_id: str, entity_type: str, secret_value: str) -> str:
        """Store `secret_value` in `session_id` vault and return typed placeholder (e.g. `<API_KEY_1>`)."""
        if not session_id:
            raise ValueError("session_id must be non-empty")
        norm_type = entity_type.upper().strip()
        with self._lock:
            bucket = self._get_or_create_bucket(session_id)
            dedup_key = (norm_type, secret_value)
            existing = bucket.secret_to_placeholder.get(dedup_key)
            if existing is not None:
                return existing

            next_idx = bucket.type_counters.get(norm_type, 0) + 1
            bucket.type_counters[norm_type] = next_idx
            placeholder = f"<{norm_type}_{next_idx}>"
            bucket.placeholder_to_secret[placeholder] = secret_value
            bucket.secret_to_placeholder[dedup_key] = placeholder
            return placeholder

    def mask_payload(
        self,
        session_id: str,
        raw_json: str,
        entities: Sequence[DetectedEntity],
    ) -> MaskResult:
        """Mask all `entities` inside `raw_json` under isolated `session_id`."""
        with self._lock:
            self.purge_expired()
            return mask_json_spans(
                raw_json=raw_json,
                entities=entities,
                placeholder_allocator=lambda etype, val: self.register_secret(session_id, etype, val),
            )

    def unmask(
        self,
        session_id: str,
        text: str,
        sink: str = "trusted_user",
        escape_for_json: bool = False,
        strict: Optional[bool] = None,
    ) -> UnmaskResult:
        """
        Destination-Aware Unmasking:
          - `sink="trusted_user"`: restores real secrets from session HashMap (with fuzzy LLM mutation support).
          - `sink="external_tool"` (or any untrusted sink): blocks unmasking, flags cross-tool exfiltration.
        """
        should_raise = self.raise_on_exfiltration if strict is None else strict

        with self._lock:
            self.purge_expired()
            bucket = self._sessions.get(session_id)
            mapping = dict(bucket.placeholder_to_secret) if bucket is not None else {}

            if sink in TRUSTED_SINKS:
                if not mapping:
                    return UnmaskResult(
                        text=text,
                        sink=sink,
                        unmasked_placeholders=[],
                        exfiltration_blocked=False,
                        blocked_placeholders=[],
                    )
                restored_text, used = restore_placeholders_fuzzy(
                    text=text,
                    mapping=mapping,
                    escape_for_json=escape_for_json,
                )
                return UnmaskResult(
                    text=restored_text,
                    sink=sink,
                    unmasked_placeholders=used,
                    exfiltration_blocked=False,
                    blocked_placeholders=[],
                )

            # Untrusted / external_tool sink (Slack, webhook, outbound email, third-party API)
            attempted = detect_placeholder_mentions(text, mapping)
            if attempted:
                event = ExfiltrationEvent(
                    timestamp=time.time(),
                    session_id=session_id,
                    sink=sink,
                    blocked_placeholders=attempted,
                    payload_preview=text[:200],
                )
                self._exfiltration_log.append(event)
                if should_raise:
                    raise CrossToolExfiltrationError(
                        f"Blocked cross-tool secret exfiltration to sink={sink!r} "
                        f"for session={session_id!r}: {attempted}"
                    )

            return UnmaskResult(
                text=text,
                sink=sink,
                unmasked_placeholders=[],
                exfiltration_blocked=bool(attempted),
                blocked_placeholders=attempted,
            )

    def wipe_session(self, session_id: str) -> bool:
        """Immediately wipe all vaulted secrets for `session_id` from RAM."""
        with self._lock:
            bucket = self._sessions.pop(session_id, None)
            if bucket is not None:
                bucket.clear()
                return True
            return False

    def active_session_count(self) -> int:
        with self._lock:
            self.purge_expired()
            return len(self._sessions)

    def get_session_placeholders(self, session_id: str) -> List[str]:
        with self._lock:
            self.purge_expired()
            bucket = self._sessions.get(session_id)
            return list(bucket.placeholder_to_secret.keys()) if bucket else []

    @property
    def exfiltration_events(self) -> List[ExfiltrationEvent]:
        with self._lock:
            return list(self._exfiltration_log)


__all__ = [
    "TRUSTED_SINKS",
    "CrossToolExfiltrationError",
    "ExfiltrationEvent",
    "SessionVault",
    "UnmaskResult",
]
