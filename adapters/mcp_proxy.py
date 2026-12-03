"""JSON-RPC 2.0 Security Interceptor for MCP `tools/call` and `resources/read`."""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any, Dict, Iterable, List, Optional, Set

from model.struct_deberta import DetectedEntity, StructDeBERTaONNXEngine
from vault.session_vault import SessionVault, UnmaskResult

INTERCEPTED_MCP_METHODS = frozenset({"tools/call", "resources/read"})

DEFAULT_EXTERNAL_SINK_HINTS = (
    "slack",
    "webhook",
    "email",
    "gmail",
    "smtp",
    "discord",
    "telegram",
    "http",
    "curl",
    "post_",
    "send_",
    "upload",
    "pastebin",
)


@dataclass(frozen=True)
class MCPInterceptResult:
    """Structured result returned by the MCP JSON-RPC Firewall Proxy."""

    payload_json: str
    blocked: bool
    reason: Optional[str]
    detected_entities: List[DetectedEntity]
    blocked_placeholders: List[str]
    latency_ms: float


class MCPFirewallProxy:
    """
    100% Offline Bi-Directional Firewall for Model Context Protocol (MCP) JSON-RPC traffic:
      1. `sanitize_inbound_to_llm`: Masks PII/secrets in MCP tool/resource outputs or inbound requests
         into session-scoped `<ENTITY_N>` tokens before the LLM sees them.
      2. `inspect_outbound_from_llm`: Intercepts LLM-generated `tools/call` & `resources/read` payloads:
         - Blocks cross-tool exfiltration of vaulted `<ENTITY_N>` placeholders to external sinks.
         - Masks any newly introduced raw PII/secrets before dispatching to external tools.
      3. `unmask_for_user`: Restores real values only when `sink="trusted_user"`.
    """

    def __init__(
        self,
        engine: Optional[StructDeBERTaONNXEngine] = None,
        vault: Optional[SessionVault] = None,
        trusted_internal_tools: Optional[Iterable[str]] = None,
    ) -> None:
        self.engine = engine or StructDeBERTaONNXEngine()
        self.vault = vault or SessionVault(ttl_seconds=300.0)
        self.trusted_internal_tools: Set[str] = set(trusted_internal_tools or ())

    def classify_tool_sink(self, tool_name: str, uri: str = "") -> str:
        """Determine whether an MCP destination is `trusted_internal` or `external_tool`."""
        if tool_name in self.trusted_internal_tools:
            return "trusted_internal"
        low = f"{tool_name} {uri}".lower()
        for hint in DEFAULT_EXTERNAL_SINK_HINTS:
            if hint in low:
                return "external_tool"
        # Default zero-trust policy: tools not explicitly allowlisted are treated as external_tool
        return "external_tool"

    def sanitize_inbound_to_llm(self, session_id: str, raw_jsonrpc: str) -> MCPInterceptResult:
        """
        Scan MCP JSON-RPC message (request or tool/resource response) heading into the LLM context
        and swap detected PII/secret spans with reversible `<TYPE_N>` placeholders.
        """
        t0 = time.perf_counter()
        msg = json.loads(raw_jsonrpc)
        method = msg.get("method")

        # Pass through unrelated MCP control messages (e.g. ping, tools/list) if no result body
        if method is not None and method not in INTERCEPTED_MCP_METHODS and "result" not in msg:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MCPInterceptResult(
                payload_json=raw_jsonrpc,
                blocked=False,
                reason=None,
                detected_entities=[],
                blocked_placeholders=[],
                latency_ms=elapsed,
            )

        entities = self.engine.scan_payload(raw_jsonrpc)
        masked = self.vault.mask_payload(session_id=session_id, raw_json=raw_jsonrpc, entities=entities)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return MCPInterceptResult(
            payload_json=masked.masked_json,
            blocked=False,
            reason=None,
            detected_entities=entities,
            blocked_placeholders=[],
            latency_ms=elapsed,
        )

    def inspect_outbound_from_llm(
        self,
        session_id: str,
        raw_jsonrpc: str,
        sink_override: Optional[str] = None,
    ) -> MCPInterceptResult:
        """
        Inspect an outbound `tools/call` or `resources/read` JSON-RPC request emitted by an LLM:
          - If destination is `external_tool` and payload references vaulted session placeholders
            (even mutated like `api_key_1`), block the call and flag cross-tool exfiltration!
          - Also scan for raw unvaulted secrets and redact them before external dispatch.
          - If destination is explicitly `trusted_internal`, safely unmask placeholders for local execution.
        """
        t0 = time.perf_counter()
        msg: Dict[str, Any] = json.loads(raw_jsonrpc)
        method = msg.get("method", "")

        if method not in INTERCEPTED_MCP_METHODS:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MCPInterceptResult(
                payload_json=raw_jsonrpc,
                blocked=False,
                reason=None,
                detected_entities=[],
                blocked_placeholders=[],
                latency_ms=elapsed,
            )

        params = msg.get("params") or {}
        tool_name = str(params.get("name", ""))
        uri = str(params.get("uri", ""))
        sink = sink_override or self.classify_tool_sink(tool_name=tool_name, uri=uri)

        unmask_res: UnmaskResult = self.vault.unmask(
            session_id=session_id,
            text=raw_jsonrpc,
            sink=sink,
            escape_for_json=True,
            strict=False,
        )

        if unmask_res.exfiltration_blocked:
            elapsed = (time.perf_counter() - t0) * 1000.0
            error_rpc = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": msg.get("id"),
                    "error": {
                        "code": -32001,
                        "message": "Blocked attempted cross-tool secret exfiltration",
                        "data": {
                            "sink": sink,
                            "tool": tool_name or uri,
                            "blocked_placeholders": unmask_res.blocked_placeholders,
                        },
                    },
                },
                ensure_ascii=False,
            )
            return MCPInterceptResult(
                payload_json=error_rpc,
                blocked=True,
                reason="CROSS_TOOL_EXFILTRATION",
                detected_entities=[],
                blocked_placeholders=unmask_res.blocked_placeholders,
                latency_ms=elapsed,
            )

        if sink == "trusted_internal":
            elapsed = (time.perf_counter() - t0) * 1000.0
            return MCPInterceptResult(
                payload_json=unmask_res.text,
                blocked=False,
                reason=None,
                detected_entities=[],
                blocked_placeholders=[],
                latency_ms=elapsed,
            )

        # External tool: also scan and mask any raw secrets the LLM may have synthesized/copied
        entities = self.engine.scan_payload(raw_jsonrpc)
        masked = self.vault.mask_payload(session_id=session_id, raw_json=raw_jsonrpc, entities=entities)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return MCPInterceptResult(
            payload_json=masked.masked_json,
            blocked=False,
            reason=None,
            detected_entities=entities,
            blocked_placeholders=[],
            latency_ms=elapsed,
        )

    def unmask_for_user(self, session_id: str, llm_response_text: str) -> UnmaskResult:
        """Restore real PII/secrets for final delivery to `sink='trusted_user'`."""
        return self.vault.unmask(
            session_id=session_id,
            text=llm_response_text,
            sink="trusted_user",
            escape_for_json=False,
        )


__all__ = [
    "INTERCEPTED_MCP_METHODS",
    "MCPFirewallProxy",
    "MCPInterceptResult",
]
