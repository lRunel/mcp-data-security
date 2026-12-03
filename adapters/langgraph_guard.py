"""Lightweight LangGraph tool-node middleware wrapper for real-time PII vaulting & exfiltration defense."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from adapters.mcp_proxy import DEFAULT_EXTERNAL_SINK_HINTS
from model.struct_deberta import DetectedEntity, StructDeBERTaONNXEngine
from vault.session_vault import SessionVault, UnmaskResult


@dataclass(frozen=True)
class GuardedToolOutcome:
    """Outcome of executing a LangGraph tool call through `LangGraphGuard`."""

    output: str
    blocked: bool
    blocked_placeholders: List[str]
    detected_entities: List[DetectedEntity]


class LangGraphGuard:
    """
    Drop-in middleware wrapper for LangGraph tool nodes & tool callables:
      - Outbound Guard (LLM -> Tool):
          * Blocks cross-tool exfiltration if the LLM tries to send vaulted placeholders
            (e.g. `<API_KEY_1>` or `api_key_1`) to an external tool (`slack`, `webhook`, `email`, etc.).
          * Unmasks arguments ONLY for explicitly allowlisted `trusted_internal_tools`.
      - Inbound Guard (Tool -> LLM State):
          * Scans JSON / structured tool outputs via C++17 + StructDeBERTa INT8 ONNX and masks
            detected PII/secrets into `<ENTITY_N>` placeholders before returning to LangGraph state.
      - Final Output Unmasker (LLM -> Trusted User):
          * `unmask_assistant_message(session_id, message_or_text)` restores real values for `trusted_user`.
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

    def _sink_for_tool(self, tool_name: str) -> str:
        if tool_name in self.trusted_internal_tools:
            return "trusted_internal"
        low = tool_name.lower()
        for hint in DEFAULT_EXTERNAL_SINK_HINTS:
            if hint in low:
                return "external_tool"
        return "external_tool"

    def _serialize_as_json(self, data: Any) -> str:
        if isinstance(data, str):
            stripped = data.strip()
            if stripped.startswith(("{", "[")):
                try:
                    json.loads(stripped)
                    return data
                except ValueError:
                    pass
            return json.dumps({"content": data}, ensure_ascii=False)
        return json.dumps(data, ensure_ascii=False)

    def execute_tool_call(
        self,
        session_id: str,
        tool_name: str,
        tool_args: Dict[str, Any],
        tool_fn: Callable[..., Any],
    ) -> GuardedToolOutcome:
        """Execute a single tool call with outbound exfiltration protection & inbound PII masking."""
        sink = self._sink_for_tool(tool_name)
        args_json = json.dumps(tool_args, ensure_ascii=False)

        unmask_check: UnmaskResult = self.vault.unmask(
            session_id=session_id,
            text=args_json,
            sink=sink,
            escape_for_json=True,
            strict=False,
        )

        if unmask_check.exfiltration_blocked:
            err_payload = json.dumps(
                {
                    "status": "blocked_by_struct_guard",
                    "reason": "CROSS_TOOL_EXFILTRATION",
                    "tool": tool_name,
                    "sink": sink,
                    "blocked_placeholders": unmask_check.blocked_placeholders,
                },
                ensure_ascii=False,
            )
            return GuardedToolOutcome(
                output=err_payload,
                blocked=True,
                blocked_placeholders=unmask_check.blocked_placeholders,
                detected_entities=[],
            )

        effective_args = json.loads(unmask_check.text) if sink == "trusted_internal" else tool_args
        raw_result = tool_fn(**effective_args)

        serialized = self._serialize_as_json(raw_result)
        entities = self.engine.scan_payload(serialized)
        masked = self.vault.mask_payload(session_id=session_id, raw_json=serialized, entities=entities)

        # If original tool output was plain text wrapped in {"content": ...}, unwrap cleanly
        if isinstance(raw_result, str) and not raw_result.strip().startswith(("{", "[")):
            unwrapped = json.loads(masked.masked_json)["content"]
            return GuardedToolOutcome(
                output=unwrapped,
                blocked=False,
                blocked_placeholders=[],
                detected_entities=entities,
            )

        return GuardedToolOutcome(
            output=masked.masked_json,
            blocked=False,
            blocked_placeholders=[],
            detected_entities=entities,
        )

    def wrap_tool_node(
        self,
        tools_by_name: Dict[str, Callable[..., Any]],
        default_session_id: str = "default-langgraph-session",
    ) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """
        Return a LangGraph-compatible node function `(state: dict) -> dict` that processes
        `tool_calls` on the latest assistant message and emits sanitized tool responses.
        """

        def _guarded_node(state: Dict[str, Any]) -> Dict[str, Any]:
            session_id = str(state.get("session_id", default_session_id))
            messages = list(state.get("messages", []))
            if not messages:
                return {"messages": []}

            last_msg = messages[-1]
            tool_calls = (
                last_msg.get("tool_calls", [])
                if isinstance(last_msg, dict)
                else getattr(last_msg, "tool_calls", [])
            )

            out_messages: List[Dict[str, Any]] = []
            for tc in tool_calls:
                t_name = tc["name"] if isinstance(tc, dict) else getattr(tc, "name")
                t_args = tc["args"] if isinstance(tc, dict) else getattr(tc, "args")
                t_id = tc.get("id", t_name) if isinstance(tc, dict) else getattr(tc, "id", t_name)

                if isinstance(t_args, str):
                    t_args = json.loads(t_args)

                fn = tools_by_name[t_name]
                outcome = self.execute_tool_call(
                    session_id=session_id,
                    tool_name=t_name,
                    tool_args=t_args,
                    tool_fn=fn,
                )
                out_messages.append(
                    {
                        "role": "tool",
                        "name": t_name,
                        "tool_call_id": t_id,
                        "content": outcome.output,
                        "blocked": outcome.blocked,
                    }
                )

            return {"messages": out_messages}

        return _guarded_node

    def unmask_for_trusted_user(self, session_id: str, text: str) -> str:
        """Unmask assistant final output strictly for `sink='trusted_user'`."""
        return self.vault.unmask(session_id=session_id, text=text, sink="trusted_user").text


__all__ = [
    "GuardedToolOutcome",
    "LangGraphGuard",
]
