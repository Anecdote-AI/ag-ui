"""Pure helper functions for the Claude Managed Agents adapter.

Message extraction, shared-state context building/merging, the state-management tool
definition, and forwarded-props filtering. No I/O or SDK calls here.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from ag_ui.core import RunAgentInput

from .config import STATE_MANAGEMENT_TOOL_NAME


def attr(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a pydantic model / object or a plain dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def has_state(state: Any) -> bool:
    """True if ``state`` is meaningful (not None and not an empty dict/list/str)."""
    if state is None:
        return False
    if isinstance(state, (dict, list, str)):
        return len(state) > 0
    return True


def blocks_to_text(blocks: Optional[Iterable[Any]]) -> str:
    """Join the text of Managed Agents content blocks (pydantic models or dicts).

    Text blocks contribute their ``text``; non-text blocks (image/document/search
    result) are serialised compactly so nothing is silently dropped.
    """
    if not blocks:
        return ""
    parts: List[str] = []
    for block in blocks:
        if attr(block, "type") == "text":
            parts.append(attr(block, "text") or "")
        else:
            try:
                if hasattr(block, "model_dump"):
                    parts.append(json.dumps(block.model_dump(), default=str))
                else:
                    parts.append(json.dumps(block, default=str))
            except Exception:
                parts.append(str(block))
    return "".join(parts)


def extract_latest_user_text(input_data: RunAgentInput) -> str:
    """Return the text of the most recent message -- the new turn to send.

    Managed Agents retains history server-side, so each turn we send only the latest
    user message. Handles both plain-string content and content-block lists.
    """
    messages = input_data.messages or []
    if not messages:
        return ""
    content = attr(messages[-1], "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in content:
            text = attr(block, "text")
            if text:
                return text
    return ""


def build_state_context_block(state: Any) -> str:
    """A text block describing the current shared state, injected into the turn."""
    try:
        state_json = json.dumps(state, indent=2, default=str)
    except Exception:
        state_json = str(state)
    return (
        "## Current Shared State\n"
        "This JSON is the shared application state visible in the user's UI:\n"
        f"```json\n{state_json}\n```\n"
        f"When you change anything the user should see, call the "
        f"`{STATE_MANAGEMENT_TOOL_NAME}` tool with a `state_updates` object containing "
        "the keys to update. Merge -- do not drop existing keys the user still needs."
    )


def compose_turn_text(input_data: RunAgentInput, state: Any, enable_shared_state: bool) -> str:
    """Build the user-message text for this turn (state context + latest user text)."""
    user_text = extract_latest_user_text(input_data)
    if enable_shared_state and has_state(state):
        return f"{build_state_context_block(state)}\n\n{user_text}"
    return user_text


def merge_state(current: Any, updates: Any) -> Any:
    """Shallow-merge dict ``updates`` onto ``current``; otherwise replace."""
    if isinstance(current, dict) and isinstance(updates, dict):
        merged = dict(current)
        merged.update(updates)
        return merged
    return updates


def parse_state_updates(tool_input: Any) -> Any:
    """Extract the state updates from an ``ag_ui_update_state`` tool input."""
    if isinstance(tool_input, dict):
        updates = tool_input.get("state_updates", tool_input)
    else:
        updates = tool_input
    if isinstance(updates, str):
        try:
            updates = json.loads(updates)
        except Exception:
            pass
    return updates


def state_management_tool_def() -> Dict[str, Any]:
    """Managed Agents ``custom`` tool definition for ``ag_ui_update_state``."""
    return {
        "type": "custom",
        "name": STATE_MANAGEMENT_TOOL_NAME,
        "description": (
            "Update the shared application state visible in the user's UI. Pass a "
            "`state_updates` object whose keys are merged into the current state. Call "
            "this whenever you change information the user should see (a recipe, a "
            "document, settings, etc.). Do not repeat the full state back in your text "
            "reply -- the UI renders it from the state you set here."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state_updates": {
                    "type": "object",
                    "description": "Object of state keys to merge into the shared state.",
                    "additionalProperties": True,
                }
            },
            "required": ["state_updates"],
        },
    }


def apply_forwarded_props(forwarded_props: Any, allowed: Iterable[str]) -> Dict[str, Any]:
    """Filter ``forwarded_props`` down to the whitelisted, non-null keys."""
    if not isinstance(forwarded_props, dict):
        return {}
    allowed_set = set(allowed)
    return {k: v for k, v in forwarded_props.items() if k in allowed_set and v is not None}


# ----------------------------------------------------------- frontend tools / HITL

def agui_tool_to_custom_def(tool: Any) -> Dict[str, Any]:
    """Convert an AG-UI Tool (name/description/parameters) to a Managed Agents custom tool def.

    Frontend (client-executed) tools must be registered on the agent as ``custom`` tools so
    the managed agent can call them; the adapter then halts and defers execution to the client.
    """
    name = attr(tool, "name") or "unknown"
    description = attr(tool, "description") or ""
    parameters = attr(tool, "parameters")
    if not isinstance(parameters, dict) or not parameters:
        parameters = {"type": "object", "properties": {}}
    return {
        "type": "custom",
        "name": name,
        "description": description,
        "input_schema": parameters,
    }


def extract_frontend_tool_names(input_data: RunAgentInput) -> set:
    """Names of the client-provided (frontend) tools for this run."""
    names = set()
    for tool in input_data.tools or []:
        name = attr(tool, "name")
        if name:
            names.add(name)
    return names


def extract_pending_tool_results(input_data: RunAgentInput) -> List[tuple]:
    """Trailing tool-result messages (a frontend tool's output the client sent back).

    Returns ``[(tool_call_id, content, is_error)]`` for the consecutive ``role=="tool"``
    messages at the end of the message list (the most recent batch of results). Empty if the
    last message isn't a tool result.
    """
    messages = input_data.messages or []
    pending: List[tuple] = []
    for message in reversed(messages):
        if attr(message, "role") != "tool":
            break
        tool_call_id = attr(message, "tool_call_id")
        content = attr(message, "content") or ""
        is_error = bool(attr(message, "error"))
        if tool_call_id:
            pending.append((tool_call_id, content, is_error))
    pending.reverse()  # restore original order
    return pending


def resume_entry_to_confirmation(entry: Any) -> tuple:
    """Map an AG-UI ResumeEntry to a Managed Agents tool-confirmation (result, deny_message).

    Semantics: ``cancelled`` -> deny; ``resolved`` -> allow unless the payload explicitly denies
    (``approved`` False / ``result`` == "deny" / ``allow`` False / a deny-ish string).
    """
    status = attr(entry, "status")
    payload = attr(entry, "payload")

    if status == "cancelled":
        reason = _payload_reason(payload) or "User cancelled."
        return ("deny", reason)

    # status == "resolved" (or anything non-cancelled): allow unless explicitly denied.
    if _payload_denies(payload):
        return ("deny", _payload_reason(payload))
    return ("allow", None)


def _payload_denies(payload: Any) -> bool:
    if payload is None:
        return False
    if isinstance(payload, bool):
        return payload is False
    if isinstance(payload, str):
        return payload.strip().lower() in {"deny", "denied", "reject", "rejected", "no", "false"}
    if isinstance(payload, dict):
        if payload.get("approved") is False:
            return True
        if str(payload.get("result", "")).lower() == "deny":
            return True
        if payload.get("allow") is False:
            return True
    return False


def _payload_reason(payload: Any) -> Optional[str]:
    if isinstance(payload, dict):
        reason = payload.get("reason") or payload.get("deny_message") or payload.get("message")
        return reason if isinstance(reason, str) else None
    return None
