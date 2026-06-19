"""Translate individual Managed Agents stream events into AG-UI events.

Each function is pure: it maps one Managed Agents event (a pydantic model or, in
tests, a simple object/dict) to a list of AG-UI events, plus an optional AG-UI
``Message`` for the run's ``MESSAGES_SNAPSHOT``.

Because Managed Agents streams whole blocks (not token deltas), every text message or
tool call is opened and closed within a single event translation -- there are no
hanging START events to clean up.
"""

from __future__ import annotations

import json
from typing import Any, List, Optional, Tuple

from ag_ui.core import (
    AssistantMessage,
    BaseEvent,
    FunctionCall,
    Interrupt,
    Message,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCall,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
)

from .config import INTERRUPT_REASON
from .utils import attr, blocks_to_text


def translate_agent_message(event: Any) -> Tuple[List[BaseEvent], Optional[Message]]:
    """``agent.message`` -> TEXT_MESSAGE_START / _CONTENT / _END (+ AssistantMessage)."""
    message_id = attr(event, "id")
    text = blocks_to_text(attr(event, "content"))
    if not text:
        return [], None
    events: List[BaseEvent] = [
        TextMessageStartEvent(message_id=message_id, role="assistant"),
        TextMessageContentEvent(message_id=message_id, delta=text),
        TextMessageEndEvent(message_id=message_id),
    ]
    return events, AssistantMessage(id=message_id, content=text)


def translate_tool_use(event: Any) -> Tuple[List[BaseEvent], Message]:
    """``agent.tool_use`` / ``agent.custom_tool_use`` -> TOOL_CALL_START/ARGS/END.

    Used to render both cloud-executed core tools and backend-executed custom tools.
    """
    tool_call_id = attr(event, "id")
    name = attr(event, "name") or "unknown"
    args = json.dumps(attr(event, "input") or {}, default=str)
    events: List[BaseEvent] = [
        ToolCallStartEvent(tool_call_id=tool_call_id, tool_call_name=name),
        ToolCallArgsEvent(tool_call_id=tool_call_id, delta=args),
        ToolCallEndEvent(tool_call_id=tool_call_id),
    ]
    message = AssistantMessage(
        id=tool_call_id,
        tool_calls=[
            ToolCall(id=tool_call_id, function=FunctionCall(name=name, arguments=args)),
        ],
    )
    return events, message


def translate_tool_result(event: Any) -> Tuple[List[BaseEvent], Message]:
    """``agent.tool_result`` -> TOOL_CALL_RESULT (+ ToolMessage). Cloud-executed tools."""
    tool_use_id = attr(event, "tool_use_id")
    content = blocks_to_text(attr(event, "content"))
    is_error = bool(attr(event, "is_error"))
    message_id = f"{tool_use_id}-result"
    result_event = ToolCallResultEvent(
        message_id=message_id,
        tool_call_id=tool_use_id,
        content=content,
        role="tool",
    )
    message = ToolMessage(
        id=message_id,
        content=content,
        tool_call_id=tool_use_id,
        error="error" if is_error else None,
    )
    return [result_event], message


def build_interrupt(event: Any) -> Interrupt:
    """Build an AG-UI Interrupt for a permission-gated ``agent.tool_use``/``agent.mcp_tool_use``.

    The interrupt id (and tool_call_id) is the managed event id, so the client's
    ResumeEntry.interrupt_id round-trips back to the ``user.tool_confirmation`` tool_use_id.
    """
    event_id = attr(event, "id")
    name = attr(event, "name") or "unknown"
    tool_input = attr(event, "input") or {}
    mcp_server_name = attr(event, "mcp_server_name")

    metadata: dict = {"tool_name": name, "input": tool_input}
    if mcp_server_name:
        metadata["mcp_server_name"] = mcp_server_name

    return Interrupt(
        id=event_id,
        reason=INTERRUPT_REASON,
        tool_call_id=event_id,
        message=f"Approval required to run tool '{name}'.",
        response_schema={
            "type": "object",
            "properties": {
                "approved": {"type": "boolean", "description": "Whether to allow the tool call."},
                "reason": {"type": "string", "description": "Optional reason, used on denial."},
            },
            "required": ["approved"],
        },
        metadata=metadata,
    )


def tool_result_events(
    tool_call_id: str, content: str, is_error: bool = False
) -> Tuple[List[BaseEvent], Message]:
    """Build TOOL_CALL_RESULT (+ ToolMessage) for a backend-executed custom tool."""
    message_id = f"{tool_call_id}-result"
    result_event = ToolCallResultEvent(
        message_id=message_id,
        tool_call_id=tool_call_id,
        content=content,
        role="tool",
    )
    message = ToolMessage(
        id=message_id,
        content=content,
        tool_call_id=tool_call_id,
        error="error" if is_error else None,
    )
    return [result_event], message
