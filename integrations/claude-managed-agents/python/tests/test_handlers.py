"""Unit tests for per-event translation in handlers.py."""

from __future__ import annotations

import json

from conftest import agent_custom_tool_use, agent_message, agent_tool_result, agent_tool_use

from ag_ui.core import (
    AssistantMessage,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
    ToolMessage,
)

from ag_ui.core import Interrupt

from ag_ui_claude_managed_agents.handlers import (
    build_interrupt,
    tool_result_events,
    translate_agent_message,
    translate_tool_result,
    translate_tool_use,
)


def test_translate_agent_message():
    events, message = translate_agent_message(agent_message("Hello world", id="m1"))
    assert [type(e) for e in events] == [
        TextMessageStartEvent,
        TextMessageContentEvent,
        TextMessageEndEvent,
    ]
    assert events[0].message_id == "m1"
    assert events[0].role == "assistant"
    assert events[1].delta == "Hello world"
    assert isinstance(message, AssistantMessage)
    assert message.content == "Hello world"


def test_translate_agent_message_empty_is_skipped():
    events, message = translate_agent_message(agent_message("", id="m2"))
    assert events == []
    assert message is None


def test_translate_tool_use():
    events, message = translate_tool_use(agent_tool_use("bash", {"command": "ls"}, id="t1"))
    assert [type(e) for e in events] == [ToolCallStartEvent, ToolCallArgsEvent, ToolCallEndEvent]
    assert events[0].tool_call_id == "t1"
    assert events[0].tool_call_name == "bash"
    assert json.loads(events[1].delta) == {"command": "ls"}
    assert isinstance(message, AssistantMessage)
    assert message.tool_calls[0].function.name == "bash"
    assert json.loads(message.tool_calls[0].function.arguments) == {"command": "ls"}


def test_translate_tool_use_custom_event_shape():
    # custom_tool_use has the same fields the renderer needs (id/name/input)
    events, _ = translate_tool_use(agent_custom_tool_use("get_weather", {"location": "SF"}, id="c1"))
    assert events[0].tool_call_name == "get_weather"
    assert events[0].tool_call_id == "c1"


def test_translate_tool_result():
    events, message = translate_tool_result(agent_tool_result("t1", "file.txt"))
    assert len(events) == 1
    assert isinstance(events[0], ToolCallResultEvent)
    assert events[0].tool_call_id == "t1"
    assert events[0].content == "file.txt"
    assert events[0].role == "tool"
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "t1"
    assert message.error is None


def test_translate_tool_result_error_flag():
    _, message = translate_tool_result(agent_tool_result("t2", "boom", is_error=True))
    assert message.error == "error"


def test_tool_result_events_for_custom_tool():
    events, message = tool_result_events("c1", "Sunny, 21C", is_error=False)
    assert isinstance(events[0], ToolCallResultEvent)
    assert events[0].tool_call_id == "c1"
    assert events[0].content == "Sunny, 21C"
    assert message.tool_call_id == "c1"


def test_build_interrupt_from_tool_use():
    interrupt = build_interrupt(agent_tool_use("write", {"path": "f.txt"}, id="Y"))
    assert isinstance(interrupt, Interrupt)
    assert interrupt.id == "Y"
    assert interrupt.tool_call_id == "Y"
    assert interrupt.reason == "tool_call"
    assert interrupt.metadata["tool_name"] == "write"
    assert interrupt.metadata["input"] == {"path": "f.txt"}
    assert interrupt.response_schema["required"] == ["approved"]


def test_build_interrupt_from_mcp_tool_use():
    from conftest import ev

    mcp = ev("agent.mcp_tool_use", id="M1", name="list_issues", input={"repo": "x"}, mcp_server_name="github")
    interrupt = build_interrupt(mcp)
    assert interrupt.id == "M1"
    assert interrupt.metadata["mcp_server_name"] == "github"
