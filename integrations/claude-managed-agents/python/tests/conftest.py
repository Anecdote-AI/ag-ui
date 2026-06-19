"""Shared fixtures and lightweight fakes for the Claude Managed Agents adapter tests.

The fake mimics the parts of ``AsyncAnthropic`` the adapter touches:
``client.beta.agents.create``, ``client.beta.sessions.create`` and
``client.beta.sessions.events.{stream,send}``. The stream yields a pre-scripted list
of event objects (simple attribute objects, like the real pydantic models); ``send``
calls are recorded so tests can assert what the adapter sent back.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from ag_ui.core import RunAgentInput


# --------------------------------------------------------------------- builders

def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def ev(type_: str, *, id: Optional[str] = None, **kwargs: Any) -> SimpleNamespace:
    """Build a fake Managed Agents stream event."""
    return SimpleNamespace(type=type_, id=id or type_.replace(".", "_"), **kwargs)


def agent_message(text: str, *, id: str = "msg-1") -> SimpleNamespace:
    return ev("agent.message", id=id, content=[text_block(text)])


def agent_tool_use(name: str, tool_input: Dict[str, Any], *, id: str = "tu-1") -> SimpleNamespace:
    return ev("agent.tool_use", id=id, name=name, input=tool_input)


def agent_tool_result(tool_use_id: str, text: str, *, is_error: bool = False) -> SimpleNamespace:
    return ev(
        "agent.tool_result",
        id=f"{tool_use_id}-res",
        tool_use_id=tool_use_id,
        content=[text_block(text)],
        is_error=is_error,
    )


def agent_custom_tool_use(name: str, tool_input: Dict[str, Any], *, id: str) -> SimpleNamespace:
    return ev("agent.custom_tool_use", id=id, name=name, input=tool_input)


def idle(stop_type: str, *, event_ids: Optional[List[str]] = None, id: str = "idle-1") -> SimpleNamespace:
    return ev(
        "session.status_idle",
        id=id,
        stop_reason=SimpleNamespace(type=stop_type, event_ids=list(event_ids or [])),
    )


def session_error(message: str, *, id: str = "err-1") -> SimpleNamespace:
    return ev("session.error", id=id, error=SimpleNamespace(message=message))


def user_message(text: str, *, id: str = "u-1") -> Dict[str, Any]:
    return {"id": id, "role": "user", "content": text}


def tool_message(tool_call_id: str, content: str, *, id: Optional[str] = None, error: Optional[str] = None) -> Dict[str, Any]:
    """A client-supplied frontend-tool result (role=="tool")."""
    msg: Dict[str, Any] = {
        "id": id or f"{tool_call_id}-tm",
        "role": "tool",
        "content": content,
        "tool_call_id": tool_call_id,
    }
    if error:
        msg["error"] = error
    return msg


def assistant_tool_call(tool_call_id: str, name: str, args: str = "{}", *, id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "id": id or f"{tool_call_id}-am",
        "role": "assistant",
        "tool_calls": [{"id": tool_call_id, "type": "function", "function": {"name": name, "arguments": args}}],
    }


def frontend_tool(name: str, *, description: str = "A client-rendered tool.") -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {}},
    }


def resume_entry(interrupt_id: str, status: str = "resolved", payload: Any = None) -> Dict[str, Any]:
    return {"interrupt_id": interrupt_id, "status": status, "payload": payload}


# ----------------------------------------------------------------- fake client

class FakeStream:
    def __init__(self, events: List[Any]) -> None:
        self._events = list(events)
        self._it = iter([])

    async def __aenter__(self) -> "FakeStream":
        self._it = iter(self._events)
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    def __aiter__(self) -> "FakeStream":
        return self

    async def __anext__(self) -> Any:
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


class FakeEventsResource:
    def __init__(self) -> None:
        self.script: List[Any] = []
        self.sent: List[Dict[str, Any]] = []
        self.stream_opens = 0

    async def stream(self, session_id: str) -> FakeStream:
        # Mirror the real async client: stream() is awaitable, returns an async CM.
        self.stream_opens += 1
        return FakeStream(self.script)

    async def send(self, session_id: str, *, events: List[Dict[str, Any]]) -> None:
        for event in events:
            self.sent.append({"session_id": session_id, **event})

    def list(self, session_id: str, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(data=[])


class FakeSessionsResource:
    def __init__(self) -> None:
        self.events = FakeEventsResource()
        self.created: List[Dict[str, Any]] = []

    async def create(self, *, agent: Any, environment_id: str, **kwargs: Any) -> SimpleNamespace:
        self.created.append({"agent": agent, "environment_id": environment_id, **kwargs})
        return SimpleNamespace(id=f"sesn_{len(self.created)}", status="idle")


class FakeAgentsResource:
    def __init__(self) -> None:
        self.created: List[Dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.created.append(kwargs)
        return SimpleNamespace(id=f"agent_{len(self.created)}", version=1)


class FakeBeta:
    def __init__(self) -> None:
        self.agents = FakeAgentsResource()
        self.sessions = FakeSessionsResource()


class FakeClient:
    """Minimal stand-in for AsyncAnthropic covering the Managed Agents surface used."""

    def __init__(self, script: Optional[List[Any]] = None) -> None:
        self.beta = FakeBeta()
        if script is not None:
            self.beta.sessions.events.script = list(script)

    # convenience accessors used by tests
    @property
    def sent(self) -> List[Dict[str, Any]]:
        return self.beta.sessions.events.sent

    @property
    def created_agents(self) -> List[Dict[str, Any]]:
        return self.beta.agents.created

    @property
    def created_sessions(self) -> List[Dict[str, Any]]:
        return self.beta.sessions.created

    def set_script(self, script: List[Any]) -> None:
        self.beta.sessions.events.script = list(script)


# --------------------------------------------------------------------- fixtures

@pytest.fixture
def make_input():
    def _make(
        *,
        thread_id: str = "thread-1",
        run_id: str = "run-1",
        messages: Optional[List[Any]] = None,
        tools: Optional[List[Any]] = None,
        state: Any = None,
        context: Optional[List[Any]] = None,
        forwarded_props: Any = None,
        resume: Optional[List[Any]] = None,
    ) -> RunAgentInput:
        return RunAgentInput(
            thread_id=thread_id,
            run_id=run_id,
            messages=messages if messages is not None else [user_message("hello")],
            tools=tools or [],
            state=state,
            context=context or [],
            forwarded_props=forwarded_props or {},
            resume=resume,
        )

    return _make


@pytest.fixture
def collect():
    async def _collect(adapter: Any, input_data: RunAgentInput) -> List[Any]:
        return [event async for event in adapter.run(input_data)]

    return _collect
