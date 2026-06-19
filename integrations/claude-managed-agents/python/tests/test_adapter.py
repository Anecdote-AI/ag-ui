"""Event-sequencing / lifecycle tests for ClaudeManagedAgentsAdapter.

Drives the adapter against a fake AsyncAnthropic client with scripted event streams
(see conftest) and asserts the emitted AG-UI event stream and the events sent back.
"""

from __future__ import annotations

import json

import pytest

from conftest import (
    FakeClient,
    agent_custom_tool_use,
    agent_message,
    agent_tool_result,
    agent_tool_use,
    frontend_tool,
    idle,
    resume_entry,
    session_error,
    tool_message,
    user_message,
)

from ag_ui.core import (
    MessagesSnapshotEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StateSnapshotEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallArgsEvent,
    ToolCallEndEvent,
    ToolCallResultEvent,
    ToolCallStartEvent,
)

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter, CustomTool, CustomToolResult


def of_type(events, cls):
    return [e for e in events if isinstance(e, cls)]


# ----------------------------------------------------------------- basic chat

async def test_basic_chat_lifecycle(make_input, collect):
    client = FakeClient(script=[agent_message("Hi there!", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="chat", agent_id="agent_env", environment_id="env_x", client=client
    )

    events = await collect(adapter, make_input())

    assert isinstance(events[0], RunStartedEvent)
    assert isinstance(events[-1], RunFinishedEvent)
    assert events[0].thread_id == "thread-1"
    assert events[0].run_id == "run-1"

    texts = of_type(events, TextMessageContentEvent)
    assert len(texts) == 1 and texts[0].delta == "Hi there!"
    # full open/close triple
    assert [type(e).__name__ for e in events if isinstance(e, (TextMessageStartEvent, TextMessageContentEvent, TextMessageEndEvent))] == [
        "TextMessageStartEvent",
        "TextMessageContentEvent",
        "TextMessageEndEvent",
    ]
    # reused the pre-provisioned agent: no agent created, exactly one session created
    assert client.created_agents == []
    assert len(client.created_sessions) == 1
    assert client.created_sessions[0]["agent"] == "agent_env"
    # the user message was sent
    sent_types = [s["type"] for s in client.sent]
    assert "user.message" in sent_types


async def test_creates_agent_from_spec_when_no_agent_id(make_input, collect):
    client = FakeClient(script=[agent_message("ok", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="spec_agent",
        model="claude-sonnet-4-6",
        system_prompt="You are helpful.",
        environment_id="env_x",
        client=client,
    )

    await collect(adapter, make_input())

    assert len(client.created_agents) == 1
    created = client.created_agents[0]
    assert created["name"] == "spec_agent"
    assert created["model"] == "claude-sonnet-4-6"
    assert created["system"] == "You are helpful."
    # default cloud toolset is included
    assert any(t.get("type") == "agent_toolset_20260401" for t in created["tools"])


# -------------------------------------------------------- core (cloud) tools

async def test_core_tool_use_and_result_rendered(make_input, collect):
    client = FakeClient(
        script=[
            agent_tool_use("bash", {"command": "ls"}, id="t1"),
            agent_tool_result("t1", "file.txt"),
            agent_message("Listed the files.", id="m1"),
            idle("end_turn"),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="cloud", agent_id="agent_env", environment_id="env_x", client=client
    )

    events = await collect(adapter, make_input())

    starts = of_type(events, ToolCallStartEvent)
    assert starts and starts[0].tool_call_name == "bash" and starts[0].tool_call_id == "t1"
    args = of_type(events, ToolCallArgsEvent)
    assert json.loads(args[0].delta) == {"command": "ls"}
    assert of_type(events, ToolCallEndEvent)
    results = of_type(events, ToolCallResultEvent)
    assert results and results[0].tool_call_id == "t1" and results[0].content == "file.txt"
    # the runtime executes core tools in the cloud -> we never send a tool result back
    assert [s for s in client.sent if s["type"] == "user.custom_tool_result"] == []


# ------------------------------------------------- custom (backend) tools

async def test_custom_backend_tool_executed_and_result_returned(make_input, collect):
    calls = {}

    def weather_handler(tool_input):
        calls["input"] = tool_input
        return "Sunny, 21C"

    client = FakeClient(
        script=[
            agent_custom_tool_use("get_weather", {"location": "SF"}, id="c1"),
            idle("requires_action", event_ids=["c1"]),
            agent_message("It's sunny in SF.", id="m1"),
            idle("end_turn"),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="weather",
        system_prompt="weather agent",
        environment_id="env_x",
        custom_tools=[
            CustomTool(
                name="get_weather",
                description="Get weather",
                input_schema={"type": "object", "properties": {"location": {"type": "string"}}},
                handler=weather_handler,
            )
        ],
        client=client,
    )

    events = await collect(adapter, make_input())

    # handler ran in our backend
    assert calls["input"] == {"location": "SF"}
    # tool call rendered + result rendered
    starts = of_type(events, ToolCallStartEvent)
    assert any(s.tool_call_name == "get_weather" for s in starts)
    results = of_type(events, ToolCallResultEvent)
    assert any(r.content == "Sunny, 21C" and r.tool_call_id == "c1" for r in results)
    # result was sent back to the runtime to unblock the session
    tool_results = [s for s in client.sent if s["type"] == "user.custom_tool_result"]
    assert len(tool_results) == 1
    assert tool_results[0]["custom_tool_use_id"] == "c1"
    assert tool_results[0]["content"][0]["text"] == "Sunny, 21C"
    assert tool_results[0]["is_error"] is False
    # agent was created with the custom tool defined on it
    created = client.created_agents[0]
    assert any(t.get("name") == "get_weather" for t in created["tools"])
    assert isinstance(events[-1], RunFinishedEvent)


async def test_custom_tool_handler_error_is_surfaced_not_fatal(make_input, collect):
    def boom(tool_input):
        raise ValueError("kaboom")

    client = FakeClient(
        script=[
            agent_custom_tool_use("do_thing", {}, id="c1"),
            idle("requires_action", event_ids=["c1"]),
            agent_message("handled", id="m1"),
            idle("end_turn"),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="t",
        system_prompt="s",
        environment_id="env_x",
        custom_tools=[CustomTool(name="do_thing", description="d", input_schema={"type": "object"}, handler=boom)],
        client=client,
    )

    events = await collect(adapter, make_input())

    # run still finishes; error reported as a tool result with is_error
    assert isinstance(events[-1], RunFinishedEvent)
    tool_results = [s for s in client.sent if s["type"] == "user.custom_tool_result"]
    assert tool_results[0]["is_error"] is True
    assert "kaboom" in tool_results[0]["content"][0]["text"]


# ---------------------------------------------------------------- shared state

async def test_shared_state_snapshot_on_update(make_input, collect):
    client = FakeClient(
        script=[
            agent_custom_tool_use(
                "ag_ui_update_state",
                {"state_updates": {"recipe": {"title": "Pasta", "servings": 2}}},
                id="s1",
            ),
            idle("requires_action", event_ids=["s1"]),
            agent_message("Updated the recipe.", id="m1"),
            idle("end_turn"),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="recipe",
        system_prompt="recipe agent",
        environment_id="env_x",
        enable_shared_state=True,
        client=client,
    )

    inp = make_input(
        messages=[user_message("make it pasta")],
        state={"recipe": {"title": "Old"}},
    )
    events = await collect(adapter, inp)

    snapshots = of_type(events, StateSnapshotEvent)
    # initial snapshot (from input.state) + the update snapshot
    assert len(snapshots) == 2
    assert snapshots[0].snapshot == {"recipe": {"title": "Old"}}
    assert snapshots[-1].snapshot == {"recipe": {"title": "Pasta", "servings": 2}}

    # the state tool is intercepted: NOT rendered as a tool call
    starts = of_type(events, ToolCallStartEvent)
    assert all(s.tool_call_name != "ag_ui_update_state" for s in starts)

    # an ack result was sent so the session continues
    acks = [s for s in client.sent if s["type"] == "user.custom_tool_result"]
    assert len(acks) == 1 and acks[0]["custom_tool_use_id"] == "s1"
    # the agent was provisioned with the state tool
    created = client.created_agents[0]
    assert any(t.get("name") == "ag_ui_update_state" for t in created["tools"])


async def test_shared_state_initial_snapshot_only_when_state_present(make_input, collect):
    client = FakeClient(script=[agent_message("hi", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="r", system_prompt="s", environment_id="env_x", enable_shared_state=True, client=client
    )
    events = await collect(adapter, make_input(state=None))
    assert of_type(events, StateSnapshotEvent) == []


# ------------------------------------------------------------------- errors

async def test_session_error_emits_run_error_and_no_finish(make_input, collect):
    client = FakeClient(script=[session_error("model overloaded")])
    adapter = ClaudeManagedAgentsAdapter(
        name="e", agent_id="agent_env", environment_id="env_x", client=client
    )

    events = await collect(adapter, make_input())

    errors = of_type(events, RunErrorEvent)
    assert len(errors) == 1 and errors[0].message == "model overloaded"
    assert of_type(events, RunFinishedEvent) == []


async def test_missing_environment_id_raises_into_run_error(make_input, collect):
    client = FakeClient(script=[agent_message("hi", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(name="e", agent_id="agent_env", environment_id=None, client=client)
    # ensure the env var default doesn't accidentally satisfy it
    adapter._environment_id = None  # noqa: SLF001 - explicit for the test

    events = await collect(adapter, make_input())
    errors = of_type(events, RunErrorEvent)
    assert len(errors) == 1
    assert "environment_id" in errors[0].message


# --------------------------------------------------------------- session reuse

async def test_session_reused_across_runs_on_same_thread(make_input, collect):
    client = FakeClient(script=[agent_message("hi", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="chat", agent_id="agent_env", environment_id="env_x", client=client
    )

    await collect(adapter, make_input(thread_id="thread-A", run_id="r1"))
    await collect(adapter, make_input(thread_id="thread-A", run_id="r2"))

    # only one session created for the thread; reused on the second run
    assert len(client.created_sessions) == 1


async def test_distinct_threads_get_distinct_sessions(make_input, collect):
    client = FakeClient(script=[agent_message("hi", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="chat", agent_id="agent_env", environment_id="env_x", client=client
    )

    await collect(adapter, make_input(thread_id="thread-A", run_id="r1"))
    await collect(adapter, make_input(thread_id="thread-B", run_id="r2"))

    assert len(client.created_sessions) == 2


# --------------------------------------------------------------- messages snapshot

async def test_messages_snapshot_includes_input_and_run_messages(make_input, collect):
    client = FakeClient(script=[agent_message("response text", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="chat", agent_id="agent_env", environment_id="env_x", client=client
    )

    events = await collect(adapter, make_input(messages=[user_message("question", id="u1")]))

    snaps = of_type(events, MessagesSnapshotEvent)
    assert len(snaps) == 1
    roles = [m.role for m in snaps[0].messages]
    assert roles == ["user", "assistant"]


async def test_interrupt_sends_user_interrupt(make_input, collect):
    client = FakeClient(script=[agent_message("hi", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="chat", agent_id="agent_env", environment_id="env_x", client=client
    )
    await collect(adapter, make_input(thread_id="thread-A"))
    await adapter.interrupt("thread-A")
    assert any(s["type"] == "user.interrupt" for s in client.sent)


async def test_custom_tool_result_splits_client_payload_from_agent_ack(make_input, collect):
    # A handler returning CustomToolResult sends a rich payload to the AG-UI client
    # (TOOL_CALL_RESULT) but a small ack back to the managed agent (user.custom_tool_result).
    client_payload = '{"a2ui_operations": [{"version": "v0.9", "createSurface": {"surfaceId": "s1"}}]}'

    def render_handler(tool_input):
        return CustomToolResult(client_content=client_payload, agent_content="rendered")

    client = FakeClient(
        script=[
            agent_custom_tool_use("render_a2ui", {"surfaceId": "s1", "components": []}, id="r1"),
            idle("requires_action", event_ids=["r1"]),
            agent_message("done", id="m1"),
            idle("end_turn"),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="render",
        system_prompt="render agent",
        environment_id="env_x",
        custom_tools=[
            CustomTool("render_a2ui", "render", {"type": "object"}, render_handler)
        ],
        client=client,
    )

    events = await collect(adapter, make_input())

    # client (canvas) gets the a2ui_operations payload
    results = of_type(events, ToolCallResultEvent)
    assert any(r.content == client_payload and r.tool_call_id == "r1" for r in results)
    # managed agent gets only the tiny ack
    acks = [s for s in client.sent if s["type"] == "user.custom_tool_result"]
    assert len(acks) == 1
    assert acks[0]["custom_tool_use_id"] == "r1"
    assert acks[0]["content"][0]["text"] == "rendered"
    assert acks[0]["is_error"] is False
    assert isinstance(events[-1], RunFinishedEvent)


# ----------------------------------------------------------- frontend (client) tools

async def test_frontend_tool_halts_and_is_registered_on_agent(make_input, collect):
    client = FakeClient(
        script=[
            agent_custom_tool_use("generate_haiku", {"topic": "spring"}, id="F1"),
            idle("requires_action", event_ids=["F1"]),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="genui", system_prompt="haiku agent", environment_id="env_x", client=client
    )

    events = await collect(adapter, make_input(tools=[frontend_tool("generate_haiku")]))

    # the call is rendered to the client
    starts = of_type(events, ToolCallStartEvent)
    assert any(s.tool_call_name == "generate_haiku" and s.tool_call_id == "F1" for s in starts)
    # we do NOT execute it: no result sent back to the runtime
    assert [s for s in client.sent if s["type"] == "user.custom_tool_result"] == []
    # run halts with a plain RUN_FINISHED (no interrupt outcome)
    assert isinstance(events[-1], RunFinishedEvent)
    assert events[-1].outcome is None
    # the frontend tool was registered on the agent at creation
    created = client.created_agents[0]
    assert any(t.get("type") == "custom" and t.get("name") == "generate_haiku" for t in created["tools"])


async def test_frontend_tool_resume_forwards_tool_result(make_input, collect):
    client = FakeClient(script=[agent_message("Rendered the haiku!", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="genui", system_prompt="haiku agent", environment_id="env_x", client=client
    )

    # next run: the client returns the frontend tool's result as a trailing ToolMessage
    inp = make_input(
        tools=[frontend_tool("generate_haiku")],
        messages=[user_message("write a haiku"), tool_message("F1", "<haiku-card/>")],
    )
    events = await collect(adapter, inp)

    sent = client.sent
    # the tool result is forwarded to resume the paused session
    tool_results = [s for s in sent if s["type"] == "user.custom_tool_result"]
    assert len(tool_results) == 1
    assert tool_results[0]["custom_tool_use_id"] == "F1"
    assert tool_results[0]["content"][0]["text"] == "<haiku-card/>"
    # no fresh user.message is sent while resuming
    assert [s for s in sent if s["type"] == "user.message"] == []
    assert isinstance(events[-1], RunFinishedEvent)


# ---------------------------------------------------------------- HITL (interrupts)

def _hitl_adapter(client):
    return ClaudeManagedAgentsAdapter(
        name="hitl",
        system_prompt="writes files with approval",
        environment_id="env_x",
        toolset_config={"configs": [{"name": "write", "permission_policy": {"type": "always_ask"}}]},
        client=client,
    )


async def test_hitl_emits_interrupt_outcome(make_input, collect):
    client = FakeClient(
        script=[
            agent_tool_use("write", {"path": "f.txt", "content": "hi"}, id="Y"),
            idle("requires_action", event_ids=["Y"]),
        ]
    )
    adapter = _hitl_adapter(client)

    events = await collect(adapter, make_input())

    # the proposed call is rendered
    assert any(s.tool_call_name == "write" and s.tool_call_id == "Y" for s in of_type(events, ToolCallStartEvent))
    # no confirmation is sent yet
    assert [s for s in client.sent if s["type"] == "user.tool_confirmation"] == []
    # run finishes with an interrupt outcome carrying the tool call
    last = events[-1]
    assert isinstance(last, RunFinishedEvent)
    assert last.outcome is not None and last.outcome.type == "interrupt"
    assert len(last.outcome.interrupts) == 1
    interrupt = last.outcome.interrupts[0]
    assert interrupt.id == "Y" and interrupt.tool_call_id == "Y"
    assert interrupt.metadata["tool_name"] == "write"
    # agent provisioned with the always_ask policy
    created = client.created_agents[0]
    toolset = next(t for t in created["tools"] if t["type"] == "agent_toolset_20260401")
    assert toolset["configs"][0]["permission_policy"]["type"] == "always_ask"


async def test_hitl_resume_allow_sends_confirmation(make_input, collect):
    client = FakeClient(
        script=[agent_tool_result("Y", "wrote it"), agent_message("Done.", id="m1"), idle("end_turn")]
    )
    adapter = _hitl_adapter(client)

    events = await collect(
        adapter, make_input(resume=[resume_entry("Y", "resolved", {"approved": True})])
    )

    confirmations = [s for s in client.sent if s["type"] == "user.tool_confirmation"]
    assert len(confirmations) == 1
    assert confirmations[0]["tool_use_id"] == "Y"
    assert confirmations[0]["result"] == "allow"
    assert "deny_message" not in confirmations[0]
    assert [s for s in client.sent if s["type"] == "user.message"] == []
    assert isinstance(events[-1], RunFinishedEvent)


async def test_hitl_resume_deny_sends_deny_with_message(make_input, collect):
    client = FakeClient(script=[agent_message("Skipped.", id="m1"), idle("end_turn")])
    adapter = _hitl_adapter(client)

    await collect(
        adapter,
        make_input(resume=[resume_entry("Y", "resolved", {"approved": False, "reason": "not allowed"})]),
    )

    confirmations = [s for s in client.sent if s["type"] == "user.tool_confirmation"]
    assert confirmations[0]["result"] == "deny"
    assert confirmations[0]["deny_message"] == "not allowed"


async def test_hitl_resume_cancelled_denies(make_input, collect):
    client = FakeClient(script=[agent_message("Cancelled.", id="m1"), idle("end_turn")])
    adapter = _hitl_adapter(client)

    await collect(adapter, make_input(resume=[resume_entry("Y", "cancelled")]))

    confirmations = [s for s in client.sent if s["type"] == "user.tool_confirmation"]
    assert confirmations[0]["result"] == "deny"


async def test_unknown_interrupt_resume_errors(make_input, collect):
    client = FakeClient(script=[])
    adapter = _hitl_adapter(client)
    # the adapter has a record of issued interrupts for this thread, but not "Z"
    adapter._pending_interrupts["thread-1"] = {"Y"}  # noqa: SLF001

    events = await collect(adapter, make_input(resume=[resume_entry("Z", "resolved", {"approved": True})]))

    errors = of_type(events, RunErrorEvent)
    assert len(errors) == 1 and errors[0].code == "UNKNOWN_INTERRUPT"
    assert of_type(events, RunFinishedEvent) == []
    # nothing was sent to the runtime
    assert client.sent == []


async def test_hitl_interrupt_then_resume_round_trip(make_input, collect):
    # run 1: agent proposes a gated tool -> interrupt
    client = FakeClient(
        script=[agent_tool_use("write", {"path": "f.txt"}, id="Y"), idle("requires_action", event_ids=["Y"])]
    )
    adapter = _hitl_adapter(client)
    run1 = await collect(adapter, make_input(run_id="r1"))
    assert run1[-1].outcome.type == "interrupt"
    assert adapter._pending_interrupts["thread-1"] == {"Y"}  # noqa: SLF001

    # run 2: resume approves -> confirmation sent, pending cleared
    client.set_script([agent_message("wrote it", id="m1"), idle("end_turn")])
    run2 = await collect(
        adapter, make_input(run_id="r2", resume=[resume_entry("Y", "resolved", {"approved": True})])
    )
    assert any(s["type"] == "user.tool_confirmation" and s["result"] == "allow" for s in client.sent)
    assert isinstance(run2[-1], RunFinishedEvent) and run2[-1].outcome is None
    assert adapter._pending_interrupts.get("thread-1") in (None, set())


async def test_mixed_requires_action_backend_resolves_frontend_halts(make_input, collect):
    def backend_handler(_):
        return "backend-done"

    client = FakeClient(
        script=[
            agent_custom_tool_use("lookup", {}, id="b1"),
            agent_custom_tool_use("render_card", {}, id="f1"),
            idle("requires_action", event_ids=["b1", "f1"]),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="mixed",
        system_prompt="mixed agent",
        environment_id="env_x",
        custom_tools=[CustomTool("lookup", "backend lookup", {"type": "object"}, backend_handler)],
        client=client,
    )

    events = await collect(adapter, make_input(tools=[frontend_tool("render_card")]))

    # both tool calls are rendered
    started = {s.tool_call_id for s in of_type(events, ToolCallStartEvent)}
    assert {"b1", "f1"} <= started
    # only the backend tool is resolved inline (one ack, for b1)
    acks = [s for s in client.sent if s["type"] == "user.custom_tool_result"]
    assert len(acks) == 1 and acks[0]["custom_tool_use_id"] == "b1"
    # the run halts (plain finish) awaiting the client's render_card result
    assert isinstance(events[-1], RunFinishedEvent) and events[-1].outcome is None
