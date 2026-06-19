"""Encoder round-trip + concurrency robustness for the adapter."""

from __future__ import annotations

import asyncio
import json

from conftest import FakeClient, agent_custom_tool_use, agent_message, idle, user_message

from ag_ui.core import (
    Interrupt,
    MessagesSnapshotEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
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
from ag_ui.encoder import EventEncoder

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter


def test_encoder_roundtrips_every_emitted_event_type():
    encoder = EventEncoder()
    events = [
        RunStartedEvent(thread_id="t", run_id="r"),
        TextMessageStartEvent(message_id="m", role="assistant"),
        TextMessageContentEvent(message_id="m", delta="hello"),
        TextMessageEndEvent(message_id="m"),
        ToolCallStartEvent(tool_call_id="c", tool_call_name="bash"),
        ToolCallArgsEvent(tool_call_id="c", delta='{"a":1}'),
        ToolCallEndEvent(tool_call_id="c"),
        ToolCallResultEvent(message_id="c-result", tool_call_id="c", content="ok", role="tool"),
        StateSnapshotEvent(snapshot={"recipe": {"title": "Pasta"}}),
        MessagesSnapshotEvent(messages=[]),
        RunFinishedEvent(thread_id="t", run_id="r"),
        RunFinishedEvent(
            thread_id="t",
            run_id="r",
            outcome=RunFinishedInterruptOutcome(
                interrupts=[Interrupt(id="Y", reason="tool_call", tool_call_id="Y", message="approve?")]
            ),
        ),
        RunErrorEvent(message="boom", code="UNKNOWN_INTERRUPT"),
    ]
    for event in events:
        encoded = encoder.encode(event)
        assert encoded.startswith("data: ")
        assert encoded.endswith("\n\n")
        payload = json.loads(encoded[len("data: "):].strip())
        assert "type" in payload


async def test_full_stream_encodes_cleanly(make_input, collect):
    client = FakeClient(
        script=[
            agent_custom_tool_use(
                "ag_ui_update_state", {"state_updates": {"x": 1}}, id="s1"
            ),
            idle("requires_action", event_ids=["s1"]),
            agent_message("done", id="m1"),
            idle("end_turn"),
        ]
    )
    adapter = ClaudeManagedAgentsAdapter(
        name="r", system_prompt="s", environment_id="env_x", enable_shared_state=True, client=client
    )
    encoder = EventEncoder()
    events = await collect(adapter, make_input(state={"x": 0}))
    # every emitted event serialises without error
    for event in events:
        assert encoder.encode(event).startswith("data: ")


async def test_concurrent_runs_on_distinct_threads_do_not_interleave_state(make_input):
    client = FakeClient(script=[agent_message("hi", id="m1"), idle("end_turn")])
    adapter = ClaudeManagedAgentsAdapter(
        name="chat", agent_id="agent_env", environment_id="env_x", client=client
    )

    async def run_one(thread_id):
        return [e async for e in adapter.run(make_input(thread_id=thread_id, run_id=thread_id))]

    results = await asyncio.gather(run_one("A"), run_one("B"), run_one("C"))

    for events in results:
        assert isinstance(events[0], RunStartedEvent)
        assert isinstance(events[-1], RunFinishedEvent)
    # three distinct threads -> three sessions
    assert len(client.created_sessions) == 3
