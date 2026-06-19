"""Live smoke tests against the real Claude Managed Agents API.

Skipped unless ANTHROPIC_API_KEY (and ANTHROPIC_ENVIRONMENT_ID) are set. Run with:

    python -m pytest -m live -s

These exercise the real runtime end-to-end: the async stream/send pattern, event
translation, and shared-state round-trip. They create real sessions (and, for the
state test, a real agent), which provision cloud sandboxes -- so they are slow.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Optional

import pytest

try:
    from dotenv import load_dotenv

    repo_root_env = Path(__file__).resolve().parents[4] / ".env"
    if repo_root_env.exists():
        load_dotenv(repo_root_env)
    load_dotenv()
except Exception:
    pass

from conftest import frontend_tool, resume_entry, tool_message

from ag_ui.core import (
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    StateSnapshotEvent,
    TextMessageContentEvent,
    ToolCallStartEvent,
)

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter

pytestmark = pytest.mark.live

_HAVE_CREDS = bool(os.getenv("ANTHROPIC_API_KEY") and os.getenv("ANTHROPIC_ENVIRONMENT_ID"))
skip_no_creds = pytest.mark.skipif(
    not _HAVE_CREDS, reason="ANTHROPIC_API_KEY and ANTHROPIC_ENVIRONMENT_ID required for live tests"
)

LIVE_TIMEOUT = float(os.getenv("LIVE_TIMEOUT", "300"))


def _input(
    thread_id: str,
    text: Optional[str] = None,
    *,
    run_id: Optional[str] = None,
    state=None,
    tools=None,
    resume=None,
    extra_messages=None,
) -> RunAgentInput:
    messages = []
    if text is not None:
        messages.append({"id": f"{thread_id}-u", "role": "user", "content": text})
    if extra_messages:
        messages.extend(extra_messages)
    return RunAgentInput(
        thread_id=thread_id,
        run_id=run_id or f"{thread_id}-run",
        messages=messages,
        tools=tools or [],
        state=state,
        context=[],
        forwarded_props={},
        resume=resume,
    )


async def _run(adapter: ClaudeManagedAgentsAdapter, input_data: RunAgentInput, label: str):
    events = []

    async def _drain():
        async for event in adapter.run(input_data):
            events.append(event)
            print(f"[{label}] {type(event).__name__}")

    await asyncio.wait_for(_drain(), timeout=LIVE_TIMEOUT)
    return events


@skip_no_creds
async def test_live_agentic_chat():
    agent_id = os.environ.get("ANTHROPIC_AGENT_ID")
    if agent_id:
        adapter = ClaudeManagedAgentsAdapter(name="smoke_chat", agent_id=agent_id)
    else:
        adapter = ClaudeManagedAgentsAdapter(
            name="smoke_chat", model="claude-haiku-4-5", system_prompt="You are concise."
        )

    events = await _run(
        adapter,
        _input("smoke-chat", "Reply with a short greeting. Do not use any tools."),
        "chat",
    )

    assert not any(isinstance(e, RunErrorEvent) for e in events), [
        e.message for e in events if isinstance(e, RunErrorEvent)
    ]
    assert any(isinstance(e, RunFinishedEvent) for e in events)
    text = "".join(e.delta for e in events if isinstance(e, TextMessageContentEvent))
    assert text.strip(), "expected some assistant text"
    print(f"\n[chat] assistant said: {text!r}")


@skip_no_creds
async def test_live_shared_state_update():
    adapter = ClaudeManagedAgentsAdapter(
        name="smoke_shared_state",
        model="claude-haiku-4-5",
        system_prompt=(
            "You maintain a shared recipe in application state. When asked to change the "
            "recipe, you MUST call the ag_ui_update_state tool with a state_updates object "
            "containing a 'recipe' key. Then confirm in one short sentence."
        ),
        enable_shared_state=True,
        use_toolset=False,
    )

    initial_state = {"recipe": {"title": "Plain Pasta", "ingredients": ["pasta"]}}
    events = await _run(
        adapter,
        _input(
            "smoke-state",
            "Rename the recipe to 'Spicy Pasta' and add 'chili flakes' to the ingredients. "
            "Use the ag_ui_update_state tool.",
            state=initial_state,
        ),
        "state",
    )

    assert not any(isinstance(e, RunErrorEvent) for e in events), [
        e.message for e in events if isinstance(e, RunErrorEvent)
    ]
    assert any(isinstance(e, RunFinishedEvent) for e in events)

    snapshots = [e for e in events if isinstance(e, StateSnapshotEvent)]
    assert snapshots, "expected at least the initial STATE_SNAPSHOT"
    # the update snapshot should reflect the requested change
    final = snapshots[-1].snapshot
    print(f"\n[state] final snapshot: {final!r}")
    assert isinstance(final, dict) and "recipe" in final
    recipe_text = str(final["recipe"]).lower()
    assert "spicy pasta" in recipe_text or "chili" in recipe_text, (
        "expected the recipe to reflect the requested change; "
        f"got {final['recipe']!r}"
    )


@skip_no_creds
async def test_live_human_in_the_loop_round_trip():
    adapter = ClaudeManagedAgentsAdapter(
        name="smoke_hitl",
        model="claude-haiku-4-5",
        system_prompt=(
            "You write files in the sandbox using the `write` tool when asked. After a write is "
            "approved, confirm in one short sentence."
        ),
        toolset_config={"configs": [{"name": "write", "permission_policy": {"type": "always_ask"}}]},
        use_toolset=True,
    )
    thread = "smoke-hitl"

    # Run 1: the gated write should pause as an AG-UI interrupt.
    run1 = await _run(
        adapter,
        _input(thread, "Create a file named hello.txt containing 'hi'. Use the write tool.", run_id="hitl-1"),
        "hitl-1",
    )
    assert not any(isinstance(e, RunErrorEvent) for e in run1), [
        e.message for e in run1 if isinstance(e, RunErrorEvent)
    ]
    finished = [e for e in run1 if isinstance(e, RunFinishedEvent)]
    assert finished and finished[-1].outcome is not None and finished[-1].outcome.type == "interrupt", (
        "expected an interrupt outcome from the gated write"
    )
    interrupt_id = finished[-1].outcome.interrupts[0].id
    print(f"\n[hitl] interrupt id: {interrupt_id}")

    # Run 2: approve it and expect the write to complete.
    run2 = await _run(
        adapter,
        _input(thread, run_id="hitl-2", resume=[resume_entry(interrupt_id, "resolved", {"approved": True})]),
        "hitl-2",
    )
    assert not any(isinstance(e, RunErrorEvent) for e in run2), [
        e.message for e in run2 if isinstance(e, RunErrorEvent)
    ]
    assert any(isinstance(e, RunFinishedEvent) and e.outcome is None for e in run2), (
        "expected a normal completion after approval"
    )


@skip_no_creds
async def test_live_frontend_tool_round_trip():
    adapter = ClaudeManagedAgentsAdapter(
        name="smoke_genui",
        model="claude-haiku-4-5",
        system_prompt=(
            "When the user asks for a haiku, call the `render_haiku` tool with the three lines. "
            "Do not write the haiku as plain text."
        ),
        use_toolset=False,
    )
    haiku_tool = frontend_tool("render_haiku", description="Render a haiku in the UI.")
    haiku_tool["parameters"] = {
        "type": "object",
        "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
        "required": ["lines"],
    }
    thread = "smoke-genui"

    # Run 1: the agent calls the client tool; the run halts with the tool call rendered.
    run1 = await _run(
        adapter,
        _input(thread, "Write a haiku about the sea and render it.", run_id="genui-1", tools=[haiku_tool]),
        "genui-1",
    )
    assert not any(isinstance(e, RunErrorEvent) for e in run1), [
        e.message for e in run1 if isinstance(e, RunErrorEvent)
    ]
    starts = [e for e in run1 if isinstance(e, ToolCallStartEvent) and e.tool_call_name == "render_haiku"]
    assert starts, "expected the agent to call the frontend render_haiku tool"
    tool_call_id = starts[0].tool_call_id
    # halted with a plain finish (no interrupt outcome)
    assert any(isinstance(e, RunFinishedEvent) and e.outcome is None for e in run1)
    print(f"\n[genui] frontend tool_call_id: {tool_call_id}")

    # Run 2: the client returns the tool result; the agent should wrap up.
    run2 = await _run(
        adapter,
        _input(
            thread,
            run_id="genui-2",
            tools=[haiku_tool],
            extra_messages=[tool_message(tool_call_id, "Rendered the haiku card in the UI.")],
        ),
        "genui-2",
    )
    assert not any(isinstance(e, RunErrorEvent) for e in run2), [
        e.message for e in run2 if isinstance(e, RunErrorEvent)
    ]
    assert any(isinstance(e, RunFinishedEvent) for e in run2)
