"""Human-in-the-loop demo (native tool approval → AG-UI interrupts).

The agent's `write` tool is gated by an `always_ask` permission policy. When the agent
tries to write a file, the managed session pauses; the adapter surfaces it as an AG-UI
interrupt (RUN_FINISHED with an interrupt outcome). The client approves or denies via
`RunAgentInput.resume`, and the adapter forwards a `user.tool_confirmation` to continue.
"""

from __future__ import annotations

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter


def create_human_in_the_loop_adapter() -> ClaudeManagedAgentsAdapter:
    return ClaudeManagedAgentsAdapter(
        name="human_in_the_loop",
        description="Writes files in the sandbox, but only with human approval",
        system_prompt=(
            "You are a careful automation assistant working in a cloud sandbox. When the user "
            "asks you to create or modify a file, use the `write` tool. Writing requires human "
            "approval — after it is approved, confirm what you did in one short sentence; if it "
            "is denied, acknowledge and do not retry."
        ),
        # Gate the destructive `write` tool behind human approval.
        toolset_config={"configs": [{"name": "write", "permission_policy": {"type": "always_ask"}}]},
        use_toolset=True,
    )
