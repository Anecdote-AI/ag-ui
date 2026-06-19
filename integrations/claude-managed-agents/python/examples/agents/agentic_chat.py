"""Agentic chat demo.

Reuses the pre-provisioned agent (``ANTHROPIC_AGENT_ID``) if set; otherwise provisions
a simple chat agent. Plain conversation, no custom tools or shared state.
"""

from __future__ import annotations

import os

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter


def create_agentic_chat_adapter() -> ClaudeManagedAgentsAdapter:
    agent_id = os.environ.get("ANTHROPIC_AGENT_ID")
    if agent_id:
        return ClaudeManagedAgentsAdapter(
            name="agentic_chat",
            description="General purpose chat assistant (reusing the pre-provisioned agent)",
            agent_id=agent_id,
        )
    return ClaudeManagedAgentsAdapter(
        name="agentic_chat",
        description="General purpose chat assistant",
        system_prompt="You are a helpful, concise assistant.",
    )
