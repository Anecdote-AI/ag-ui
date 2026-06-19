"""Tool-based generative UI demo (frontend / client-executed tools).

The client passes its tools in `RunAgentInput.tools` (e.g. a `render_haiku` tool the UI
renders). The adapter registers them on the managed agent as custom tools. When the agent
calls one, the adapter emits the TOOL_CALL_* events and halts; the client renders the tool
and returns its result as a ToolMessage next run, which the adapter forwards to resume.

There are no backend tools here — execution happens entirely in the client.
"""

from __future__ import annotations

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter


def create_tool_based_generative_ui_adapter() -> ClaudeManagedAgentsAdapter:
    return ClaudeManagedAgentsAdapter(
        name="tool_based_generative_ui",
        description="Creative assistant that renders content through client-side tools",
        system_prompt=(
            "You are a creative assistant. When the user asks for content that one of the "
            "available tools can render (a haiku, a card, a chart, etc.), call that tool with "
            "the structured content instead of writing it as plain text. After calling the "
            "tool, give a brief one-line confirmation. If no tool fits, just answer normally."
        ),
        # Tools are provided per-run by the client via RunAgentInput.tools; no cloud toolset needed.
        use_toolset=False,
    )
