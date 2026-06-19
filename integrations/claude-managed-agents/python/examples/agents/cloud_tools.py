"""Cloud tools demo.

Provisions an agent with the pre-built ``agent_toolset`` (bash / file ops / web). These
tools execute INSIDE the managed cloud sandbox; the adapter renders each tool call and
result to the UI. This is the capability unique to Managed Agents -- the agent actually
runs code in a sandbox to complete the task.
"""

from __future__ import annotations

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter


def create_cloud_tools_adapter() -> ClaudeManagedAgentsAdapter:
    return ClaudeManagedAgentsAdapter(
        name="cloud_tools",
        description="Coding/automation assistant running tools in a cloud sandbox",
        system_prompt=(
            "You are a capable automation assistant running inside a cloud sandbox. "
            "Use your tools (bash, file read/write/edit, glob, grep, web search/fetch) to "
            "actually accomplish the user's task in the sandbox, then briefly report what "
            "you did and the result."
        ),
        use_toolset=True,
    )
