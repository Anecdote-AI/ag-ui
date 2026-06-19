"""AG-UI integration for Anthropic Claude Managed Agents.

The adapter wraps the stateful, server-side Managed Agents runtime and streams AG-UI
events. Mount it on a FastAPI app with ``add_claude_managed_agents_fastapi_endpoint``.

Example::

    from ag_ui_claude_managed_agents import (
        ClaudeManagedAgentsAdapter,
        add_claude_managed_agents_fastapi_endpoint,
    )

    adapter = ClaudeManagedAgentsAdapter(name="my_agent", system_prompt="You are helpful.")
    add_claude_managed_agents_fastapi_endpoint(app=app, adapter=adapter, path="/my_agent")
"""

from importlib.metadata import PackageNotFoundError, version

from .adapter import ClaudeManagedAgentsAdapter
from .config import (
    AGENT_TOOLSET_TYPE,
    ALLOWED_FORWARDED_PROPS,
    DEFAULT_MODEL,
    STATE_MANAGEMENT_TOOL_NAME,
)
from .endpoint import add_claude_managed_agents_fastapi_endpoint
from .types import CustomTool, CustomToolResult

try:
    __version__ = version("ag-ui-claude-managed-agents")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "ClaudeManagedAgentsAdapter",
    "add_claude_managed_agents_fastapi_endpoint",
    "CustomTool",
    "CustomToolResult",
    "AGENT_TOOLSET_TYPE",
    "STATE_MANAGEMENT_TOOL_NAME",
    "ALLOWED_FORWARDED_PROPS",
    "DEFAULT_MODEL",
]
