"""Adapter-specific types for the Claude Managed Agents AG-UI integration.

Protocol types come from ``ag_ui.core``; only adapter-local types live here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Union

# A custom-tool handler runs in OUR backend (not the cloud sandbox, not the browser).
# It receives the tool input dict and returns a result. The result may be a plain string
# (serialised as needed), a JSON-serialisable value, or a ``CustomToolResult`` (to send a
# different payload to the AG-UI client than the ack returned to the managed agent),
# sync or async.
CustomToolHandler = Callable[[Dict[str, Any]], Union[Any, Awaitable[Any]]]


@dataclass
class CustomToolResult:
    """Split result for a client-executed custom tool.

    Lets a handler send a rich payload to the AG-UI client (the ``TOOL_CALL_RESULT``
    content — e.g. an A2UI ``a2ui_operations`` envelope the canvas renders) while sending
    a small acknowledgement back to the managed agent (the ``user.custom_tool_result``
    content that unpauses the session). When a handler returns a plain value instead, the
    adapter uses it for both.
    """

    client_content: str
    agent_content: str = "ok"
    is_error: bool = False


@dataclass
class CustomTool:
    """A backend-executed custom tool exposed to the managed agent.

    The managed agent emits ``agent.custom_tool_use`` and the session pauses; the
    adapter runs ``handler`` in-process and returns the result via
    ``user.custom_tool_result``, then the session continues.
    """

    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: CustomToolHandler

    def to_agent_tool(self) -> Dict[str, Any]:
        """Render as a Managed Agents ``custom`` tool definition for ``agents.create``."""
        return {
            "type": "custom",
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
