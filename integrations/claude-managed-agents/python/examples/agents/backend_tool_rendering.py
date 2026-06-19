"""Backend tool rendering demo.

Defines a ``get_weather`` custom tool whose handler runs in THIS backend (not the cloud
sandbox, not the browser). When the agent calls it, the adapter executes the handler and
returns the result via ``user.custom_tool_result``; the call + result are rendered to the
UI as TOOL_CALL_* / TOOL_CALL_RESULT events.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from ag_ui_claude_managed_agents import ClaudeManagedAgentsAdapter, CustomTool


async def _get_weather(tool_input: Dict[str, Any]) -> str:
    """Mock weather lookup executed in the backend."""
    location = tool_input.get("location", "unknown")
    return json.dumps(
        {
            "location": location,
            "temperature": 21,
            "conditions": "sunny",
            "humidity": 50,
            "wind_speed": 10,
        }
    )


def create_backend_tool_adapter() -> ClaudeManagedAgentsAdapter:
    weather_tool = CustomTool(
        name="get_weather",
        description=(
            "Get the current weather for a location. Call this whenever the user asks "
            "about the weather. Pass the city or place name as `location`."
        ),
        input_schema={
            "type": "object",
            "properties": {"location": {"type": "string", "description": "City or location name"}},
            "required": ["location"],
        },
        handler=_get_weather,
    )
    return ClaudeManagedAgentsAdapter(
        name="backend_tool_rendering",
        description="Weather assistant with a backend-executed custom tool",
        system_prompt=(
            "You are a helpful weather assistant. When the user asks about the weather, "
            "use the get_weather tool and summarise the result for them."
        ),
        custom_tools=[weather_tool],
        use_toolset=False,  # this demo only needs the custom tool
    )
