"""FastAPI mount helper for the Claude Managed Agents adapter.

Mirrors ``claude-agent-sdk``'s ``add_claude_fastapi_endpoint``: reads the ``Accept``
header, builds an ``EventEncoder``, streams ``adapter.run(input_data)`` as SSE, and
adds a health check.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from ag_ui.core import RunAgentInput
from ag_ui.encoder import EventEncoder

from .adapter import ClaudeManagedAgentsAdapter


def add_claude_managed_agents_fastapi_endpoint(
    app: FastAPI, adapter: ClaudeManagedAgentsAdapter, path: str = "/"
) -> None:
    """Mount a Claude Managed Agents agent as a streaming AG-UI endpoint."""

    @app.post(path)
    async def claude_managed_agents_endpoint(input_data: RunAgentInput, request: Request):
        accept_header = request.headers.get("accept")
        encoder = EventEncoder(accept=accept_header)

        async def event_generator():
            async for event in adapter.run(input_data):
                yield encoder.encode(event)

        return StreamingResponse(event_generator(), media_type=encoder.get_content_type())

    @app.get(f"{path}/health")
    def health():
        return {"status": "ok", "agent": {"name": adapter.name}}
