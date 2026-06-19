"""Multi-agent FastAPI server for the Claude Managed Agents AG-UI integration.

Mounts each demo agent as a streaming AG-UI endpoint. The browser/CopilotKit client
POSTs a RunAgentInput to a route and reads back the SSE event stream.

Run:
    ANTHROPIC_API_KEY=... ANTHROPIC_ENVIRONMENT_ID=... \
        python examples/server.py
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:  # load repo-root .env if python-dotenv is available
    from dotenv import load_dotenv

    repo_root_env = Path(__file__).resolve().parents[4] / ".env"
    if repo_root_env.exists():
        load_dotenv(repo_root_env)
    load_dotenv()  # also pick up a local .env / process env
except Exception:
    pass

from ag_ui_claude_managed_agents import add_claude_managed_agents_fastapi_endpoint

from agents.agentic_chat import create_agentic_chat_adapter
from agents.backend_tool_rendering import create_backend_tool_adapter
from agents.cloud_tools import create_cloud_tools_adapter
from agents.human_in_the_loop import create_human_in_the_loop_adapter
from agents.shared_state import create_shared_state_adapter
from agents.tool_based_generative_ui import create_tool_based_generative_ui_adapter

app = FastAPI(title="Claude Managed Agents AG-UI Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

adapters = {
    "agentic_chat": create_agentic_chat_adapter(),
    "backend_tool_rendering": create_backend_tool_adapter(),
    "cloud_tools": create_cloud_tools_adapter(),
    "shared_state": create_shared_state_adapter(),
    "human_in_the_loop": create_human_in_the_loop_adapter(),
    "tool_based_generative_ui": create_tool_based_generative_ui_adapter(),
}

for name, adapter in adapters.items():
    add_claude_managed_agents_fastapi_endpoint(app=app, adapter=adapter, path=f"/{name}")


@app.get("/health")
async def health():
    return {"status": "healthy", "agents": list(adapters.keys())}


def main() -> int:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY is required")
        return 1
    if not os.getenv("ANTHROPIC_ENVIRONMENT_ID"):
        print("Error: ANTHROPIC_ENVIRONMENT_ID is required (the managed sandbox environment)")
        return 1

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8021"))
    print(f"Claude Managed Agents server on http://{host}:{port}")
    for name in adapters:
        print(f"  POST http://{host}:{port}/{name}")
    print(f"  GET  http://{host}:{port}/health")
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
