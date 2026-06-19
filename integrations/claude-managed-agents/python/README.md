# ag-ui-claude-managed-agents

AG-UI integration for **Anthropic Claude Managed Agents** — the hosted, stateful agent
runtime (`client.beta.{agents,sessions}` in the `anthropic` SDK). The adapter wraps a
managed session and streams its events to the [AG-UI protocol](https://docs.ag-ui.com/),
mountable on any FastAPI app.

## Install

```bash
pip install -e .            # this package
# requires anthropic>=0.109.2 (Managed Agents beta), ag-ui-protocol, fastapi, uvicorn
```

Set credentials (the SDK sends the `managed-agents-2026-04-01` beta header automatically):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_ENVIRONMENT_ID=env_...     # a provisioned managed sandbox environment
export ANTHROPIC_AGENT_ID=agent_...         # optional: reuse a pre-provisioned agent
```

## Usage

```python
from fastapi import FastAPI
from ag_ui_claude_managed_agents import (
    ClaudeManagedAgentsAdapter,
    add_claude_managed_agents_fastapi_endpoint,
)

app = FastAPI()
adapter = ClaudeManagedAgentsAdapter(
    name="assistant",
    system_prompt="You are a helpful assistant.",
)  # creates a managed agent on first use, using ANTHROPIC_ENVIRONMENT_ID
add_claude_managed_agents_fastapi_endpoint(app, adapter, path="/assistant")
```

The client POSTs a `RunAgentInput` to `/assistant` and reads back the SSE event stream.

## How it maps to Managed Agents

| Concept | Managed Agents | AG-UI |
|---|---|---|
| Conversation | a server-side **session** (history + sandbox live server-side) | one session per `thread_id`; reused across runs |
| Turn | send only the newest `user.message` | latest message from `RunAgentInput.messages` |
| Assistant text | `agent.message` (whole blocks) | `TEXT_MESSAGE_START`/`_CONTENT`/`_END` (block-level, not token deltas) |
| Core tools (bash/file/web) | run in the **cloud sandbox** (`agent.tool_use` → `agent.tool_result`) | rendered as `TOOL_CALL_*` + `TOOL_CALL_RESULT` |
| Custom (backend) tools | run in **your backend** (`agent.custom_tool_use` → you send `user.custom_tool_result`) | `TOOL_CALL_*` + `TOOL_CALL_RESULT`, executed by the adapter's handler |
| Frontend (client) tools | from `RunAgentInput.tools`, registered as custom tools on the agent | `TOOL_CALL_*` then **halt**; resume from the client's `ToolMessage` next run → `user.custom_tool_result` |
| Shared state | no native store → the `ag_ui_update_state` custom tool | intercepted → `STATE_SNAPSHOT` |
| Human-in-the-loop | tools gated by an `always_ask` permission policy → `requires_action` | `RUN_FINISHED` **interrupt outcome**; resume via `RunAgentInput.resume` → `user.tool_confirmation` |
| Errors | `session.error` | `RUN_ERROR` |

### Tools: where they run

- **Core tools** (`agent_toolset`) run in the cloud sandbox; the adapter only renders them.
- **Custom tools** you register (`custom_tools=`) run in the adapter and reply inline. A handler may
  return a `CustomToolResult(client_content=..., agent_content=...)` to send a rich payload to the
  client (e.g. an A2UI envelope the canvas renders) while sending only a small ack to the agent.
- **Frontend tools** arrive per-run in `RunAgentInput.tools`. They're registered on the agent so it can
  call them, but the adapter does **not** execute them — it halts and the client returns the result.
- **HITL**: pass a permission policy via `toolset_config`, e.g.
  `toolset_config={"configs": [{"name": "write", "permission_policy": {"type": "always_ask"}}]}`.
  Custom tools are never permission-gated (only core/MCP tools are).

### Provisioning

Tools are defined on the **agent** (not the session). The adapter either reuses an
existing `agent_id` (e.g. `ANTHROPIC_AGENT_ID` for plain chat) or **creates an agent from
a spec** (`model` + `system_prompt` + `agent_toolset` + your `custom_tools` +
`ag_ui_update_state` when `enable_shared_state=True`) on first use, caching it for the
adapter's lifetime.

## Adapter options

| Option | Meaning |
|---|---|
| `agent_id` | Reuse an existing managed agent as-is (skips creation). |
| `model`, `system_prompt` | Used when the adapter provisions its own agent. |
| `custom_tools: list[CustomTool]` | Backend-executed tools (`name`, `description`, `input_schema`, `handler`). |
| `enable_shared_state` | Adds the `ag_ui_update_state` tool and injects current state each turn. |
| `use_toolset` | Include the cloud `agent_toolset` (default `True`). |
| `environment_id` | Managed sandbox env (defaults to `ANTHROPIC_ENVIRONMENT_ID`). |

## Examples (demo agents)

| Route | Feature |
|---|---|
| `/agentic_chat` | Plain chat (reuses `ANTHROPIC_AGENT_ID` if set) |
| `/backend_tool_rendering` | A `get_weather` custom tool executed in the backend |
| `/cloud_tools` | Core `agent_toolset` running in the cloud sandbox |
| `/shared_state` | Recipe collaboration via `ag_ui_update_state` → `STATE_SNAPSHOT` |
| `/human_in_the_loop` | `write` gated by `always_ask` → AG-UI interrupt + resume |
| `/tool_based_generative_ui` | Client tools from `RunAgentInput.tools` (halt + resume) |

```bash
cd examples
ANTHROPIC_API_KEY=... ANTHROPIC_ENVIRONMENT_ID=... python server.py   # port 8021
```

## Tests

```bash
python -m pytest            # fast unit tests (fake client, no network)
python -m pytest -m live    # live smoke test against the real API (needs ANTHROPIC_API_KEY)
```

## Out of scope

MCP servers/vaults, skills, multi-agent, outcomes (structured grading), and memory stores. The
design leaves room to add them.

## Links

- [Claude Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview)
- [AG-UI Documentation](https://docs.ag-ui.com/)
