"""Configuration constants for the Claude Managed Agents AG-UI adapter."""

from __future__ import annotations

# Anthropic Managed Agents beta header. The anthropic SDK sets this automatically
# on the beta namespace; exposed here for reference/documentation.
MANAGED_AGENTS_BETA = "managed-agents-2026-04-01"

# The pre-built cloud toolset (bash / read / write / edit / glob / grep / web_fetch /
# web_search). These execute INSIDE the managed cloud sandbox -- the adapter only
# renders their calls/results to AG-UI.
AGENT_TOOLSET_TYPE = "agent_toolset_20260401"

# Name of the internal custom tool the adapter uses to sync shared application state.
# It is a backend-executed custom tool that the adapter intercepts (never forwarded as
# a normal tool call) to emit STATE_SNAPSHOT.
STATE_MANAGEMENT_TOOL_NAME = "ag_ui_update_state"

# Reason string used on AG-UI Interrupts emitted for native tool-approval (HITL).
INTERRUPT_REASON = "tool_call"

# RUN_ERROR code emitted when a resume references an interrupt this adapter didn't issue.
UNKNOWN_INTERRUPT_CODE = "UNKNOWN_INTERRUPT"

# Default model used for agents the adapter provisions itself (when no agent_id is
# supplied). Any Claude 4.5-family-or-later model is supported by Managed Agents.
DEFAULT_MODEL = "claude-sonnet-4-6"

# Environment variables consulted for provisioning defaults.
ENV_AGENT_ID = "ANTHROPIC_AGENT_ID"
ENV_ENVIRONMENT_ID = "ANTHROPIC_ENVIRONMENT_ID"

# forwarded_props keys that may override per-run settings. Runtime controls only --
# never identity/security (system prompt, tools, environment).
ALLOWED_FORWARDED_PROPS = frozenset(
    {
        "model",  # model used when the adapter provisions its agent (first run)
        "title",  # session title (cosmetic)
    }
)
