"""AG-UI adapter for Anthropic Claude Managed Agents.

Wraps the stateful, server-side Managed Agents runtime
(``client.beta.{agents,sessions}``) and translates its SSE event stream into AG-UI
events. Call ``adapter.run(input_data)`` and iterate the resulting AG-UI events.

Tool model (see README):
- Core ``agent_toolset`` tools execute in the cloud sandbox; rendered as TOOL_CALL_* / _RESULT.
- Custom (backend) tools execute in THIS process: on ``agent.custom_tool_use`` the adapter runs
  the handler and replies ``user.custom_tool_result`` inline.
- Shared state is the intercepted ``ag_ui_update_state`` custom tool → STATE_SNAPSHOT.
- Frontend (client) tools (from ``RunAgentInput.tools``) are registered as custom tools on the
  agent; on call the adapter emits TOOL_CALL_* and HALTS — the client executes them and returns a
  ToolMessage next run, which the adapter forwards as ``user.custom_tool_result`` to resume.
- HITL: tools gated by an ``always_ask`` permission policy pause with ``requires_action``; the
  adapter emits an AG-UI interrupt (RUN_FINISHED interrupt outcome) and resumes from
  ``RunAgentInput.resume`` via ``user.tool_confirmation``.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple

from ag_ui.core import (
    BaseEvent,
    Interrupt,
    Message,
    MessagesSnapshotEvent,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
    RunStartedEvent,
    StateSnapshotEvent,
)

from .config import (
    AGENT_TOOLSET_TYPE,
    ALLOWED_FORWARDED_PROPS,
    DEFAULT_MODEL,
    ENV_ENVIRONMENT_ID,
    STATE_MANAGEMENT_TOOL_NAME,
    UNKNOWN_INTERRUPT_CODE,
)
from .handlers import (
    build_interrupt,
    tool_result_events,
    translate_agent_message,
    translate_tool_result,
    translate_tool_use,
)
from .session import SessionRegistry
from .types import CustomTool, CustomToolResult
from .utils import (
    agui_tool_to_custom_def,
    apply_forwarded_props,
    attr,
    compose_turn_text,
    extract_frontend_tool_names,
    extract_pending_tool_results,
    has_state,
    merge_state,
    parse_state_updates,
    resume_entry_to_confirmation,
    state_management_tool_def,
)

logger = logging.getLogger("ag_ui_claude_managed_agents")

# Managed Agents event types the adapter renders. Everything else (agent.thinking,
# session.status_running, span.*, session.thread.*, echoed user.* events, ...) is ignored.
_TOOL_USE_TYPES = frozenset({"agent.tool_use", "agent.mcp_tool_use"})
_TOOL_RESULT_TYPES = frozenset({"agent.tool_result", "agent.mcp_tool_result"})


def _error_message(event: Any) -> str:
    error = getattr(event, "error", None)
    if error is None:
        return "Managed Agents session error."
    message = getattr(error, "message", None)
    if message is None and isinstance(error, dict):
        message = error.get("message")
    return message or "Managed Agents session error."


class ClaudeManagedAgentsAdapter:
    """Translate a Managed Agents session into a stream of AG-UI events."""

    def __init__(
        self,
        name: str,
        *,
        agent_id: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        custom_tools: Optional[List[CustomTool]] = None,
        enable_shared_state: bool = False,
        use_toolset: bool = True,
        toolset_config: Optional[Dict[str, Any]] = None,
        environment_id: Optional[str] = None,
        description: str = "",
        client: Any = None,
        session_ttl_seconds: float = 1800.0,
        max_sessions: int = 1000,
    ) -> None:
        self.name = name
        self.description = description
        self._agent_id = agent_id
        self._model = model
        self._system_prompt = system_prompt
        self._enable_shared_state = enable_shared_state
        self._use_toolset = use_toolset
        self._toolset_config = toolset_config
        self._environment_id = environment_id or os.environ.get(ENV_ENVIRONMENT_ID)
        self._custom_tools: Dict[str, CustomTool] = {t.name: t for t in (custom_tools or [])}
        self._client = client
        self._sessions = SessionRegistry(ttl_seconds=session_ttl_seconds, max_sessions=max_sessions)
        # Distinct (system + tools + model) configs map to distinct managed agents, reused across threads.
        self._agents_by_signature: Dict[str, str] = {}
        self._thread_state: Dict[str, Any] = {}
        # Interrupt ids we issued per thread, to validate resume entries.
        self._pending_interrupts: Dict[str, Set[str]] = {}

    # ------------------------------------------------------------------ client

    @property
    def client(self) -> Any:
        """Lazily construct an AsyncAnthropic client so import/construct needs no key."""
        if self._client is None:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic()
        return self._client

    # --------------------------------------------------------------- provisioning

    def _build_agent_tools(self, frontend_defs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = []
        if self._use_toolset:
            toolset: Dict[str, Any] = {"type": AGENT_TOOLSET_TYPE}
            if self._toolset_config:
                toolset.update(self._toolset_config)
            tools.append(toolset)
        for tool in self._custom_tools.values():
            tools.append(tool.to_agent_tool())
        if self._enable_shared_state:
            tools.append(state_management_tool_def())
        tools.extend(frontend_defs)
        return tools

    async def _ensure_agent(
        self, frontend_defs: List[Dict[str, Any]], model_override: Optional[str]
    ) -> str:
        """Resolve the managed agent id, creating one (per config signature) if needed."""
        if self._agent_id:
            if frontend_defs:
                logger.warning(
                    "agent_id is fixed; %d frontend tool(s) cannot be registered on it",
                    len(frontend_defs),
                )
            return self._agent_id

        model = model_override or self._model or DEFAULT_MODEL
        tools = self._build_agent_tools(frontend_defs)
        signature = json.dumps(
            {"model": model, "system": self._system_prompt, "tools": tools},
            sort_keys=True,
            default=str,
        )
        cached = self._agents_by_signature.get(signature)
        if cached:
            return cached

        kwargs: Dict[str, Any] = {"name": self.name, "model": model, "tools": tools}
        if self._system_prompt is not None:
            kwargs["system"] = self._system_prompt
        if self.description:
            kwargs["description"] = self.description
        agent = await self.client.beta.agents.create(**kwargs)
        self._agents_by_signature[signature] = agent.id
        logger.debug("Created managed agent %s for %r", agent.id, self.name)
        return agent.id

    async def _ensure_session(self, thread_id: str, agent_id: str) -> str:
        existing = self._sessions.get(thread_id)
        if existing:
            return existing
        if not self._environment_id:
            raise RuntimeError(
                "No environment_id configured. Set the ANTHROPIC_ENVIRONMENT_ID "
                "environment variable or pass environment_id=... to the adapter."
            )
        session = await self.client.beta.sessions.create(
            agent=agent_id, environment_id=self._environment_id
        )
        self._sessions.set(thread_id, session.id, agent_id)
        logger.debug("Created session %s for thread %s", session.id, thread_id)
        return session.id

    # ------------------------------------------------------------------ tools/state

    async def _run_custom_tool(self, name: str, tool_input: Dict[str, Any]) -> Tuple[str, str, bool]:
        """Execute a backend custom tool. Returns (client_content, agent_content, is_error).

        A handler may return a ``CustomToolResult`` to send a rich payload to the AG-UI client
        (TOOL_CALL_RESULT) but a small ack to the managed agent (user.custom_tool_result). A plain
        value is used for both.
        """
        tool = self._custom_tools.get(name)
        if tool is None:
            message = f"No backend handler registered for custom tool '{name}'."
            return (message, message, True)
        try:
            result = tool.handler(tool_input)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, CustomToolResult):
                return (result.client_content, result.agent_content, result.is_error)
            if not isinstance(result, str):
                result = json.dumps(result, default=str)
            return (result, result, False)
        except Exception as exc:  # tool failure is reported to the agent, not fatal
            logger.exception("Custom tool %r failed", name)
            message = f"Error running tool '{name}': {exc}"
            return (message, message, True)

    def _apply_state_update(
        self, thread_id: str, tool_input: Any
    ) -> Tuple[Any, Optional[StateSnapshotEvent]]:
        """Merge an ag_ui_update_state call into thread state; return (state, snapshot?)."""
        prior = self._thread_state.get(thread_id)
        new_state = merge_state(prior, parse_state_updates(tool_input))
        self._thread_state[thread_id] = new_state
        changed = json.dumps(new_state, sort_keys=True, default=str) != json.dumps(
            prior, sort_keys=True, default=str
        )
        snapshot = StateSnapshotEvent(snapshot=new_state) if changed else None
        return new_state, snapshot

    # ------------------------------------------------------------------ run

    async def run(self, input_data: RunAgentInput) -> AsyncIterator[BaseEvent]:
        thread_id = input_data.thread_id or str(uuid.uuid4())
        run_id = input_data.run_id or str(uuid.uuid4())
        forwarded = apply_forwarded_props(
            getattr(input_data, "forwarded_props", None), ALLOWED_FORWARDED_PROPS
        )

        resume_entries = list(getattr(input_data, "resume", None) or [])
        pending_tool_results = extract_pending_tool_results(input_data)
        is_resume = bool(resume_entries or pending_tool_results)
        frontend_tool_names = extract_frontend_tool_names(input_data)
        frontend_defs = [agui_tool_to_custom_def(t) for t in (input_data.tools or [])]

        try:
            yield RunStartedEvent(thread_id=thread_id, run_id=run_id)

            # Validate resume against interrupts we issued (only if we have a record for the thread).
            if resume_entries:
                known = self._pending_interrupts.get(thread_id)
                if known is not None:
                    unknown = [
                        attr(e, "interrupt_id")
                        for e in resume_entries
                        if attr(e, "interrupt_id") not in known
                    ]
                    if unknown:
                        yield RunErrorEvent(
                            message=(
                                "Cannot resume interrupt(s) this agent did not issue: "
                                + ", ".join(str(u) for u in unknown)
                            ),
                            code=UNKNOWN_INTERRUPT_CODE,
                        )
                        return
            else:
                # A fresh user turn supersedes any pending interrupt for the thread.
                self._pending_interrupts.pop(thread_id, None)

            # AG-UI replays state each run; seed per-thread state and snapshot it.
            if has_state(input_data.state):
                self._thread_state[thread_id] = input_data.state
                yield StateSnapshotEvent(snapshot=input_data.state)
            elif thread_id not in self._thread_state:
                self._thread_state[thread_id] = input_data.state

            agent_id = await self._ensure_agent(frontend_defs, forwarded.get("model"))
            session_id = await self._ensure_session(thread_id, agent_id)

            run_messages: List[Message] = []
            events_by_id: Dict[str, Any] = {}
            pending_results: Dict[str, Tuple[str, bool]] = {}
            deferred_frontend: Set[str] = set()

            async with await self.client.beta.sessions.events.stream(session_id) as stream:
                # Send the turn: resolution events when resuming, else a fresh user message.
                if is_resume:
                    await self._send_resume(session_id, thread_id, resume_entries, pending_tool_results)
                else:
                    turn_text = compose_turn_text(
                        input_data, self._thread_state.get(thread_id), self._enable_shared_state
                    )
                    await self.client.beta.sessions.events.send(
                        session_id,
                        events=[{"type": "user.message", "content": [{"type": "text", "text": turn_text}]}],
                    )

                async for event in stream:
                    etype = getattr(event, "type", None)

                    if etype == "agent.message":
                        events, message = translate_agent_message(event)
                        for emitted in events:
                            yield emitted
                        if message is not None:
                            run_messages.append(message)

                    elif etype in _TOOL_USE_TYPES:
                        events_by_id[attr(event, "id")] = event
                        events, message = translate_tool_use(event)
                        for emitted in events:
                            yield emitted
                        run_messages.append(message)

                    elif etype in _TOOL_RESULT_TYPES:
                        events, message = translate_tool_result(event)
                        for emitted in events:
                            yield emitted
                        run_messages.append(message)

                    elif etype == "agent.custom_tool_use":
                        events_by_id[attr(event, "id")] = event
                        async for emitted in self._handle_custom_tool_use(
                            event, thread_id, frontend_tool_names, run_messages,
                            pending_results, deferred_frontend,
                        ):
                            yield emitted

                    elif etype == "session.status_idle":
                        stop_reason = getattr(event, "stop_reason", None)
                        sr_type = getattr(stop_reason, "type", None)
                        if sr_type == "requires_action":
                            interrupts, deferred_here = await self._resolve_requires_action(
                                session_id, stop_reason, events_by_id, pending_results, deferred_frontend
                            )
                            if interrupts:
                                self._pending_interrupts[thread_id] = {i.id for i in interrupts}
                                for emitted in self._finish_events(
                                    thread_id, run_id, run_messages, input_data.messages, interrupts
                                ):
                                    yield emitted
                                return
                            if deferred_here:
                                for emitted in self._finish_events(
                                    thread_id, run_id, run_messages, input_data.messages
                                ):
                                    yield emitted
                                return
                            continue  # everything resolved inline; session resumes
                        break  # end_turn / retries_exhausted -> turn complete

                    elif etype == "session.error":
                        yield RunErrorEvent(message=_error_message(event))
                        return

                    elif etype == "session.status_terminated":
                        yield RunErrorEvent(message="Managed Agents session terminated.")
                        return

                    # else: ignore non-content events.

            # Normal completion (resume entries fully resolved → clear pending interrupts).
            if is_resume and resume_entries:
                self._pending_interrupts.pop(thread_id, None)
            for emitted in self._finish_events(thread_id, run_id, run_messages, input_data.messages):
                yield emitted

        except Exception as exc:  # surface any failure as a terminal RUN_ERROR
            logger.exception("Managed Agents run failed")
            yield RunErrorEvent(message=str(exc))

    # ------------------------------------------------------------------ run helpers

    async def _send_resume(
        self,
        session_id: str,
        thread_id: str,
        resume_entries: List[Any],
        pending_tool_results: List[Tuple[str, str, bool]],
    ) -> None:
        """Resume a paused session: tool confirmations (HITL) + frontend tool results."""
        for entry in resume_entries:
            tool_use_id = attr(entry, "interrupt_id")
            result, deny_message = resume_entry_to_confirmation(entry)
            event: Dict[str, Any] = {
                "type": "user.tool_confirmation",
                "tool_use_id": tool_use_id,
                "result": result,
            }
            if result == "deny" and deny_message:
                event["deny_message"] = deny_message
            await self.client.beta.sessions.events.send(session_id, events=[event])
        if resume_entries:
            self._pending_interrupts.pop(thread_id, None)

        for tool_call_id, content, is_error in pending_tool_results:
            await self.client.beta.sessions.events.send(
                session_id,
                events=[
                    {
                        "type": "user.custom_tool_result",
                        "custom_tool_use_id": tool_call_id,
                        "content": [{"type": "text", "text": content}],
                        "is_error": is_error,
                    }
                ],
            )

    async def _handle_custom_tool_use(
        self,
        event: Any,
        thread_id: str,
        frontend_tool_names: Set[str],
        run_messages: List[Message],
        pending_results: Dict[str, Tuple[str, bool]],
        deferred_frontend: Set[str],
    ) -> AsyncIterator[BaseEvent]:
        """Render/execute a custom tool: state (intercept) | frontend (halt) | backend (inline)."""
        event_id = attr(event, "id")
        name = attr(event, "name") or ""
        tool_input = attr(event, "input") or {}

        # Shared-state tool: intercept, emit a snapshot, ack so the session continues.
        if name == STATE_MANAGEMENT_TOOL_NAME:
            _, snapshot = self._apply_state_update(thread_id, tool_input)
            if snapshot is not None:
                yield snapshot
            pending_results[event_id] = ("State updated.", False)
            return

        # Render the tool call (frontend and backend tools are both shown to the UI).
        events, message = translate_tool_use(event)
        for emitted in events:
            yield emitted
        run_messages.append(message)

        # Frontend (client-executed) tool: halt — the client runs it and returns a result next run.
        if name in frontend_tool_names:
            deferred_frontend.add(event_id)
            return

        # Backend tool: run our handler inline. The client (TOOL_CALL_RESULT) gets the rich
        # payload; the managed agent (user.custom_tool_result) gets the ack — see CustomToolResult.
        if name in self._custom_tools:
            client_content, agent_content, is_error = await self._run_custom_tool(name, tool_input)
            result_events, result_message = tool_result_events(event_id, client_content, is_error)
            for emitted in result_events:
                yield emitted
            run_messages.append(result_message)
            pending_results[event_id] = (agent_content, is_error)
            return

        # Unknown custom tool (on the agent, but no handler and not declared this run): defer to client.
        logger.warning(
            "custom tool %r has no backend handler and was not provided as a frontend tool; "
            "deferring to the client",
            name,
        )
        deferred_frontend.add(event_id)

    async def _resolve_requires_action(
        self,
        session_id: str,
        stop_reason: Any,
        events_by_id: Dict[str, Any],
        pending_results: Dict[str, Tuple[str, bool]],
        deferred_frontend: Set[str],
    ) -> Tuple[List[Interrupt], bool]:
        """Resolve a requires_action batch.

        Sends results for inline-resolvable events (state/backend). Returns
        (interrupts, has_deferred): interrupts for permission-gated tool calls (HITL), and whether
        any frontend/unknown tools are awaiting the client (the run must then halt).
        """
        event_ids = getattr(stop_reason, "event_ids", None) or []
        interrupts: List[Interrupt] = []
        has_deferred = False

        for event_id in event_ids:
            if event_id in pending_results:
                content, is_error = pending_results.pop(event_id)
                await self.client.beta.sessions.events.send(
                    session_id,
                    events=[
                        {
                            "type": "user.custom_tool_result",
                            "custom_tool_use_id": event_id,
                            "content": [{"type": "text", "text": content}],
                            "is_error": is_error,
                        }
                    ],
                )
            elif event_id in deferred_frontend:
                has_deferred = True
            else:
                event = events_by_id.get(event_id)
                etype = getattr(event, "type", None) if event is not None else None
                if etype in _TOOL_USE_TYPES:
                    interrupts.append(build_interrupt(event))
                else:
                    # Unknown blocking event — let the client resolve it.
                    has_deferred = True

        return interrupts, has_deferred

    def _finish_events(
        self,
        thread_id: str,
        run_id: str,
        run_messages: List[Message],
        input_messages: Optional[List[Message]],
        interrupts: Optional[List[Interrupt]] = None,
    ) -> List[BaseEvent]:
        """MESSAGES_SNAPSHOT (if any) + terminal RUN_FINISHED (with optional interrupt outcome)."""
        events: List[BaseEvent] = []
        if run_messages:
            events.append(
                MessagesSnapshotEvent(messages=list(input_messages or []) + run_messages)
            )
        if interrupts:
            events.append(
                RunFinishedEvent(
                    thread_id=thread_id,
                    run_id=run_id,
                    outcome=RunFinishedInterruptOutcome(interrupts=interrupts),
                )
            )
        else:
            events.append(RunFinishedEvent(thread_id=thread_id, run_id=run_id))
        return events

    # ------------------------------------------------------------------ control

    async def interrupt(self, thread_id: Optional[str] = None) -> None:
        """Send ``user.interrupt`` to a thread's session (or all known sessions)."""
        if thread_id is not None:
            session_id = self._sessions.get(thread_id)
            session_ids = [session_id] if session_id else []
        else:
            session_ids = self._sessions.all_session_ids()
        for session_id in session_ids:
            try:
                await self.client.beta.sessions.events.send(
                    session_id, events=[{"type": "user.interrupt"}]
                )
            except Exception:
                logger.warning("interrupt failed for session %s", session_id)

    def clear_session(self, thread_id: str) -> None:
        self._sessions.clear(thread_id)
        self._thread_state.pop(thread_id, None)
        self._pending_interrupts.pop(thread_id, None)
