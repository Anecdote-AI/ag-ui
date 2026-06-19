"""Session registry: AG-UI ``thread_id`` -> a persistent Managed Agents ``session_id``.

Managed Agents sessions are stateful server-side (conversation history, sandbox
filesystem). So this is a lightweight in-memory index -- NOT a worker pool. The first
turn for a thread creates a session; subsequent turns reuse it. Idle entries are
evicted by TTL and an LRU cap so the registry doesn't grow unbounded.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass
class _SessionEntry:
    session_id: str
    agent_id: Optional[str]
    last_used: float


class SessionRegistry:
    def __init__(
        self,
        *,
        ttl_seconds: float = 1800.0,
        max_sessions: int = 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl_seconds
        self._max = max_sessions
        self._clock = clock
        self._entries: Dict[str, _SessionEntry] = {}

    def get(self, thread_id: str) -> Optional[str]:
        """Return the session_id for a thread (touching its last-used time), or None."""
        entry = self._entries.get(thread_id)
        if entry is None:
            return None
        entry.last_used = self._clock()
        return entry.session_id

    def set(self, thread_id: str, session_id: str, agent_id: Optional[str] = None) -> None:
        self._entries[thread_id] = _SessionEntry(session_id, agent_id, self._clock())
        self._evict()

    def clear(self, thread_id: str) -> None:
        self._entries.pop(thread_id, None)

    def all_session_ids(self) -> List[str]:
        return [e.session_id for e in self._entries.values()]

    def __len__(self) -> int:
        return len(self._entries)

    def _evict(self) -> None:
        now = self._clock()
        # TTL: drop entries idle longer than the TTL.
        stale = [tid for tid, e in self._entries.items() if now - e.last_used > self._ttl]
        for tid in stale:
            del self._entries[tid]
        # LRU cap: drop the oldest entries until under the limit.
        if len(self._entries) > self._max:
            ordered = sorted(self._entries.items(), key=lambda kv: kv[1].last_used)
            for tid, _ in ordered:
                if len(self._entries) <= self._max:
                    break
                del self._entries[tid]
