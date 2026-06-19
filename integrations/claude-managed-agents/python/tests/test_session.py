"""Unit tests for the SessionRegistry (reuse + TTL/LRU eviction)."""

from __future__ import annotations

from ag_ui_claude_managed_agents.session import SessionRegistry


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_set_and_get_reuse():
    reg = SessionRegistry()
    assert reg.get("thread-1") is None
    reg.set("thread-1", "sesn_1", agent_id="agent_1")
    assert reg.get("thread-1") == "sesn_1"
    assert len(reg) == 1


def test_clear():
    reg = SessionRegistry()
    reg.set("t", "s")
    reg.clear("t")
    assert reg.get("t") is None


def test_all_session_ids():
    reg = SessionRegistry()
    reg.set("a", "s1")
    reg.set("b", "s2")
    assert set(reg.all_session_ids()) == {"s1", "s2"}


def test_ttl_eviction():
    clock = FakeClock()
    reg = SessionRegistry(ttl_seconds=100.0, clock=clock)
    reg.set("t", "s")
    clock.advance(50)
    assert reg.get("t") == "s"  # still fresh; get() also refreshes last_used
    clock.advance(50)
    assert reg.get("t") == "s"  # refreshed at t=50, now t=100, within ttl
    clock.advance(101)
    # a set() on another thread triggers eviction of the stale entry
    reg.set("other", "s2")
    assert reg.get("t") is None
    assert reg.get("other") == "s2"


def test_lru_cap():
    clock = FakeClock()
    reg = SessionRegistry(max_sessions=2, ttl_seconds=10_000.0, clock=clock)
    reg.set("a", "sa")
    clock.advance(1)
    reg.set("b", "sb")
    clock.advance(1)
    reg.set("c", "sc")  # exceeds cap -> evicts the least-recently-used ("a")
    assert reg.get("a") is None
    assert reg.get("b") == "sb"
    assert reg.get("c") == "sc"
    assert len(reg) == 2
