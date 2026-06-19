"""Unit tests for the pure helper functions in utils.py."""

from __future__ import annotations

from conftest import frontend_tool, resume_entry, tool_message, user_message

from ag_ui_claude_managed_agents.config import STATE_MANAGEMENT_TOOL_NAME
from ag_ui_claude_managed_agents.utils import (
    agui_tool_to_custom_def,
    apply_forwarded_props,
    blocks_to_text,
    build_state_context_block,
    compose_turn_text,
    extract_frontend_tool_names,
    extract_latest_user_text,
    extract_pending_tool_results,
    has_state,
    merge_state,
    parse_state_updates,
    resume_entry_to_confirmation,
    state_management_tool_def,
)


def test_has_state():
    assert has_state({"a": 1}) is True
    assert has_state([1]) is True
    assert has_state("x") is True
    assert has_state(None) is False
    assert has_state({}) is False
    assert has_state([]) is False
    assert has_state("") is False


def test_blocks_to_text_joins_text_blocks():
    from types import SimpleNamespace

    blocks = [SimpleNamespace(type="text", text="Hello "), SimpleNamespace(type="text", text="world")]
    assert blocks_to_text(blocks) == "Hello world"
    assert blocks_to_text(None) == ""
    assert blocks_to_text([]) == ""


def test_blocks_to_text_handles_dicts_and_nontext():
    blocks = [{"type": "text", "text": "a"}, {"type": "image", "source": "x"}]
    out = blocks_to_text(blocks)
    assert out.startswith("a")
    assert "image" in out  # non-text block serialised, not dropped


def test_extract_latest_user_text_string(make_input):
    inp = make_input(messages=[user_message("first"), user_message("second")])
    assert extract_latest_user_text(inp) == "second"


def test_extract_latest_user_text_content_blocks(make_input):
    inp = make_input(messages=[{"id": "u1", "role": "user", "content": [{"type": "text", "text": "hi there"}]}])
    assert extract_latest_user_text(inp) == "hi there"


def test_extract_latest_user_text_empty(make_input):
    inp = make_input(messages=[])
    assert extract_latest_user_text(inp) == ""


def test_merge_state_shallow_dict():
    assert merge_state({"a": 1, "b": 2}, {"b": 3, "c": 4}) == {"a": 1, "b": 3, "c": 4}


def test_merge_state_replaces_non_dict():
    assert merge_state({"a": 1}, [1, 2]) == [1, 2]
    assert merge_state(None, {"a": 1}) == {"a": 1}


def test_parse_state_updates_unwraps_key():
    assert parse_state_updates({"state_updates": {"x": 1}}) == {"x": 1}


def test_parse_state_updates_passthrough_and_json_string():
    assert parse_state_updates({"x": 1}) == {"x": 1}
    assert parse_state_updates({"state_updates": '{"y": 2}'}) == {"y": 2}


def test_state_management_tool_def_shape():
    tool = state_management_tool_def()
    assert tool["type"] == "custom"
    assert tool["name"] == STATE_MANAGEMENT_TOOL_NAME
    assert "state_updates" in tool["input_schema"]["properties"]


def test_build_state_context_block_mentions_tool_and_state():
    block = build_state_context_block({"recipe": {"title": "Pasta"}})
    assert STATE_MANAGEMENT_TOOL_NAME in block
    assert "Pasta" in block


def test_compose_turn_text_injects_state_only_when_enabled(make_input):
    inp = make_input(messages=[user_message("change it")], state={"recipe": {"title": "X"}})
    with_state = compose_turn_text(inp, {"recipe": {"title": "X"}}, enable_shared_state=True)
    assert "Current Shared State" in with_state
    assert with_state.endswith("change it")

    without = compose_turn_text(inp, {"recipe": {"title": "X"}}, enable_shared_state=False)
    assert without == "change it"


def test_apply_forwarded_props_whitelist():
    allowed = {"model", "title"}
    out = apply_forwarded_props({"model": "claude-x", "title": "t", "danger": "no", "empty": None}, allowed)
    assert out == {"model": "claude-x", "title": "t"}
    assert apply_forwarded_props(None, allowed) == {}
    assert apply_forwarded_props("not-a-dict", allowed) == {}


# ----------------------------------------------------------- frontend tools / HITL helpers

def test_agui_tool_to_custom_def():
    out = agui_tool_to_custom_def(frontend_tool("generate_haiku", description="make a haiku"))
    assert out["type"] == "custom"
    assert out["name"] == "generate_haiku"
    assert out["description"] == "make a haiku"
    assert out["input_schema"] == {"type": "object", "properties": {}}


def test_agui_tool_to_custom_def_defaults_empty_schema():
    out = agui_tool_to_custom_def({"name": "x", "description": "d", "parameters": None})
    assert out["input_schema"] == {"type": "object", "properties": {}}


def test_extract_frontend_tool_names(make_input):
    inp = make_input(tools=[frontend_tool("a"), frontend_tool("b")])
    assert extract_frontend_tool_names(inp) == {"a", "b"}
    assert extract_frontend_tool_names(make_input(tools=[])) == set()


def test_extract_pending_tool_results_trailing_only(make_input):
    inp = make_input(messages=[user_message("hi"), tool_message("T1", "result-1"), tool_message("T2", "result-2", error="boom")])
    pending = extract_pending_tool_results(inp)
    assert pending == [("T1", "result-1", False), ("T2", "result-2", True)]


def test_extract_pending_tool_results_none_when_last_is_user(make_input):
    inp = make_input(messages=[tool_message("T1", "r"), user_message("now do this")])
    assert extract_pending_tool_results(inp) == []


def test_resume_entry_to_confirmation_allow_and_deny():
    assert resume_entry_to_confirmation(resume_entry("Y", "resolved", {"approved": True})) == ("allow", None)
    assert resume_entry_to_confirmation(resume_entry("Y", "resolved", None)) == ("allow", None)
    assert resume_entry_to_confirmation(resume_entry("Y", "resolved", {"approved": False, "reason": "no"})) == ("deny", "no")
    assert resume_entry_to_confirmation(resume_entry("Y", "resolved", {"result": "deny"}))[0] == "deny"
    result, msg = resume_entry_to_confirmation(resume_entry("Y", "cancelled"))
    assert result == "deny" and msg
