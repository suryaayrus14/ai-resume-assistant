"""Offline tests for llm_file_assistant.py: the model is replaced by a scripted fake."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fs_tools  # noqa: E402
import llm_file_assistant as assistant  # noqa: E402


def fake_message(content=None, calls=()):
    tool_calls = [
        SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=name, arguments=args))
        for i, (name, args) in enumerate(calls)
    ]
    return SimpleNamespace(content=content, tool_calls=tool_calls or None)


@pytest.fixture()
def scripted(tmp_path, monkeypatch):
    """Returns a function that installs a scripted model and records what it was sent."""
    root = tmp_path.resolve()
    (root / "resumes").mkdir()
    (root / "summaries").mkdir()
    (root / "resumes" / "a.txt").write_text("Python developer", encoding="utf-8")
    monkeypatch.setattr(fs_tools, "PROJECT_ROOT", root)
    monkeypatch.setattr(assistant, "get_client", lambda: object())

    def install(script):
        seen = []

        def fake_call(client, messages, use_tools=True):
            seen.append((list(messages), use_tools))
            return script.pop(0)

        monkeypatch.setattr(assistant, "_call_llm", fake_call)
        return seen

    return install


def test_two_tool_calls_in_one_round_are_both_answered(scripted):
    seen = scripted([
        fake_message(calls=[("list_files", '{"directory": "resumes"}'),
                            ("search_in_file", '{"filepath": "resumes/a.txt", "keyword": "python"}')]),
        fake_message(content="Done"),
    ])
    assert assistant.ask_resume_assistant("q", verbose=False) == "Done"

    second_request = seen[1][0]
    assert second_request[2]["role"] == "assistant" and len(second_request[2]["tool_calls"]) == 2
    tool_messages = second_request[3:]
    assert [m["role"] for m in tool_messages] == ["tool", "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_0", "call_1"]
    assert json.loads(tool_messages[1]["content"])["match_count"] == 1
    assert [e["tool"] for e in assistant.TOOL_CALL_LOG] == ["list_files", "search_in_file"]


def test_bad_arguments_and_unknown_tools_are_returned_to_the_model(scripted):
    seen = scripted([
        fake_message(calls=[("read_file", "not json"), ("delete_everything", "{}")]),
        fake_message(content="Sorry"),
    ])
    assistant.ask_resume_assistant("q", verbose=False)
    results = [json.loads(m["content"]) for m in seen[1][0] if m["role"] == "tool"]
    assert [r["error_type"] for r in results] == ["invalid_arguments", "unknown_tool"]


def test_round_limit_stops_the_loop(scripted):
    endless = [fake_message(calls=[("list_files", '{"directory": "resumes"}')]) for _ in range(3)]
    seen = scripted(endless + [fake_message(content="Best effort")])
    assert assistant.ask_resume_assistant("q", max_rounds=3, verbose=False) == "Best effort"
    assert seen[-1][1] is False   # the last request is sent WITHOUT tools


def test_write_via_tool_is_confined_to_summaries(scripted):
    seen = scripted([
        fake_message(calls=[("write_file", '{"filepath": "README.md", "content": "hacked"}'),
                            ("write_file", '{"filepath": "summaries/a_summary.txt", "content": "ok"}')]),
        fake_message(content="Done"),
    ])
    assistant.ask_resume_assistant("q", verbose=False)
    results = [json.loads(m["content"]) for m in seen[1][0] if m["role"] == "tool"]
    assert results[0]["success"] is False and results[1]["success"] is True
    assert not (fs_tools.PROJECT_ROOT / "README.md").exists()
