"""Offline coverage of /skill from the REPL through the tool loop."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from corecoder import Agent
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.skills import load_skill
from tests.conftest import repl_with


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".corecoder" / "skills" / "review" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: review\ndescription: Review code\n---\n检查边界条件", encoding="utf-8")
    return path


def _agent(*responses):
    llm = ScriptedLLM(list(responses))
    llm.chat = Mock(wraps=llm.chat)
    return Agent(llm=llm, permission=Permission())


def test_only_selected_file_is_read(review, tmp_path, monkeypatch):
    other = review.parent.parent / "other" / "SKILL.md"
    other.parent.mkdir()
    other.write_text("broken")
    read = Path.read_text
    paths = []

    def record(path, **kwargs):
        paths.append(path)
        return read(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", record)
    assert load_skill(tmp_path, "review").instructions == "检查边界条件"
    assert paths == [review]


def test_skill_spans_tool_rounds_but_not_next_turn(review, monkeypatch, tmp_path):
    target = tmp_path / "sample.py"
    target.write_text("x = 1")
    call = ToolCall("r1", "read_file", {"file_path": str(target)})
    agent = _agent(LLMResponse(tool_calls=[call]), LLMResponse(content="done"), LLMResponse(content="hello"))
    command = "/skill review 审查 sample.py\n关注 x"

    repl_with(monkeypatch, agent, [command, "hello", "quit"])

    first, second, third = [c.kwargs["messages"] for c in agent.llm.chat.call_args_list]
    for messages in (first, second):
        assert messages[1]["role"] == "user"
        assert "审查 sample.py\n关注 x" in messages[1]["content"]
        assert messages[1]["content"].count("检查边界条件") == 1
        assert "检查边界条件" not in messages[0]["content"]
    assert second[-1]["role"] == "tool"
    assert "x = 1" in second[-1]["content"]
    assert agent.messages[0]["content"] == command
    assert "检查边界条件" not in str(agent.messages)
    assert "检查边界条件" not in str(third)


def test_no_task_and_reloading_after_edit(review, monkeypatch):
    agent = _agent(LLMResponse(content="first"), LLMResponse(content="second"))

    def commands():
        yield "/skill review"
        review.write_text("---\nname: review\ndescription: Review code\n---\nNew steps")
        yield "/skill review"
        yield "quit"

    repl_with(monkeypatch, agent, commands())
    first, second = [c.kwargs["messages"] for c in agent.llm.chat.call_args_list]
    assert "检查边界条件" in first[-1]["content"]
    assert "New steps" in second[-1]["content"]
    assert "检查边界条件" not in str(second)


def test_invalid_commands_never_call_model(review, monkeypatch, capsys):
    review.write_text("bad header")
    agent = _agent()
    repl_with(monkeypatch, agent, ["/skill", "/skill missing", "/skill ../review", "/skill review", "quit"])
    out = capsys.readouterr().out
    assert "Usage: /skill" in out
    assert "not found" in out
    assert "Skill name" in out
    assert "Expected ---" in out
    agent.llm.chat.assert_not_called()
    assert agent.messages == []


@pytest.mark.parametrize("plan", [True, False])
def test_skill_keeps_existing_tool_checks(review, monkeypatch, tmp_path, plan):
    target = tmp_path / "blocked.txt"
    call = ToolCall("w1", "write_file", {"file_path": str(target), "content": "bad"})
    agent = _agent(LLMResponse(tool_calls=[call]), LLMResponse(content="done"))
    agent.plan_mode = plan
    repl_with(monkeypatch, agent, ["/skill review", "quit"])
    assert not target.exists()
    reason = "Plan mode is on" if plan else "Permission denied"
    assert reason in agent.messages[2]["content"]


def test_skill_survives_compression_without_entering_summary(review, tmp_path):
    target = tmp_path / "sample.py"
    target.write_text("x = 1")
    calls = [ToolCall(str(i), "read_file", {"file_path": str(target)}) for i in range(2)]
    agent = _agent(
        *(LLMResponse(tool_calls=[call]) for call in calls), LLMResponse(content="summary"), LLMResponse(content="done")
    )
    agent.context._collapse_at = 1
    assert agent.chat("target", skill=load_skill(tmp_path, "review")) == "done"
    summary, last = [c.kwargs["messages"] for c in agent.llm.chat.call_args_list[-2:]]
    assert "/skill review target" in str(summary)
    assert "检查边界条件" not in str(summary)
    assert last[3]["role"] == "user"
    assert "检查边界条件" in last[3]["content"]
    assert "target" in last[3]["content"]
    assert [m["role"] for m in last[4:]] == ["assistant", "tool", "assistant", "tool"]


@pytest.mark.parametrize("error", [KeyboardInterrupt(), RuntimeError("offline")])
def test_failed_skill_does_not_affect_next_prompt(review, monkeypatch, error):
    agent = _agent()
    agent.llm.chat.side_effect = [error, LLMResponse(content="ok")]
    repl_with(monkeypatch, agent, ["/skill review", "hello", "quit"])
    first, second = [c.kwargs["messages"] for c in agent.llm.chat.call_args_list]
    assert "检查边界条件" in first[-1]["content"]
    assert "检查边界条件" not in str(second)
    assert agent.messages[-1]["content"] == "ok"
