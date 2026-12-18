"""Offline CLI checks for response language and provider reasoning display."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from corecoder import LLM, Agent, cli
from corecoder.skills import Skill
from tests.conftest import repl_with


def _agent(*labels):
    def stream(label):
        for delta in ({"reasoning_content": f"[dim]{label}[/dim]"}, {"content": "正式回答"}):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(**delta))])

    llm = LLM(model="offline", api_key="offline")
    llm._call_with_retry = Mock(side_effect=[stream(label) for label in labels])
    return Agent(llm, tools=[])


def test_reasoning_toggle_and_status_are_local(monkeypatch, capsys):
    agent = _agent("first-hidden", "visible", "last-hidden")
    repl_with(
        monkeypatch,
        agent,
        [
            "/help",
            "/reasoning",
            "one",
            "/reasoning on",
            "/reasoning",
            "/reasoning off extra",
            "two",
            "/reasoning off",
            "three",
            "quit",
        ],
    )
    out = capsys.readouterr().out
    assert "/reasoning" in out and "用法" in out
    assert out.count("推理显示已关闭") == out.count("推理显示已开启") == 2
    assert "first-hidden" not in out and "last-hidden" not in out
    assert "[dim]visible[/dim]\n正式回答" in out
    assert out.count("正式回答") == 3
    assert agent.llm._call_with_retry.call_count == 3
    assert [m["content"] for m in agent.messages if m["role"] == "user"] == ["one", "two", "three"]


def test_reasoning_display_resets_between_sessions(monkeypatch, capsys):
    agent = _agent("session-one", "session-two")
    repl_with(monkeypatch, agent, ["/reasoning on", "hello", "quit"])
    repl_with(monkeypatch, agent, ["hello", "quit"])
    out = capsys.readouterr().out
    assert "session-one" in out and "session-two" not in out


@pytest.mark.parametrize("enabled", [False, True])
def test_one_shot_reasoning_is_opt_in_and_only_on_stderr(enabled, monkeypatch, capsys):
    args = ["corecoder", "-p", "hello"]
    if enabled:
        args.append("--show-reasoning")
    monkeypatch.setattr("sys.argv", args)
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    agent = _agent("provider-detail")
    monkeypatch.setattr(cli, "LLM", lambda **kw: agent.llm)
    monkeypatch.setattr(cli, "LiteLLM", lambda **kw: agent.llm)
    monkeypatch.setattr(cli, "load_hooks", lambda: None)
    monkeypatch.setattr(cli, "load_mcp_tools", list)
    cli.main()
    out, err = capsys.readouterr()
    assert "正式回答" in out and "provider-detail" not in out
    assert ("provider-detail" in err) is enabled


@pytest.mark.parametrize("skill", [None, Skill("review", "Review", "Review this", frozenset())])
def test_prompt_defaults_to_chinese_and_preserves_language_request(skill):
    agent = _agent("unused")
    agent.chat("Reply in French", skill=skill)
    messages = agent.llm._call_with_retry.call_args.args[0]["messages"]
    assert "Simplified Chinese by default" in messages[0]["content"]
    assert "requests another language" in messages[0]["content"]
    assert "Reply in French" in messages[1]["content"]
