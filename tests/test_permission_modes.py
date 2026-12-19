"""Drive the real REPL and consent callback without contacting a model."""

from unittest.mock import Mock

import pytest

from corecoder import Agent, cli
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from tests.conftest import repl_with


def _write(path):
    return ToolCall(path.name, "write_file", {"file_path": str(path), "content": "ok"})


def _agent(tmp_path, *batches):
    turns = []
    for calls in batches:
        turns.extend([LLMResponse(tool_calls=calls), LLMResponse(content="done")])
    permission = Permission(ask=cli._ask_permission, persist_path=tmp_path / "permissions.json")
    return Agent(ScriptedLLM(turns), permission=permission)


def test_full_then_ask_in_one_session(tmp_path, monkeypatch, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    agent = _agent(tmp_path, [_write(first)], [_write(second)])
    repl_with(
        monkeypatch,
        agent,
        [
            "/permissions",
            "/permissions full",
            "write first",
            "/permissions ask",
            "write second",
            "n",
            "quit",
        ],
    )
    out = capsys.readouterr().out
    assert "完全访问 (full)" in out and "询问 (ask)" in out
    assert out.count("permission requested") == 1
    assert first.read_text() == "ok" and not second.exists()
    assert not (tmp_path / "permissions.json").exists()
    assert [m["content"] for m in agent.messages if m["role"] == "user"] == ["write first", "write second"]


def test_full_at_prompt_approves_current_and_remaining_calls(tmp_path, monkeypatch, capsys):
    paths = [tmp_path / name for name in ("one", "two", "three")]
    agent = _agent(tmp_path, [_write(paths[0]), _write(paths[1])], [_write(paths[2])])
    repl_with(monkeypatch, agent, ["batch", "full", "next", "quit"])
    assert capsys.readouterr().out.count("permission requested") == 1
    assert all(path.read_text() == "ok" for path in paths)
    assert agent.permission.allow_all
    assert not (tmp_path / "permissions.json").exists()
    assert not _agent(tmp_path).permission.allow_all


def test_invalid_commands_cannot_grant_access(tmp_path, monkeypatch, capsys):
    agent = _agent(tmp_path)
    repl_with(monkeypatch, agent, ["/permissions full extra", "/permissions yes", "/permissions", "quit"])
    assert not agent.permission.allow_all
    assert agent.messages == []
    assert capsys.readouterr().out.count("用法") == 2


def test_ask_keeps_previously_saved_grants(tmp_path, monkeypatch, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    agent = _agent(tmp_path, [_write(first)], [_write(second)])
    repl_with(monkeypatch, agent, ["first", "a", "/permissions full", "/permissions ask", "second", "quit"])
    assert capsys.readouterr().out.count("permission requested") == 1
    assert second.exists()
    assert _agent(tmp_path).permission.check("write_file", {}) is None


def test_plan_stays_read_only_in_full_mode(tmp_path, monkeypatch, capsys):
    target = tmp_path / "blocked"
    agent = _agent(tmp_path, [_write(target)])
    repl_with(monkeypatch, agent, ["/plan", "/permissions full", "write", "quit"])
    assert agent.plan_mode and agent.permission.allow_all
    assert not target.exists()
    assert "Plan mode is on" in agent.messages[2]["content"]
    assert "计划模式仍然只读" in capsys.readouterr().out


def test_now_needs_no_prompt_but_network_still_does():
    ask = Mock(return_value="deny")
    permission = Permission(ask=ask)
    assert permission.check("now", {}) is None
    ask.assert_not_called()
    assert permission.check("fetch_url", {}) is not None
    ask.assert_called_once_with("fetch_url", {})


@pytest.mark.parametrize("args", [["--yes"], ["-p", "write"], ["-p", "write", "--yes"]])
def test_startup_modes(tmp_path, monkeypatch, args):
    target = tmp_path / "output"
    llm = ScriptedLLM([LLMResponse(tool_calls=[_write(target)]), LLMResponse(content="done")])
    monkeypatch.setattr("sys.argv", ["corecoder", *args])
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setattr(cli, "DEFAULT_STORE", tmp_path / "permissions.json")
    monkeypatch.setattr(cli, "LLM", lambda **kw: llm)
    monkeypatch.setattr(cli, "LiteLLM", lambda **kw: llm)
    monkeypatch.setattr(cli, "load_hooks", lambda: None)
    monkeypatch.setattr(cli, "load_mcp_tools", list)
    prompt = Mock(side_effect=["/permissions ask", "write", "n", "quit"])
    monkeypatch.setattr(cli, "pt_prompt", prompt)
    cli.main()
    if "-p" in args:
        prompt.assert_not_called()
        assert target.exists() == ("--yes" in args)
    else:
        assert prompt.call_args_list[0].args[0] == "You (full) > "
        assert prompt.call_args_list[1].args[0] == "You (ask) > "
        assert "[y]" in prompt.call_args_list[2].args[0]
        assert not target.exists()
