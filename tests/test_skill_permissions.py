"""Tool limits for a single project skill invocation."""

from unittest.mock import Mock

import pytest

from corecoder import Agent
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.skills import parse_skill
from corecoder.tools.agent import AgentTool
from corecoder.tools.read import ReadFileTool
from corecoder.tools.write import WriteFileTool
from tests.conftest import repl_with


def _skill(tools):
    return parse_skill(f"---\nname: review\ndescription: Review code\nallowed-tools: {tools}\n---\nCheck changes")


def _write(target):
    return ToolCall("w", "write_file", {"file_path": str(target), "content": "updated"})


def _agent(*responses):
    llm = ScriptedLLM(list(responses))
    llm.chat = Mock(wraps=llm.chat)
    return Agent(llm, tools=[ReadFileTool(), WriteFileTool(), AgentTool()], permission=Permission(allow_all=True))


def _schemas(agent):
    return [[s["function"]["name"] for s in call.kwargs["tools"]] for call in agent.llm.chat.call_args_list]


def test_optional_allowlist():
    assert parse_skill("---\nname: demo\ndescription: Demo\n---\nRun").allowed_tools is None
    assert _skill("[]").allowed_tools == frozenset()
    assert _skill("read_file, grep, mcp__docs__lookup").allowed_tools == {"read_file", "grep", "mcp__docs__lookup"}


@pytest.mark.parametrize("value", ["", "*", "read_file,", "read_file write_file", "read_file\nallowed-tools: bash"])
def test_bad_allowlist_does_not_fall_back_to_unrestricted(value):
    with pytest.raises(ValueError, match="allowed-tools"):
        _skill(value)


def test_cli_restricts_every_round_then_restores_normal_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".corecoder" / "skills" / "review" / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: review\ndescription: Review\nallowed-tools: read_file\n---\nReview code")
    target = tmp_path / "output"
    agent = _agent(LLMResponse(tool_calls=[_write(target)]), LLMResponse(content="blocked"), LLMResponse(content="ok"))
    agent.hooks = Mock(pre=[], post=[])
    repl_with(monkeypatch, agent, ["/skill review", "hello", "quit"])
    assert not target.exists()
    assert "Permission denied" in agent.messages[2]["content"]
    assert _schemas(agent) == [["read_file"], ["read_file"], ["read_file", "write_file", "agent"]]
    system = agent.llm.chat.call_args_list[0].kwargs["messages"][0]["content"]
    assert "**read_file**" in system and "**write_file**" not in system
    agent.hooks.run_pre.assert_not_called()
    agent.hooks.run_post.assert_not_called()


def test_parallel_batch_executes_only_allowed_calls(tmp_path):
    source = tmp_path / "sample.py"
    source.write_text("x = 1")
    target = tmp_path / "output"
    read = ToolCall("r", "read_file", {"file_path": str(source)})
    agent = _agent(LLMResponse(tool_calls=[_write(target), read]), LLMResponse(content="done"))
    ask = Mock(return_value="once")
    agent.permission = Permission(ask=ask)
    agent.chat("review", skill=_skill("read_file"))
    assert not target.exists()
    ask.assert_not_called()
    denied, result = agent.messages[2:4]
    assert denied["tool_call_id"] == "w" and "Permission denied" in denied["content"]
    assert result["tool_call_id"] == "r" and "x = 1" in result["content"]


@pytest.mark.parametrize("tools", ["[]", "missing_tool"])
def test_empty_intersection_denies_even_read_only_tools(tools):
    agent = _agent(LLMResponse(tool_calls=[ToolCall("r", "read_file", {})]), LLMResponse(content="done"))
    agent.permission = None
    agent.chat("review", skill=_skill(tools))
    assert _schemas(agent) == [[], []]
    assert "Permission denied" in agent.messages[2]["content"]


@pytest.mark.parametrize("plan", [True, False])
def test_allowlist_cannot_grant_write_permission(plan, tmp_path):
    target = tmp_path / "output"
    agent = _agent(LLMResponse(tool_calls=[_write(target)]), LLMResponse(content="done"))
    agent.plan_mode = plan
    agent.permission = Permission(allow_all=plan)
    agent.chat("review", skill=_skill("write_file"))
    assert not target.exists()
    assert ("Plan mode" if plan else "Permission denied") in agent.messages[2]["content"]


def test_delegation_inherits_restrictions_without_rebinding_parent(tmp_path):
    target = tmp_path / "output"
    delegate = ToolCall("a", "agent", {"task": "write file"})
    agent = _agent(
        LLMResponse(tool_calls=[delegate]),
        LLMResponse(tool_calls=[_write(target)]),
        LLMResponse(content="blocked"),
        LLMResponse(content="done"),
    )
    agent.chat("review", skill=_skill("read_file, agent"))
    assert not target.exists()
    assert _schemas(agent) == [["read_file", "agent"], ["read_file"], ["read_file"], ["read_file", "agent"]]
    assert agent.tools[-1]._parent_agent is agent
