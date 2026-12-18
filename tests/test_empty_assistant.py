"""Regression tests for invalid assistant messages in multi-turn requests."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from corecoder import LLM, Agent
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from tests.conftest import repl_with


@pytest.mark.parametrize("content", ["", "  \n", None])
def test_resumed_history_skips_only_empty_assistant_messages(content):
    llm = ScriptedLLM([LLMResponse(content="ok")])
    llm.chat = Mock(wraps=llm.chat)
    agent = Agent(llm, tools=[])
    valid = [
        {"role": "user", "content": "previous"},
        {"role": "assistant", "content": "answer"},
        {"role": "assistant", "content": None, "reasoning_content": "retained"},
        LLMResponse(tool_calls=[ToolCall("c1", "read_file", {})], reasoning_content="").message,
        {"role": "tool", "tool_call_id": "c1", "content": ""},
    ]
    agent.messages = [*valid, {"role": "assistant", "content": content, "tool_calls": [], "reasoning_content": ""}]
    assert agent.chat("next") == "ok"
    sent = llm.chat.call_args.kwargs["messages"][1:]
    assert sent == [*valid, {"role": "user", "content": "next"}]
    assert agent.messages[:-1] == sent


@pytest.mark.parametrize("delta", [{}, {"content": "  "}, {"reasoning_content": "sample"}])
def test_empty_stream_reports_error_and_next_request_recovers(delta, monkeypatch, capsys):
    def stream(fields, reason):
        choice = SimpleNamespace(delta=SimpleNamespace(**fields), finish_reason=reason)
        return iter([SimpleNamespace(choices=[choice]), SimpleNamespace(choices=[])])

    llm = LLM(model="test", api_key="offline")
    llm._call_with_retry = Mock(side_effect=[stream(delta, "length"), stream({"content": "recovered"}, "stop")])
    agent = Agent(llm, tools=[])
    repl_with(monkeypatch, agent, ["first", "retry", "quit"])
    out = capsys.readouterr().out
    assert "finish_reason=length" in out
    assert "recovered" in out
    assert llm._call_with_retry.call_count == 2
    sent = llm._call_with_retry.call_args.args[0]["messages"]
    assert all(m["role"] != "assistant" for m in sent)
    assert agent.messages[-1] == {"role": "assistant", "content": "recovered"}


def test_empty_final_answer_keeps_completed_tool_exchange(tmp_path):
    path = tmp_path / "file.txt"
    path.write_text("hello")
    call = ToolCall("r", "read_file", {"file_path": str(path)})
    agent = Agent(ScriptedLLM([LLMResponse(tool_calls=[call]), LLMResponse(), LLMResponse(content="done")]))
    with pytest.raises(RuntimeError, match="empty response"):
        agent.chat("read")
    assert [m["role"] for m in agent.messages] == ["user", "assistant", "tool"]
    assert agent.messages[-1]["tool_call_id"] == "r"
    assert agent.chat("continue") == "done"
