"""Core agent loop.

This is the heart of CoreCoder.  The pattern is simple:

    user message -> LLM (with tools) -> tool calls? -> execute -> loop
                                      -> text reply? -> return to user

It keeps looping until the LLM responds with plain text (no tool calls),
which means it's done working and ready to report back.
"""

# agent主循环 负责并行工具执行

import concurrent.futures
import copy
import inspect

from .context import ContextManager
from .llm import LLM
from .permissions import Permission
from .prompt import PLAN_MODE_PROMPT, system_prompt
from .skills import Skill
from .tools import ALL_TOOLS
from .tools.agent import AgentTool
from .tools.base import Tool
from .tools.todo import TodoWriteTool


def _empty_assistant(message: dict) -> bool:
    """Old sessions can contain an empty final answer after an incomplete stream."""
    if message.get("role") != "assistant" or message.get("tool_calls"):
        return False
    for key in ("content", "reasoning_content"):
        value = message.get(key)
        if isinstance(value, str):
            value = value.strip()
        if value:
            return False
    return True


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        max_context_tokens: int = 128_000,
        max_rounds: int = 50,
        permission=None,
        hooks=None,
    ):
        # llm: 模型对象，负责生成模型响应
        self.llm = llm
        # 如果用户传入了自定义工具列表，就使用自定义工具，否则使用项目内置的全部工具
        self.tools = tools if tools is not None else ALL_TOOLS
        self.permission = permission
        self.hooks = hooks
        # 这是一个实例级的字典，而不是全局表，每个agent都有自己的工具。Agent 初始化时会获取工具列表，并建立一个字典索引。 
        # 这个对应是 工具名字：工具实例
        # 主agent派生子agent时 会把工具集裁剪掉一部分   实例级字典工具保证了可裁剪，如果是全局表，就无法裁剪了
        self._tool_by_name = {t.name: t for t in self.tools}
        # 用于存储当前会话的历史信息，包括用户输入、模型回复和工具调用及工具执行结果
        self.messages: list[dict] = []
        # 上下文管理器，当历史消息越来越长时，它负责进行上下文压缩。
        self.context = ContextManager(max_tokens=max_context_tokens)
        # 默认允许一次用户请求最多进行 50 轮模型调用，避免 Agent 陷入无限循环。
        self.max_rounds = max_rounds
        # 基础系统提示词
        self._system = system_prompt(self.tools)
        # 计划模式。开启后，Agent 只允许调用指定的只读工具，不能直接修改文件或执行普通 Shell 工具。
        self.plan_mode = False  # toggled by /plan; while on, mutating tools are refused

        # wire up sub-agent capability
        for t in self.tools:
            if isinstance(t, AgentTool):
                t._parent_agent = self

        self._todo = next((t for t in self.tools if isinstance(t, TodoWriteTool)), None)

    # 这个函数主要用于负责构建完整的系统提示词和历史消息
    def _full_messages(self) -> list[dict]:
        system = self._system
        # re-injected every round, like the task list below, so a toggle made
        # between turns takes effect on the very next request
        if self.plan_mode:
            system += "\n\n" + PLAN_MODE_PROMPT
        # the task list is re-injected every round, so the model always sees the
        # current state rather than a stale copy buried in old tool results
        if self._todo is not None:
            rendered = self._todo.render()
            if rendered:
                system += "\n\n# Current task list\n" + rendered
        # 这里没有将系统提示词直接添加进 self.messages，而是每次请求模型时重新构建一个新的列表。这样可以避免系统提示词被重复添加，同时确保模型每轮都能看到最新的任务清单和计划模式状态。 
        return [{"role": "system", "content": system}] + self.messages

    # 将每一个工具实例转成大模型能够理解的工具描述
    def _tool_schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools]

    def _with_skill_tools(self, allowed: frozenset[str]) -> "Agent":
        """Share the conversation, but restrict tool discovery and execution for one turn."""
        scoped = copy.copy(self)
        scoped.tools = []
        for tool in self.tools:
            if tool.name not in allowed:
                continue
            if isinstance(tool, AgentTool):
                # 子 Agent 从父对象复制工具。绑定到本轮副本，避免恢复完整工具集。
                tool = copy.copy(tool)
                tool._parent_agent = scoped
            scoped.tools.append(tool)
        scoped._tool_by_name = {tool.name: tool for tool in scoped.tools}
        scoped._system = system_prompt(scoped.tools)
        return scoped
    
    # 处理用户的一次输入 参数分别代表：类对象本身、用户输入的任务、文本流式输出的回调函数、工具调用的回调函数、模型推理内容的回调函数
    # 回调函数就是将一个函数作为一个参数传递给另一个函数，在特定时机调用它
    def chat(self, user_input: str, on_token=None, on_tool=None, on_reasoning=None, *, skill: Skill | None = None) -> str:
        """Process one user message. May involve multiple LLM/tool rounds."""
        runner = self
        if skill is not None and skill.allowed_tools is not None:
            runner = self._with_skill_tools(skill.allowed_tools)
        return runner._run_turn(user_input, on_token, on_tool, on_reasoning, skill)

    def _run_turn(self, user_input: str, on_token, on_tool, on_reasoning, skill: Skill | None) -> str:
        # Repair old in-memory or resumed history before compression and replay.
        self.messages[:] = [m for m in self.messages if not _empty_assistant(m)]
        # 历史只记录命令和任务，技能正文仅用于本次调用。
        request = {"role": "user", "content": user_input}
        if skill is not None:
            request["content"] = f"/skill {skill.name} {user_input}".rstrip()
        self.messages.append(request)
        
        # 检查对话历史是否太长，必要时压缩它，以减少发送给模型的 token 数量。
        self.context.maybe_compress(self.messages, self.llm)

        for _ in range(self.max_rounds):
            # 获取模型的一轮响应，同一次用户输入，可以触发多轮模型响应
            messages = self._full_messages()
            if skill is not None:
                self._apply_skill(messages, request, skill, user_input)
            resp = self.llm.chat(
                messages=messages,
                tools=self._tool_schemas(),
                on_token=on_token,
                on_reasoning=on_reasoning,
            )

            # resp.content是模型的文本回复，resp.tool_calls是模型提出的工具调用列表,resp.message是可添加到历史消息中的完整assistant信息

            # no tool calls -> LLM is done, return text
            if not resp.tool_calls:
                if not (resp.content or "").strip():
                    reason = getattr(resp, "finish_reason", None) or "unknown"
                    hint = " Increase CORECODER_MAX_TOKENS and retry." if reason == "length" else ""
                    raise RuntimeError(f"Model returned an empty response (finish_reason={reason}).{hint}")
                self.messages.append(resp.message)
                return resp.content

            # tool calls -> execute (parallel when multiple, like Claude Code's
            # StreamingToolExecutor which runs independent tools concurrently)
            self.messages.append(resp.message)

            try:
                if len(resp.tool_calls) == 1:
                    # tc是模型提出的一条工具调用
                    tc = resp.tool_calls[0]
                    # 如果用户传入了on_tool回调函数，就在工具执行前调用它，显示工具名称和参数
                    if on_tool:
                        on_tool(tc.name, tc.arguments)
                    # 执行hooks和权限检查，左边函数返回None表示通过，右边返回字符串表示拒绝执行，直接把字符串作为工具执行结果返回给模型 
                    result = self._check_tool(tc)
                    # 权限检查通过，就执行工具，并把执行结果返回给模型
                    if result is None:
                        result = self._exec_tool(tc)
                    # 执行完工具后，执行post_hooks钩子函数，观察工具调用的结果，但不能阻止工具调用的结果返回给模型
                        self._post_hooks(tc, result)
                    # 将执行结果写回历史信息
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                else:
                    # 如果模型提出了多条工具调用，就通过线程池并行执行它们，并把每条工具调用的结果写回历史信息
                    results = self._exec_tools_parallel(resp.tool_calls, on_tool)
                    for tc, result in zip(resp.tool_calls, results):
                        # 将每条工具调用的执行结果写回历史信息
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        })
            except KeyboardInterrupt:
                # 当用户按下 Ctrl+C 时，Python 可能会抛出 KeyboardInterrupt 异常。
                # 假设模型请求了三个工具，但是执行第二个工具时用户中断了程序，那么历史消息中可能缺少后续工具对应的响应。
                # OpenAI 兼容 API 通常要求 assistant 消息中的每个 tool_call 都有对应的 tool 消息。
                # 这个函数使用[interrupted]占位符来补全缺失的工具调用响应，确保历史消息的完整性。
                self._answer_pending_tool_calls(resp.tool_calls)
                raise

            # 工具执行完之后，历史信息会变多，进入下一轮之前，再次检查上下文是否需要压缩
            self.context.maybe_compress(self.messages, self.llm)
        # 如果超过了最大轮数，就返回一个提示信息，告诉用户已经达到了最大工具调用轮数
        return "(reached maximum tool-call rounds)"

    @staticmethod
    def _apply_skill(messages: list[dict], request: dict, skill: Skill, task: str):
        """Replace the command in the outgoing list only, at user priority."""
        content = f"Apply project skill '{skill.name}' for this turn only.\n\n{skill.instructions}"
        if task:
            content += f"\n\nUser task:\n{task}"
        expanded = {"role": "user", "content": content}
        for i, message in enumerate(messages):
            if message is request:
                messages[i] = expanded
                return
        # Compression may have summarized the request. Keep the summary and
        # restore the task before the remaining assistant/tool exchanges.
        first_call = next((i for i, m in enumerate(messages) if m.get("tool_calls")), len(messages))
        messages.insert(first_call, expanded)

    def _check_tool(self, tc) -> str | None:
        # Never invoke hooks or request consent for an unavailable tool, even under --yes.
        if tc.name not in self._tool_by_name:
            return f"Permission denied: unknown tool '{tc.name}' or tool unavailable for this turn."
        return self._pre_hooks(tc) or self._permit(tc)

    def _pre_hooks(self, tc) -> str | None:
        """PreToolUse hooks, fired before consent. A string return blocks the
        call and becomes the tool result the model sees; None lets it through."""
        if self.hooks is None:
            return None
        return self.hooks.run_pre(tc.name, tc.arguments)

    def _post_hooks(self, tc, result: str):
        """PostToolUse hooks observe a finished call; they can never block."""
        if self.hooks is not None:
            self.hooks.run_post(tc.name, tc.arguments, result)

    def _permit(self, tc) -> str | None:
        """Consent check for one call. None means go ahead; a string is the
        refusal, returned as the tool result instead of executing."""
        # plan mode outranks consent, even --yes: while it's on nothing mutates
        if self.plan_mode and tc.name not in Permission.READ_ONLY:
            return (
                "Plan mode is on, so this call was refused: plan mode is "
                "read-only. Do not retry it. Keep investigating with the "
                "read-only tools, then present the plan and stop. The user can "
                'approve it by typing "approve", or exit plan mode with /plan.'
            )
        if self.permission is None:
            return None
        return self.permission.check(tc.name, tc.arguments)

    def _exec_tool(self, tc) -> str:
        """Execute a single tool call, returning the result string."""
        # 根据工具名称从工具字典中获取对应的工具实例
        tool = self._tool_by_name.get(tc.name)
        # 检查工具是否存在
        if tool is None:
            return f"Error: unknown tool '{tc.name}'"
        try:
            """
            这里为什么先用inspect.signature(tool.execute)：typeerror有可能是模型给的参数对不上函数签名，
            也有可能是工具内部发生了错误(跟参数没关系) 所以需要预先判断是否因为模型给的参数对不上导致的typeerror，从而能抛出不同的异常
            
            inspect.signature(tool.execute)获取tool.execute的函数签名，包括参数名、默认值
            .bind() 根据函数签名尝试绑定参数，如果缺少必填参数，传入错误参数等情况，就会抛出异常"""
            inspect.signature(tool.execute).bind(**tc.arguments)
        except TypeError as e:
            return f"Error: bad arguments for {tc.name}: {e}"
        try:
            # 真正执行工具的入口
            return tool.execute(**tc.arguments)
        except Exception as e:  
            return f"Error executing {tc.name}: {e}"

    def _exec_tools_parallel(self, tool_calls, on_tool=None) -> list[str]:
        """Run multiple tool calls concurrently using threads.

        This is inspired by Claude Code's StreamingToolExecutor which starts
        executing tools while the model is still generating.  We simplify to:
        when the model returns N tool calls at once, run them in parallel.
        """
        from .tools.bash import get_tracked_cwd, set_tracked_cwd

        # on_tool是一个回调函数，用来在工具执行前显示工具名称和参数
        for tc in tool_calls:
            if on_tool:
                on_tool(tc.name, tc.arguments)

        # hooks and consent are settled up front on this thread: prompting
        # from pool workers would interleave several prompts on one terminal
        results = [self._check_tool(tc) for tc in tool_calls]
        # the tracked cwd is thread-local, so pool workers would otherwise
        # start from the launch directory: hand the session cwd in, and merge
        # any cd back in call order so the batch behaves like a sequence
        session_cwd = get_tracked_cwd()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            def run(i, tc, base_cwd):
                is_bash = tc.name == "bash"
                if is_bash and base_cwd is not None:
                    set_tracked_cwd(base_cwd)
                out = self._exec_tool(tc)
                if not is_bash:
                    return i, out, None
                cwd_after = get_tracked_cwd()
                # only a worker that actually moved the dir reports back; a
                # sibling that merely inherited the base must not revert a cd
                return i, out, cwd_after if cwd_after != base_cwd else None

            futures = {
                i: pool.submit(run, i, tc, session_cwd)
                for i, tc in enumerate(tool_calls)
                if results[i] is None
            }
            for i, future in futures.items():
                i, results[i], worker_cwd = future.result()
                if worker_cwd is not None:
                    session_cwd = worker_cwd
                    set_tracked_cwd(worker_cwd)
        for i in futures:
            self._post_hooks(tool_calls[i], results[i])
        return results
    # _answer_pending_tool_calls的作用是：给每个还没拿到回复的工具调用补一条 [interrupted] 占位回复，
    # 让历史重新合法，然后再把异常抛上去交给上层处理：
    def _answer_pending_tool_calls(self, tool_calls):
        """
        考虑这样一种情况：当模型已经返回了一批工具调用，但是由于用户中断，工具还没有跑完，此时对话历史
        会有一条带tool_calls的assistant的消息，但是却缺少了部分对应的tool回复，这违反了「每个 tool_call 必须有配对回复」
        """
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
        for tc in tool_calls:
            if tc.id not in answered:
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": "[interrupted]",
                })

    def reset(self):
        """Clear conversation history."""
        self.messages.clear()
        # a user-visible reset must not leak the dead conversation's checklist
        # into the next system prompt
        todo = self._tool_by_name.get("todo_write")
        if isinstance(todo, TodoWriteTool):
            todo._tasks = []
