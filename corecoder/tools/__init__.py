"""Tool registry."""
# 工具注册表
from .agent import AgentTool
from .bash import BashTool
from .edit import EditFileTool
from .glob_tool import GlobTool
from .grep import GrepTool
from .now import NowTool
from .read import ReadFileTool
from .todo import TodoWriteTool
from .write import WriteFileTool
from .fetch import FetchUrlTool

ALL_TOOLS = [
    # 这里存储的是工具实例，而不是类本身
    BashTool(),
    ReadFileTool(),
    WriteFileTool(),
    EditFileTool(),
    GlobTool(),
    GrepTool(),
    NowTool(),
    TodoWriteTool(),
    AgentTool(),
    FetchUrlTool(),
]

