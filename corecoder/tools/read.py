"""File reading with line numbers."""
# 读取文件
from pathlib import Path
from typing import ClassVar

from .base import Tool


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a file's contents with line numbers. "
        "Always read a file before editing it."
    )
    # 定义参数schema ClassVar[dict]表示这个变量是类变量，不是普通的实例变量 
    # 包含文件路径、偏移量和限制行数
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file",
            },
            "offset": {
                "type": "integer",
                "description": "Start line (1-based). Default 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Max lines to read. Default 2000.",
            },
        },
        "required": ["file_path"],
    }

    def execute(self, file_path: str, offset: int = 1, limit: int = 2000) -> str:
        try:
            # Path是将字符串转为路径对象，expanduser()将~展开为用户目录，resolve()解析为绝对路径
            p = Path(file_path).expanduser().resolve()
            if not p.exists():
                return f"Error: {file_path} not found"
            if not p.is_file():
                return f"Error: {file_path} is a directory, not a file"

            text = p.read_text(encoding="utf-8", errors="replace")
            # 按行切分
            lines = text.splitlines()
            total = len(lines)

            # 根据偏移量和限制进行切片
            start = max(0, offset - 1)
            chunk = lines[start : start + limit]
            # 为每一行添加行号 这样可以帮助LLM定位代码、分析问题和引用具体位置
            numbered = [f"{start + i + 1}\t{ln}" for i, ln in enumerate(chunk)]
            result = "\n".join(numbered)

            if total > start + limit:
                result += f"\n... ({total} lines total, showing {start+1}-{start+len(chunk)})"
            return result or "(empty file)"
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback 
            return f"Error: {e}"
