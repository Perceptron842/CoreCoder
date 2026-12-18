"""File pattern matching."""
# 匹配文件路径
# 给它一个目录和匹配规则，它会返回匹配的文件路径列表，按修改时间排序，最新的在前面
from pathlib import Path
from typing import ClassVar

from .base import Tool


class GlobTool(Tool):
    name = "glob"
    description = (
        "Find files matching a glob pattern. "
        "Supports ** for recursive matching (e.g. '**/*.py')."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern, e.g. '**/*.py' or 'src/**/*.ts'",
            },
            "path": {
                "type": "string",
                "description": "Directory to search in (default: cwd)",
            },
        },
        "required": ["pattern"],
    }
    # 根据文件路径或名称搜索
    def execute(self, pattern: str, path: str = ".") -> str:
        try:
            base = Path(path).expanduser().resolve()
            # 如果目录不存在或者传入的是文件，返回错误文字
            if not base.exists():
                return f"Error: {path} not found"
            if not base.is_dir():
                return f"Error: {path} is not a directory"

            # 按照规则pattern搜索并收集匹配结果
            hits = list(base.glob(pattern))
            # 按修改时间排序，最新的在前面
            hits.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)

            # 把结果转换成返回给模型的文字
            total = len(hits)
            shown = hits[:100]
            lines = [str(h) for h in shown]
            result = "\n".join(lines)

            if total > 100:
                result += f"\n... ({total} matches, showing first 100)"
            return result or "No files matched."
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"
