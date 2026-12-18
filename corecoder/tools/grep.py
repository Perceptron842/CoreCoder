"""Content search with regex support."""
# 搜索文件内容
# 首先找到需要搜索的文件，再逐行使用正则表达式匹配文件内容，最后返回匹配的文件路径：行号：匹配到的整行内容
import re
from pathlib import Path
from typing import ClassVar

from .base import Tool

# 跳过这些目录中的文件
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", "dist", "build"}


class GrepTool(Tool):
    name = "grep"
    description = (
        "Search file contents with regex. "
        "Returns matching lines with file path and line number."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search (default: cwd)",
            },
            "include": {
                "type": "string",
                "description": "Only search files matching this glob (e.g. '*.py')",
            },
        },
        "required": ["pattern"],
    }

    # 这三个参数表示：匹配文件内容的正则表达式、要搜索的文件或目录，默认当前工作目录、搜索目录时，筛选文件名的glob规则
    def execute(self, pattern: str, path: str = ".", include: str | None = None) -> str:
        # 先检查正则表达式是否合法 （re.compile()把字符串编译成可以反复使用的正则对象）
        try:
            regex = re.compile(pattern)
        except re.error as e:
            return f"Invalid regex: {e}"

        base = Path(path).expanduser().resolve()
        if not base.exists():
            return f"Error: {path} not found"
        # 区分文件和目录，如果是文件就直接读取内容搜索，如果是目录就递归搜索目录下的文件
        if base.is_file():
            files = [base]
            scan_truncated = False
        else:
            files, scan_truncated = self._walk(base, include)

        scan_limit_msg = "... (5000 file scan limit reached; results may be incomplete)"
        matches = []
        # 每次把一个文件读入内存
        for fp in files:
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    matches.append(f"{fp}:{lineno}: {line.rstrip()}")
                    if len(matches) >= 200:
                        matches.append("... (200 match limit reached)")
                        if scan_truncated:
                            matches.append(scan_limit_msg)
                        return "\n".join(matches)

        if matches:
            if scan_truncated:
                matches.append(scan_limit_msg)
            return "\n".join(matches)
        if scan_truncated:
            return f"No matches found in scanned files.\n{scan_limit_msg}"
        return "No matches found."

    # 无需实例化就可以直接调用 该方法不会访问或修改对象以及类的内部状态
    @staticmethod
    def _walk(root: Path, include: str | None) -> tuple[list[Path], bool]:
        """Walk dir tree, skipping junk dirs."""
        results = []
        truncated = False
        for item in root.rglob(include or "*"):
            # skip junk dirs *inside* the search root - matching item.parts would
            # also catch an ancestor named e.g. "build" and hide the whole tree
            if any(part in _SKIP_DIRS for part in item.relative_to(root).parts):
                continue
            if item.is_file():
                results.append(item)
            if len(results) >= 5000:
                truncated = True
                break
        return results, truncated
