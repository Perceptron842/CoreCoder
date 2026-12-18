"""Base class for all tools."""
# 工具基类
import threading
from abc import ABC, abstractmethod
# ABC:Abstract Base Class,抽象基类 作用是为子类规定统一的接口
# abstractmethod:抽象方法 作用是要求子类必须实现该方法，否则无法实例化子类对象

# 线程互斥锁 用于避免并行执行文件写入、修改工具时发生竞争。
# 不过，它是一把进程内的全局锁，不同文件的修改也会互相等待，而且无法约束 Bash 或其他进程对文件的修改。后续二次开发可以考虑更细粒度的文件锁或独立工作区。
FILE_MUTATION_LOCK = threading.Lock()


class Tool(ABC):
    """Minimal tool interface. Subclass this to add new capabilities."""

    name: str
    description: str
    parameters: dict  # JSON Schema for the function args

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Run the tool and return a text result."""
        ...

    # 将 Python 工具实例转换成 OpenAI 兼容的 Function Calling 格式
    def schema(self) -> dict:
        """OpenAI function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
