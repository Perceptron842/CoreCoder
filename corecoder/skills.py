"""Parse and discover project skills in .corecoder/skills/<name>/SKILL.md."""
# 定义Skill数据结构，解析Markdown，校验字段

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str
    # None inherits the session's tools. An empty set disables all tools.
    allowed_tools: frozenset[str] | None = None


def _validate_name(name: str) -> None:
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError("Skill name must contain lowercase letters or digits separated by optional hyphens")


def _parse_allowed_tools(value: str) -> frozenset[str]:
    if value == "[]":
        return frozenset()
    names = [name.strip() for name in value.split(",")]
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in names):
        raise ValueError("allowed-tools expects comma-separated tool names or []")
    return frozenset(names)


def parse_skill(text: str) -> Skill:
    """Parse a name/description header with optional allowed-tools, then Markdown.

    The header accepts one unquoted key: value per line, not general YAML.
    Example: allowed-tools: read_file, glob, grep
    """
    lines = text.removeprefix("\ufeff").splitlines()
    if not lines or lines[0] != "---":
        raise ValueError("Expected --- at the start of SKILL.md")

    fields = {}
    for index, line in enumerate(lines[1:], start=1):
        if line == "---":
            break
        if not line.strip():
            continue
        key, separator, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if not separator or key not in {"name", "description", "allowed-tools"}:
            raise ValueError(f"Expected name, description or allowed-tools on line {index + 1}")
        if key in fields:
            raise ValueError(f"Duplicate field: {key}")
        if not value:
            raise ValueError(f"Empty field: {key}")
        fields[key] = value
    else:
        raise ValueError("Missing closing --- in SKILL.md")

    for key in ("name", "description"):
        if key not in fields:
            raise ValueError(f"Missing field: {key}")
    _validate_name(fields["name"])

    instructions = "\n".join(lines[index + 1 :]).strip("\n")
    if not instructions.strip():
        raise ValueError("Missing skill instructions")
    allowed = _parse_allowed_tools(fields["allowed-tools"]) if "allowed-tools" in fields else None
    return Skill(fields["name"], fields["description"], instructions, allowed)


def _read_skill(path: Path) -> Skill:
    if path.resolve() != path:
        raise ValueError("Linked skill directories or files are not supported")
    if not path.is_file():
        raise FileNotFoundError(f"Skill '{path.parent.name}' not found")
    skill = parse_skill(path.read_text(encoding="utf-8"))
    # 目录名是唯一标识，防止另一个目录声明同名技能并覆盖它。
    if skill.name != path.parent.name:
        raise ValueError(f"Skill name '{skill.name}' must match directory '{path.parent.name}'")
    return skill


def load_skill(project_root: Path, name: str) -> Skill:
    """Read only the requested skill, validating the name before building a path."""
    _validate_name(name)
    return _read_skill(project_root.resolve() / ".corecoder" / "skills" / name / "SKILL.md")


@dataclass
class SkillRegistry:
    """One scan's results, including diagnostics for the caller to display."""

    skills: dict[str, Skill] = field(default_factory=dict)
    errors: dict[Path, str] = field(default_factory=dict)


def discover_skills(project_root: Path) -> SkillRegistry:
    """Scan direct children in name order. A broken skill cannot hide its siblings."""
    registry = SkillRegistry()
    root = project_root.resolve() / ".corecoder" / "skills"
    try:
        if root.resolve() != root:
            raise ValueError("Linked skill roots are not supported")
        entries = sorted(root.iterdir(), key=lambda entry: entry.name)
    except FileNotFoundError:
        return registry
    except (OSError, RuntimeError, ValueError) as exc:
        registry.errors[root] = str(exc)
        return registry

    for entry in entries:
        path = entry / "SKILL.md"
        try:
            if not entry.is_dir():
                continue
            skill = _read_skill(path)
            registry.skills[skill.name] = skill
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError, ValueError) as exc:
            registry.errors[path] = str(exc)
    return registry
