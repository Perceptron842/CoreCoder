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


def parse_skill(text: str) -> Skill:
    """Parse a plain name/description header followed by Markdown instructions.

    The header accepts one unquoted key: value per line, not general YAML.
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
        if not separator or key not in {"name", "description"}:
            raise ValueError(f"Expected name or description on line {index + 1}")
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
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", fields["name"]):
        raise ValueError("Skill name must contain lowercase letters or digits separated by optional hyphens")

    instructions = "\n".join(lines[index + 1 :]).strip("\n")
    if not instructions.strip():
        raise ValueError("Missing skill instructions")
    return Skill(fields["name"], fields["description"], instructions)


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
            if path.resolve() != path:
                raise ValueError("Linked skill directories or files are not supported")
            if not path.is_file():
                continue
            skill = parse_skill(path.read_text(encoding="utf-8"))
            # 目录名是唯一标识，防止另一个目录声明同名技能并覆盖它。
            if skill.name != entry.name:
                raise ValueError(f"Skill name '{skill.name}' must match directory '{entry.name}'")
            registry.skills[skill.name] = skill
        except (OSError, RuntimeError, ValueError) as exc:
            registry.errors[path] = str(exc)
    return registry
