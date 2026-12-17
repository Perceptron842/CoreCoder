"""Parse a project's SKILL.md without reading files or calling the model."""
# 定义Skill数据结构，解析Markdown，校验字段

import re
from dataclasses import dataclass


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
