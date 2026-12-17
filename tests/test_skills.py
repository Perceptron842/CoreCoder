"""Contract for the project skill format."""

import pytest

from corecoder.skills import Skill, parse_skill


def test_parse_skill_preserves_markdown_and_chinese_text():
    text = """---
name: code-review
description: 审查代码: 检查边界条件
---

    example()
---
## 输出
按严重程度列出问题。
"""
    expected = Skill("code-review", "审查代码: 检查边界条件", "    example()\n---\n## 输出\n按严重程度列出问题。")
    assert parse_skill(text) == expected
    assert parse_skill("\ufeff" + text.replace("\n", "\r\n")) == expected


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("# No header", "Expected ---"),
        ("---\nname: review", "Missing closing"),
        ("---\ndescription: Review\n---\nCheck", "Missing field: name"),
        ("---\nname: review\n---\nCheck", "Missing field: description"),
        ("---\nname: review\nname: other\n---\nCheck", "Duplicate field: name"),
        ("---\ndescription:  \n---\nCheck", "Empty field: description"),
        ("---\nextra: true\n---\nCheck", "line 2"),
        ("---\nname review\n---\nCheck", "line 2"),
        ("---\nname: review\ndescription: Review\n---\n  ", "Missing skill instructions"),
    ],
)
def test_invalid_skill(text, error):
    with pytest.raises(ValueError, match=error):
        parse_skill(text)


@pytest.mark.parametrize("name", ["../review", "a/b", "a\\b", "-review", "review-", "a--b", "Code Review"])
def test_invalid_skill_name(name):
    with pytest.raises(ValueError, match="Skill name"):
        parse_skill(f"---\nname: {name}\ndescription: Review\n---\nCheck")
