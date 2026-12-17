"""Contract for the project skill format."""

import pytest

from corecoder.skills import Skill, discover_skills, parse_skill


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


def _write_skill(root, name):
    path = root / ".corecoder" / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: {name}\ndescription: 中文说明\n---\nRun {name}", encoding="utf-8")
    return path


def test_missing_directory_is_empty_and_not_created(tmp_path):
    registry = discover_skills(tmp_path)
    assert registry.skills == registry.errors == {}
    assert not (tmp_path / ".corecoder").exists()


def test_registers_direct_children_in_name_order(tmp_path):
    review = _write_skill(tmp_path, "review")
    _write_skill(tmp_path, "add-tests")
    root = review.parent.parent
    (root / "README.md").write_text("ignored")
    (root / "examples" / "nested").mkdir(parents=True)
    (root / "examples" / "nested" / "SKILL.md").write_text("ignored")

    registry = discover_skills(tmp_path)
    assert list(registry.skills) == ["add-tests", "review"]
    assert registry.skills["review"] == Skill("review", "中文说明", "Run review")
    assert registry.errors == {}


def test_bad_skills_report_paths_without_overwriting_good_skills(tmp_path):
    _write_skill(tmp_path, "review")
    duplicate = _write_skill(tmp_path, "shadow")
    duplicate.write_text("---\nname: review\ndescription: Duplicate\n---\nOther instructions")
    malformed = _write_skill(tmp_path, "broken")
    malformed.write_text("no header")
    invalid = _write_skill(tmp_path, "binary")
    invalid.write_bytes(b"\xff")

    registry = discover_skills(tmp_path)
    assert list(registry.skills) == ["review"]
    assert registry.skills["review"].instructions == "Run review"
    assert set(registry.errors) == {duplicate, malformed, invalid}
    assert "must match directory" in registry.errors[duplicate]
    assert "Expected ---" in registry.errors[malformed]


def test_rescan_returns_fresh_snapshot(tmp_path):
    path = _write_skill(tmp_path, "review")
    before = discover_skills(tmp_path)
    path.unlink()
    assert discover_skills(tmp_path).skills == {}
    assert "review" in before.skills


def test_reports_invalid_skill_root(tmp_path):
    root = tmp_path / ".corecoder" / "skills"
    root.parent.mkdir()
    root.touch()
    registry = discover_skills(tmp_path)
    assert registry.skills == {}
    assert root in registry.errors


def test_linked_file_is_rejected(tmp_path):
    external = _write_skill(tmp_path / "other", "review")
    path = tmp_path / ".corecoder" / "skills" / "review" / "SKILL.md"
    path.parent.mkdir(parents=True)
    try:
        path.symlink_to(external)
    except OSError as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")
    registry = discover_skills(tmp_path)
    assert registry.skills == {}
    assert "Linked" in registry.errors[path]
