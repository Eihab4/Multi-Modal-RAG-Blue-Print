from pathlib import Path

from paths import REPO_ROOT

LINE_LIMIT = 1000


def find_long_files(root: Path, limit: int) -> list[Path]:
    """Python files under root with more than limit lines."""
    long_files = []
    for path in sorted(root.rglob("*.py")):
        with path.open(encoding="utf-8") as handle:
            if sum(1 for _ in handle) > limit:
                long_files.append(path)
    return long_files


def test_no_python_file_is_longer_than_1000_lines() -> None:
    offenders = find_long_files(REPO_ROOT / "src", LINE_LIMIT) + find_long_files(
        REPO_ROOT / "tests", LINE_LIMIT
    )
    assert offenders == [], f"files over {LINE_LIMIT} lines: {offenders}"


def test_the_line_rule_reports_a_long_file(tmp_path: Path) -> None:
    (tmp_path / "long.py").write_text("x = 1\n" * 1001, encoding="utf-8")
    (tmp_path / "fine.py").write_text("x = 1\n" * 1000, encoding="utf-8")
    assert find_long_files(tmp_path, LINE_LIMIT) == [tmp_path / "long.py"]
