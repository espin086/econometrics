"""docs/CONSUMERS.md names an issue and a released tag for every consumer (change 0006)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ISSUE = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+/issues/\d+")
TAG = re.compile(r"`v(\d+\.\d+\.\d+)`")


def consumer_rows() -> list[list[str]]:
    text = (ROOT / "docs" / "CONSUMERS.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("|")]
    body = rows[2:]  # header and separator
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in body]


def test_every_consumer_names_an_issue() -> None:
    """Scenario: every consumer row has an issue link and a tag that CHANGELOG.md describes."""
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    rows = consumer_rows()
    assert len(rows) >= 4
    for row in rows:
        consumer, pin, *_rest, issue = row
        assert ISSUE.search(issue), f"{consumer}: no tracking issue link"
        tag = TAG.fullmatch(pin)
        assert tag, f"{consumer}: pin {pin!r} is not a version tag"
        assert f"## [{tag.group(1)}]" in changelog, f"{consumer}: {pin} is not in CHANGELOG.md"
