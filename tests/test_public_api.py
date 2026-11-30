"""The declared public surface (spec 0006 distribution: declared public surface)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

from econometrics import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "public_api.py"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("public_api", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_snapshot_matches_code() -> None:
    """Scenario: the public names of every listed module equal the committed snapshot."""
    tool = load_script()
    surface = tool.current_surface(tool.DOC.read_text(encoding="utf-8"))
    recorded = json.loads(tool.SNAPSHOT.read_text(encoding="utf-8"))
    assert sorted(recorded["modules"]) == sorted(surface), "module list differs from the doc"
    problems = tool.compare(
        recorded["modules"], surface, int(recorded["major"]), tool.major_of(__version__)
    )
    assert not problems, "\n".join(problems)
    assert all(names for names in surface.values()), "a listed module exports nothing"


def test_removed_name_needs_major_version() -> None:
    """Scenario: a name missing from the code fails unless the major version rose."""
    tool = load_script()
    snapshot = {"pkg.mod": ["fit", "old_name"]}
    current = {"pkg.mod": ["fit"]}
    same_major = tool.compare(snapshot, current, 0, 0)
    assert len(same_major) == 1
    assert "without a major version increase" in same_major[0]
    assert "pkg.mod.old_name" in same_major[0], "the missing item must be named"
    # After a major bump the removal is allowed, but the snapshot must be rewritten.
    bumped = tool.compare(snapshot, current, 0, 1)
    assert len(bumped) == 1 and "--write" in bumped[0]
    assert tool.compare(current, current, 0, 1) == []


def test_added_name_must_be_recorded() -> None:
    tool = load_script()
    problems = tool.compare({"pkg.mod": ["fit"]}, {"pkg.mod": ["fit", "new"]}, 0, 0)
    assert len(problems) == 1 and "pkg.mod.new" in problems[0]


def test_listed_modules_reads_the_first_fenced_block() -> None:
    tool = load_script()
    text = "# Title\n\n```\npkg.a\n\npkg.b\n```\n\n```\nignored\n```\n"
    assert tool.listed_modules(text) == ["pkg.a", "pkg.b"]
