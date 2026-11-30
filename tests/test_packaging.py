"""Packaging invariants: version format and pyproject coherence."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from econometrics import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]

# Must match VERSION_RE in .github/scripts/check_release.py.
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.dev\d+)?$")


def test_version_is_semver() -> None:
    assert VERSION_RE.match(__version__), __version__


def test_version_regex_matches_release_script() -> None:
    script = (REPO_ROOT / ".github" / "scripts" / "check_release.py").read_text()
    assert VERSION_RE.pattern in script


def test_pyproject_points_at_about() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert data["tool"]["hatch"]["version"]["path"] == "src/econometrics/__about__.py"
    assert data["project"]["name"] == "econometrics"


def test_changelog_mentions_current_version() -> None:
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text()
    assert f"## [{__version__}]" in changelog, (
        f"CHANGELOG.md has no section for {__version__}; add one before releasing"
    )


def test_distribution_import_and_command_are_econometrics() -> None:
    """Spec 0006 distribution: one name everywhere."""
    from importlib.metadata import distribution

    dist = distribution("econometrics")
    assert dist.metadata["Name"] == "econometrics"
    scripts = {ep.name: ep.value for ep in dist.entry_points if ep.group == "console_scripts"}
    assert scripts == {"econometrics": "econometrics.cli.main:app"}
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/econometrics"]


# History keeps the old name: released notes, the OpenSpec record, and this test.
OLD_NAME_ALLOWED = ("CHANGELOG.md", "openspec/changes/", "tests/test_packaging.py")


def test_no_old_name_outside_history() -> None:
    """Spec 0006 distribution: the old name is gone outside history."""
    import subprocess

    old = ("csuf" + "-fullerton", "csuf" + "_fullerton")
    files = subprocess.run(
        ["git", "ls-files"],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    ).stdout.splitlines()
    hits = []
    for rel in files:
        if rel.startswith(OLD_NAME_ALLOWED):
            continue
        try:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if any(name in text for name in old):
            hits.append(rel)
    assert not hits, f"old package name still in: {hits}"


def test_urls_name_this_repository() -> None:
    """Spec 0006 distribution: project metadata names this repository."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for key, url in data["project"]["urls"].items():
        assert url.startswith("https://github.com/espin086/econometrics"), (key, url)
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "template-python-cli" not in changelog
