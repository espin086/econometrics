"""Contract tests for ``.github/scripts/check_release.py``.

The script's stdout is appended to ``$GITHUB_OUTPUT``, which accepts only
``key=value`` lines and fails the job on anything else. These tests run every
decision path with the index call stubbed and assert that contract, so a stray
informational print can never again turn a push to ``main`` red.
"""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_release.py"

# What $GITHUB_OUTPUT will accept: a bare key, "=", then anything.
OUTPUT_LINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_release", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    target: str,
    enabled: str,
    index: Callable[[str, str], set[str] | None],
) -> tuple[dict[str, str], str]:
    """Run ``main()`` and return parsed stdout outputs plus raw stderr."""
    module = load_script()
    monkeypatch.setenv("TARGET", target)
    monkeypatch.setenv("RELEASE_ENABLED", enabled)
    monkeypatch.setattr(module, "released_versions", index)
    # The index paths are refused for the name `econometrics`; test them as if owned.
    monkeypatch.setattr(module, "INDEX_NAME_IS_OURS", True)
    module.main()
    out, err = capsys.readouterr()

    lines = [line for line in out.splitlines() if line.strip()]
    for line in lines:
        assert OUTPUT_LINE.match(line), (
            f"stdout line is not key=value and would fail $GITHUB_OUTPUT: {line!r}"
        )
    return dict(line.split("=", 1) for line in lines), err


def test_disarmed_publishes_nothing_and_keeps_stdout_clean(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs, err = run(monkeypatch, capsys, target="pypi", enabled="", index=lambda *_: None)
    assert outputs["publish"] == "false"
    assert outputs["target"] == "pypi"
    assert "not armed" in err, "the human explanation belongs on stderr"


def test_armed_first_release_publishes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs, _ = run(monkeypatch, capsys, target="pypi", enabled="true", index=lambda *_: None)
    assert outputs["publish"] == "true"


def test_armed_existing_version_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from econometrics import __version__

    outputs, err = run(
        monkeypatch, capsys, target="pypi", enabled="true", index=lambda *_: {__version__}
    )
    assert outputs["publish"] == "false"
    assert "already on pypi" in err


def test_testpypi_rehearsal_ignores_arming(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs, _ = run(monkeypatch, capsys, target="testpypi", enabled="", index=lambda *_: None)
    assert outputs["publish"] == "true"
    assert outputs["target"] == "testpypi"


def test_every_mode_emits_exactly_the_three_outputs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for target, enabled in (("pypi", ""), ("pypi", "true"), ("testpypi", "")):
        outputs, _ = run(monkeypatch, capsys, target=target, enabled=enabled, index=lambda *_: None)
        assert set(outputs) == {"version", "target", "publish"}, (target, enabled, outputs)


def run_github(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *, exists: bool
) -> tuple[dict[str, str], str]:
    module = load_script()
    monkeypatch.delenv("TARGET", raising=False)  # github is the default
    monkeypatch.setattr(module, "github_release_exists", lambda *_: exists)
    module.main()
    out, err = capsys.readouterr()
    lines = [line for line in out.splitlines() if line.strip()]
    assert all(OUTPUT_LINE.match(line) for line in lines), out
    return dict(line.split("=", 1) for line in lines), err


def test_github_is_the_default_target_and_releases_an_untagged_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs, err = run_github(monkeypatch, capsys, exists=False)
    assert outputs["target"] == "github" and outputs["publish"] == "true"
    assert set(outputs) == {"version", "target", "publish"}
    assert "will be tagged and released" in err


def test_github_existing_release_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs, err = run_github(monkeypatch, capsys, exists=True)
    assert outputs["publish"] == "false"
    assert "already exists" in err


@pytest.mark.parametrize("target", ["pypi", "testpypi"])
def test_index_targets_are_refused_for_a_name_we_do_not_own(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], target: str
) -> None:
    module = load_script()
    assert module.INDEX_NAME_IS_OURS is False
    monkeypatch.setenv("TARGET", target)
    monkeypatch.setenv("RELEASE_ENABLED", "true")
    monkeypatch.setattr(module, "released_versions", lambda *_: None)
    with pytest.raises(SystemExit):
        module.main()
    out, err = capsys.readouterr()
    assert out == "" and "unrelated project" in err


WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"


def job_runs(condition: str, target: str, results: dict[str, str]) -> bool:
    """Evaluate a job's ``if:`` for a publishing run with the given target."""
    expr = " ".join(condition.split())
    expr = expr.replace("needs.decide.outputs.publish", "'true'")
    expr = expr.replace("needs.decide.outputs.target", repr(target))
    for job, outcome in results.items():
        expr = expr.replace(f"needs.{job}.result", repr(outcome))
    expr = expr.replace("always()", "True").replace("&&", " and ").replace("||", " or ")
    assert re.fullmatch(r"[\w\s'()=!-]+", expr), expr
    return bool(eval(expr, {"__builtins__": {}}))  # noqa: S307


def test_github_target_skips_publish_jobs() -> None:
    """Spec 0006 distribution: GitHub release without an index publish."""
    import yaml

    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    dispatch = workflow[True]["workflow_dispatch"]["inputs"]["target"]  # YAML reads `on` as True
    assert dispatch["options"] == ["github", "testpypi", "pypi"] and dispatch["default"] == "github"
    jobs = workflow["jobs"]
    assert jobs["github-release"]["needs"] == ["decide", "build", "publish-pypi", "publish-image"]
    skipped = {"build": "success", "publish-pypi": "skipped", "publish-image": "skipped"}
    assert not job_runs(jobs["publish-pypi"]["if"], "github", {})
    assert not job_runs(jobs["publish-image"]["if"], "github", {})
    assert job_runs(jobs["github-release"]["if"], "github", skipped)
    # A build failure never releases.
    assert not job_runs(jobs["github-release"]["if"], "github", {**skipped, "build": "failure"})
    # The index paths keep their behaviour.
    done = {"build": "success", "publish-pypi": "success", "publish-image": "success"}
    assert job_runs(jobs["publish-pypi"]["if"], "pypi", {})
    assert job_runs(jobs["publish-image"]["if"], "pypi", {})
    assert job_runs(jobs["github-release"]["if"], "pypi", done)
    assert not job_runs(jobs["github-release"]["if"], "pypi", {**done, "publish-pypi": "failure"})
    assert job_runs(jobs["publish-pypi"]["if"], "testpypi", {})
    assert not job_runs(jobs["publish-image"]["if"], "testpypi", {})
    assert not job_runs(
        jobs["github-release"]["if"], "testpypi", {**done, "publish-image": "skipped"}
    )
