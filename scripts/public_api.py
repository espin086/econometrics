"""Snapshot of the public surface other projects may import (change 0006).

    python scripts/public_api.py            # compare the code with the snapshot
    python scripts/public_api.py --write    # rewrite the snapshot after adding a name

``docs/PUBLIC_API.md`` lists the public modules in a fenced block. A module's public names
are its ``__all__`` when it has one, otherwise the functions and classes it defines whose
names do not start with an underscore. The snapshot records those names and the major
version they were recorded under. Removing or renaming a name is allowed only when the
major version in ``__about__.py`` is higher than the recorded one.
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "PUBLIC_API.md"
SNAPSHOT = ROOT / "tests" / "fixtures" / "public_api.json"


def listed_modules(doc_text: str) -> list[str]:
    """Module paths from the first fenced block of ``docs/PUBLIC_API.md``."""
    match = re.search(r"```[a-z]*\n(.*?)```", doc_text, re.DOTALL)
    if not match:
        raise ValueError("docs/PUBLIC_API.md has no fenced block listing the public modules")
    return [line.strip() for line in match.group(1).splitlines() if line.strip()]


def public_names(module_name: str) -> list[str]:
    module = importlib.import_module(module_name)
    declared = getattr(module, "__all__", None)
    if declared is not None:
        return sorted(declared)
    return sorted(
        name
        for name, obj in vars(module).items()
        if not name.startswith("_")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
        and obj.__module__ == module_name
    )


def current_surface(doc_text: str) -> dict[str, list[str]]:
    return {name: public_names(name) for name in listed_modules(doc_text)}


def major_of(version: str) -> int:
    return int(version.split(".")[0])


def compare(
    snapshot: dict[str, list[str]],
    current: dict[str, list[str]],
    snapshot_major: int,
    current_major: int,
) -> list[str]:
    """Problems that should fail CI; an empty list means the snapshot matches the code."""
    problems: list[str] = []
    recorded = {f"{mod}.{name}" for mod, names in snapshot.items() for name in names}
    present = {f"{mod}.{name}" for mod, names in current.items() for name in names}
    removed = sorted(recorded - present)
    added = sorted(present - recorded)
    if removed and current_major <= snapshot_major:
        problems.append(
            "public names were removed without a major version increase "
            f"(still {current_major}.x): {', '.join(removed)}"
        )
    elif removed:
        problems.append(
            f"public names were removed under major {current_major}; record it with "
            f"`python scripts/public_api.py --write`: {', '.join(removed)}"
        )
    if added:
        problems.append(
            "public names are missing from the snapshot; run "
            f"`python scripts/public_api.py --write`: {', '.join(added)}"
        )
    return problems


def read_version() -> str:
    about = (ROOT / "src" / "econometrics" / "__about__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', about, re.MULTILINE)
    if not match:
        raise ValueError("no __version__ in __about__.py")
    return match.group(1)


def main(argv: list[str]) -> int:
    surface = current_surface(DOC.read_text(encoding="utf-8"))
    major = major_of(read_version())
    if "--write" in argv:
        payload = {"major": major, "modules": surface}
        SNAPSHOT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {SNAPSHOT.relative_to(ROOT)}: {sum(map(len, surface.values()))} names")
        return 0
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    problems = compare(recorded["modules"], surface, int(recorded["major"]), major)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
