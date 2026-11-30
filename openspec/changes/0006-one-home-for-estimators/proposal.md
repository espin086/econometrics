# One home for econometrics estimators

Feature issue: [#25](https://github.com/espin086/econometrics/issues/25). Planning sub-issue:
[#26](https://github.com/espin086/econometrics/issues/26). Related: [#22](https://github.com/espin086/econometrics/issues/22)
(first PyPI release), [#5](https://github.com/espin086/econometrics/issues/5) (workflow).
This is a planning-only change; code starts after the planning PR merges.

## Outcome

```
pip install "econometrics @ git+https://github.com/espin086/econometrics@v0.2.0"
pip install "econometrics[panel] @ git+https://github.com/espin086/econometrics@v0.2.0"
```

```python
from econometrics.core.regression import regress
from econometrics.core.panel import fit_panel, hausman
from econometrics.core.did import did
from econometrics.core.svar.estimate import fit_block_var
```

This package holds the one tested implementation of each estimator. Other projects install a
tagged version and import it; their copies are deleted.

## Why

The same estimators exist in up to four places, and a fix in one copy does not reach the
others. The overlap was measured on 2026-11-30 (method and numbers in `design.md`):

| Where | What overlaps with this package or with each other |
|---|---|
| `econkit` (private agent-plugin kit) | 28 public names shared with `core/svar`; 13 identical bodies, 7 more at 75% similarity or above, 8 that diverged. Holds regression, panel, IV, DiD, RD, ARIMA, VECM and diagnostics that exist nowhere here. |
| `sobres` | 5 names copied from the kit's regression wrapper, plus its own stationarity checks. |
| `jjutils` | OLS and panel class wrappers over the same statsmodels and linearmodels calls. No shared names. |
| `econometrics-notebooks-2024` | One difference-in-differences script. |

No project can depend on this package today: it installs from git, but there is no tag to pin
and no statement of which modules are public.

## What changes

0. **The package is renamed from `csuf-fullerton` to `econometrics`** before anything else
   moves: distribution, import package (`src/econometrics/`), console command, image name,
   docs and tests. It now matches the repository. Nothing was ever released under the old
   name, so there is no alias and no compatibility shim.
   The name `econometrics` on PyPI belongs to an unrelated project, so this package installs
   from a git tag only. If #22 goes ahead, the distribution needs a second, free name there
   (`pyeconometrics` was free on 2026-11-30) while the import stays `econometrics`.
1. **Estimators move in.** New pure modules under `core/`: `regression`, `diagnostics`,
   `panel`, `iv`, `did`, `timeseries` (ARIMA, VECM). The kit's VAR additions that `core/svar`
   lacks (Granger test, sign restrictions, long-run impact, stability report) merge into
   `core/svar`. Each function arrives with its known-answer tests.
2. **Where the two VAR copies differ, this package's version wins** unless a test from the kit
   fails against it. Each such case is recorded in `design.md` before the code changes.
3. **`linearmodels` is an optional extra, `panel`.** `panel`, `iv` and `did` need it. The base
   install stays as it is.
4. **A declared public surface.** `docs/PUBLIC_API.md` lists the importable modules. A test
   compares the list with the code, so removing a public name without a major version fails CI.
5. **A tagged GitHub release.** `v0.2.0` is tagged and released on GitHub with the wheel and
   sdist attached. Git installs pin the tag. The project URLs in `pyproject.toml` and the
   changelog links point at this repository.
6. **Downstream replacement is tracked, not done, here.** `docs/CONSUMERS.md` names each
   project, the copy it deletes and the issue that tracks it.

## Non-goals

- Economic theory calculators (micro, macro, games, decision theory). They are not
  econometrics and stay in the kit.
- Data handling helpers. They stay in `jjutils`, which imports this package for estimation.
- The portfolio forecasting VAR in `sobres` (ridge and Minnesota BVAR on scaled returns). It
  shares 3% of its body with `fit_var` here and is a different estimator.
- The PyPI release (#22). This change needs only the git tag.
- Editing or archiving any other repository. Those are separate issues in those repositories.

## Open decisions for the maintainer

1. **Name. Decided 2026-11-30: `econometrics`**, installed from git. See "What changes", item 0.
2. **`sobres` and PyPI.** `sobres` publishes to PyPI, and PyPI rejects an upload whose metadata
   has a direct URL dependency, in extras as well. With a git-only package there are two ways:
   (a) `sobres` lists the git tag in a requirements file, outside its published metadata, and
   `pip install sobres` alone does not bring the estimators; or (b) #22 publishes this package
   to PyPI under a free distribution name and `sobres` depends on that. Recommended: (b).
3. **Archive list.** Recommended: archive `econometrics-notebooks-2024` after task 6 covers its
   script. Keep `jjutils` (data handling; its regression and panel classes import this
   package) and `Econ` (a book scaffold with no estimator code).

## Risks and rollback

- **A port changes a number.** Every moved function keeps its known-answer tests, and the VAR
  merge runs the existing replication suite. A changed result fails `make check`.
- **A public promise made too early.** The surface starts small and versions below 1.0 may
  still change; consumers pin an exact tag.
- **Rollback.** Each task is one commit. Reverting a task removes one module and its tests.
  Consumers stay on their pinned tag until they choose to move.
