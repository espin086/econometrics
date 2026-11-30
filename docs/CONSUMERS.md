# Consumers

Projects that should import this package instead of keeping their own copy of an estimator.
Each one pins an exact tag (see `docs/RELEASING.md`) and tracks its own replacement in the
issue named here. Nothing in this repository edits those projects.

| Consumer | Pin | Deletes | Keeps | Tracking issue |
|---|---|---|---|---|
| `econkit` (private agent-plugin kit) | `v0.2.0` | the bodies of its regression, panel, IV, DiD, diagnostics and time-series modules | its command line, calculation records, workflow and all theory modules; the deleted modules become imports of this package, pinned in the plugin's requirements file | [espin086/claude-harness#317](https://github.com/espin086/claude-harness/issues/317) |
| `sobres` | `v0.2.0` | the body of `core/regression.py`, `newey_west_lags`, its stationarity tests | its error types and result records as thin adapters; the forecasting VAR; GARCH | [AI-Solutions-Lab-LLC/sobres#215](https://github.com/AI-Solutions-Lab-LLC/sobres/issues/215) |
| `jjutils` | `v0.2.0` | the statsmodels and linearmodels calls inside `regression.py` and `panel.py`; `base_regression.py` | its regression and panel classes as wrappers over this package; plots; data handling | [espin086/jjutils#33](https://github.com/espin086/jjutils/issues/33) |
| `econometrics-notebooks-2024` | `v0.2.0` | its difference-in-differences script (covered by `core.did`); the repository is archived | the Wooldridge data stays readable in the archive | [espin086/claude-harness#317](https://github.com/espin086/claude-harness/issues/317) |

`sobres` publishes to PyPI, which rejects a git-URL dependency in package metadata. Its issue
records the choice between a requirements-file pin and waiting for a PyPI release of this
package under a name it owns (#22).

## What consumers adapt

This package's call surface is the one in `docs/PUBLIC_API.md`. Where a consumer's copy used
different defaults or its own result record, it keeps a thin adapter. The VAR differences are
listed in `openspec/changes/0006-one-home-for-estimators/design.md`, "Diverged VAR pairs".
