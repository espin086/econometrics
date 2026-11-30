# Tasks

Planning: [#26](https://github.com/espin086/econometrics/issues/26) (closed by the planning PR).
Feature: [#25](https://github.com/espin086/econometrics/issues/25) (closed by the last implementation PR).

- [x] P1. Tracking issues #25 (feature) and #26 (plan).
- [x] P2. Proposal, design and spec deltas (`shared-estimators`, `distribution`).
- [x] P3. Name decided: `econometrics`.
- [x] P4. Planning PR #27 merged. The `sobres` choice moved to its tracking issue; nothing is
  archived by this change.

Wave 0: rename, alone in its own PR so the diff is mechanical.

- [x] 0. Rename `csuf-fullerton` / `csuf_fullerton` to `econometrics` with `scripts/rename.py`:
  `src/econometrics/`, `pyproject.toml` (name, script, wheel packages, version path),
  workflows, Dockerfile, Makefile, docs, tests and agent files. Historical text (archived
  changes, changelog entries, issue links) keeps the old name. Proof:
  `tests/test_packaging.py::test_distribution_import_and_command_are_econometrics`,
  `tests/test_packaging.py::test_no_old_name_outside_history`, and `make check` green.

Wave 1: estimators with no dependency on each other's code.

- [x] 1. `core/regression.py`: `regress`, `gls`, `fgls`, `vif_table`, `newey_west_lags`. Proof:
  `tests/core/test_regression.py::test_ols_matches_hand_computed`, `::test_hac_lag_rule`,
  `::test_vif_known_collinear`.
- [x] 2. `core/regression.py`: `discrete_choice` (logit, probit, marginal effects). Proof:
  `tests/core/test_regression.py::test_logit_recovers_simulated_coefficients`.
- [x] 3. `core/diagnostics.py`, reusing `core/svar/unitroot.py`. Proof:
  `tests/core/test_diagnostics.py::test_breusch_pagan_flags_heteroskedastic_dgp`,
  `::test_stationarity_separates_random_walk_from_ar1`, `::test_engle_granger_cointegrated_pair`.

Wave 2: needs the `panel` extra.

- [x] 4. `panel` extra in `pyproject.toml`, the missing-extra error, and `core/panel.py`. Proof:
  `tests/core/test_panel.py::test_fixed_effects_matches_within_estimator`,
  `::test_hausman_rejects_when_effects_correlated`,
  `tests/test_packaging.py::test_panel_extra_declared`,
  `tests/core/test_panel.py::test_missing_extra_names_the_extra`.
- [x] 5. `core/iv.py`. Proof: `tests/core/test_iv.py::test_2sls_recovers_simulated_effect`,
  `::test_weak_instrument_reported`.
- [x] 6. `core/did.py`. Proof: `tests/core/test_did.py::test_did_equals_four_means`,
  `::test_event_study_pre_trend_zero`, `::test_rd_recovers_jump`.

Wave 3: time series.

- [x] 7. Read the eight diverged VAR pairs, record the kept behavior in `design.md`, and add
  `granger`, `sign_restrictions`, `long_run_impact` and `stability` to `core/svar`. Proof:
  `tests/core/svar/test_tests.py::test_granger_size_under_null`,
  `tests/core/svar/test_irf.py::test_sign_restrictions_satisfied_in_every_draw`, and
  `make replicate` unchanged.
- [x] 8. `core/timeseries.py`: `fit_arima`, `fit_vecm`. Proof:
  `tests/core/test_timeseries.py::test_arima_matches_statsmodels`,
  `::test_vecm_recovers_cointegrating_vector`.

Wave 4: surface and release.

- [x] 9. `docs/PUBLIC_API.md`, the snapshot and its test. Proof:
  `tests/test_public_api.py::test_snapshot_matches_code`,
  `::test_removed_name_needs_major_version`.
- [x] 10. Project URLs and changelog links point at this repository. Proof:
  `tests/test_packaging.py::test_urls_name_this_repository`.
- [x] 11. `github` target in `release.yml` and `docs/RELEASING.md`. Proof:
  `tests/test_release_script.py::test_github_target_skips_publish_jobs`.
- [ ] 12. (Bump and changelog done. The release runs when this merges to `main`; the install
  check follows it.) Bump to `0.2.0`, changelog section, run the `github` target, then install the tag in a
  clean environment and import one function from each public module. Proof: the release page
  and the install transcript in the PR.
- [x] 13. `docs/CONSUMERS.md` with the pinned tag and one tracking issue per consumer. Proof:
  `tests/docs/test_consumers.py::test_every_consumer_names_an_issue`.
