# Design: one home for econometrics estimators

## How the overlap was measured

For each pair of code bases, every public top-level function and class was parsed with `ast`,
its docstring removed, and its body unparsed to normalized source. Names present in both were
compared with `difflib.SequenceMatcher`. This finds copies that kept their names. It does not
find the same method written under another name, so the `jjutils` row is by inspection.

| Pair | Public names (A / B) | Same name | Identical | 0.75 to 0.99 | Below 0.75 |
|---|---|---|---|---|---|
| kit time series and diagnostics / `core/svar` | 55 / 65 | 28 | 13 | 7 | 8 |
| kit (all modules) / `sobres` regression, time series, forecast, factors | 199 / 49 | 9 | 2 | 0 | 7 |
| this package `core` / the same `sobres` modules | 160 / 49 | 3 | 0 | 0 | 3 |
| `jjutils` regression and panel / kit | 4 / 199 | 0 | 0 | 0 | 0 |

The eight diverged kit-versus-`core/svar` names are the functions `deterministic`, `integration_order`,
`lag_augmented_wald`, `fit_block_var` and `johansen_rank`, and the records `VarFit`, `Bands` and
`JohansenResult`. Task 7 reads each pair and records which behavior is kept.

The `sobres` forecasting `fit_var` scored 0.03 and 0.04 against both VAR implementations. It
estimates a ridge or Minnesota-prior VAR on scaled returns and is out of scope.

## Module layout

```
core/
  regression.py    OLS/WLS/GLS/FGLS with classical, HC and HAC errors; logit/probit; VIF
  diagnostics.py   RESET, Breusch-Pagan, White, Durbin-Watson, Breusch-Godfrey, Jarque-Bera,
                   Cook's distance, Ljung-Box, ARCH-LM, ADF/KPSS/Phillips-Perron, Engle-Granger
  panel.py         pooled, fixed and random effects; Hausman, Mundlak, Wooldridge, Pesaran CD
  iv.py            2SLS with first-stage and overidentification tests; 3SLS
  did.py           2x2 DiD, event study, sharp RD
  timeseries.py    ARIMA and VECM fits
  svar/            existing; gains granger, sign_restrictions, long_run_impact, stability
```

Unit-root and Johansen code already lives in `core/svar/unitroot.py`. `diagnostics.py` imports
it instead of holding a second copy.

All of it is `core/`: frames and arrays in, frozen dataclasses out, no I/O, no logging. The
existing layering test covers the new files without change.

## Dependencies

`statsmodels` is already a runtime dependency. `linearmodels` goes in a new extra:

```toml
[project.optional-dependencies]
panel = ["linearmodels>=6.0"]
```

`panel.py`, `iv.py` and `did.py` import it inside the function that needs it and raise a
message naming the extra when it is missing. The `dev` extra includes `panel` so CI runs every test.

## Public surface

`docs/PUBLIC_API.md` lists modules, one per line, in a fenced block. A test reads the block,
imports each module, and compares its public names with a committed snapshot
(`tests/fixtures/public_api.json`). Adding a name updates the snapshot in the same commit.
Removing or renaming one fails unless the major version in `__about__.py` also rises.

Rejected: an `__all__`-only rule. It does not catch a removed function, only an unlisted one.

Rejected: a flat `econometrics.api` module re-exporting everything. It doubles every import
path and hides which module owns a function.

## Release on GitHub

The existing `release.yml` creates the tag and GitHub release only after a PyPI publish. Until
#22 is done there is no PyPI publisher, so a version bump would fail at that job. This change
adds a `github` target to the workflow's manual input: it runs the same CI gate and build, skips
both publish jobs, and creates the tag and release with the built files attached. The PyPI path
is unchanged.

Rejected: tagging by hand. It skips the CI gate the release is supposed to prove.

Rejected: GitHub Packages. It has no Python package registry.

## Order of the ports

Regression and diagnostics first, because panel, IV and DiD tests use them. The VAR merge is
last among the ports because it touches code the replication suite covers. The release follows
the last port, and the consumer document follows the release so it can name a real tag.

## What each consumer does afterwards (tracked in its own repository)

| Consumer | Deletes | Keeps |
|---|---|---|
| kit (`econkit`) | bodies of regression, panel, iv, did, diagnostics, timeseries | its command line, calculation records, workflow, and all theory modules; the deleted modules become imports of this package, pinned by tag in the plugin's requirements file |
| `sobres` | `core/regression.py` body, `newey_west_lags`, stationarity tests | its error types and result records as thin adapters; the forecasting VAR; GARCH |
| `jjutils` | the statsmodels and linearmodels calls inside `regression.py` and `panel.py`; `base_regression.py` | its `RegressionAnalysis` and panel classes as thin wrappers that call this package, pinned by tag in `requirements.txt`; data handling, SQLite, Excel, CSV, k-means |
| `econometrics-notebooks-2024` | whole repository archived | the Wooldridge data stays readable in the archive |

`jjutils` pins `pandas==1.5.3` and `statsmodels==0.12.2`. This package needs `pandas>=2.2`,
`statsmodels>=0.14.2` and Python 3.11, so `jjutils` has to lift those pins in the same change
that adds the import. Its plots (residual histogram, Q-Q, leverage) stay in `jjutils`; this
package returns numbers, not figures.

## Diverged VAR pairs (task 7)

Rule: this package's version wins unless a kit test would fail against it, and no existing
`core/svar` behavior changes. Each pair was read side by side. In all eight the numbers are the
same; the kit forked the call surface (defaults, a seed in place of a generator, its own result
record). No kit test fails on a number, so `core/svar` is kept as it is in every row.

| Name | What differs | Kept |
|---|---|---|
| `deterministic` | Kit: `deterministic(n, kind)` with `"n"` (no terms), `"c"`, `"ct"`. Here: `deterministic(nobs, trend, season, period)`, always a constant, optional trend and centred seasonal dummies. The `"c"` and `"ct"` columns are identical. | `core/svar`. The kit loses nothing but `"n"`, which is an empty `(T, 0)` array passed as `det`. The kit has no seasonal dummies. |
| `integration_order` | Kit calls its `stationarity` helper, which drops NaN before testing, and takes `trend` and `alpha` by keyword only. Here `_pair` runs the same `adfuller(autolag="AIC")` and `kpss(nlags="auto")` calls directly. Same p-values, same decision rule. | `core/svar` (`unitroot.py`). NaN is not dropped; `make_dataset` already gives complete rows. |
| `lag_augmented_wald` | Argument order: kit `(y, p, dmax, cause, effect, det="c")`, here `(y, p, dmax, det, cause, effect)` with `det` an array. Kit returns `TestResult` (with `reject` and the null), here `TestStat`. Same statistic, df and p-value. | `core/svar`. |
| `fit_block_var` | Kit accepts `det` as a string or `None` and defaults `nf=1`; here `det` is an array and `nf` is required. Kit checks the observation count before the domestic-block OLS, here after it: same condition, same error. Kit also fills a `method` label. Same coefficients and residuals. | `core/svar`. |
| `johansen_rank` | Kit adds `small_sample` (default `True`) to switch off the Reinsel-Ahn scaling, and takes `trend` by keyword only. Here the scaling is always applied. With defaults the results are identical. | `core/svar`. The unscaled trace statistic is not offered; no kit test uses `small_sample=False`. |
| `VarFit` | Kit gives defaults to `nparams`, `nobs`, `X`, `Y`, adds a `method` label and a `sigma_df` property (`U'U / (T - m - kp)`), and leaves arrays out of `repr` and comparison. Here every field is required and there is no `sigma_df`. | `core/svar`. `sigma_df` is a derived number (`resid.T @ resid / (nobs - X.shape[1])`, the same expression `wald_zero` uses); the kit's statsmodels parity test reads it, so the kit computes it in its adapter. Not added here because task 7 names four additions. |
| `Bands` | Kit adds a `seed` field and field defaults, because its `bootstrap_irf` takes `seed` and builds the generator; here `bootstrap_irf` takes a `numpy.random.Generator` and positional `det`, `horizon`, `draws`. Same resampling, same percentile and Hall intervals. | `core/svar`. The caller owns the generator and records its seed. |
| `JohansenResult` | Kit adds the `small_sample` flag and leaves `beta` out of `repr` and comparison. | `core/svar`, for the reason in the `johansen_rank` row. |

The kit's tests call these functions with the kit's call surface (`fit_var(y, p)` with no `det`,
`lag_augmented_wald(y, 1, 1, cause=..., effect=...)`, `.statistic`, `.reject`, `fit.sigma_df`).
Those calls do not run against `core/svar` unchanged. That is the adapter the kit keeps (see the
consumer table above), not a different result.

The four additions follow the same types. `granger` returns `TestStat` and is the kit's Wald
statistic. `long_run_impact` returns an array. `sign_restrictions` keeps the kit's `seed`
argument and returns `SignResult` (the seed is part of the result, as in the kit). `stability`
returns a `StabilityReport` (`max_root`, `stable`, `moduli`) in place of the kit's `TestResult`
with a NaN p-value; `stable` is `max_root < 1`, the negation of the kit's `reject`.
