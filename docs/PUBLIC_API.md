# Public API

These are the modules other projects may import. Everything else under `econometrics` is
internal and can change in any release.

```
econometrics.core.regression
econometrics.core.diagnostics
econometrics.core.panel
econometrics.core.iv
econometrics.core.did
econometrics.core.timeseries
econometrics.core.svar.data
econometrics.core.svar.estimate
econometrics.core.svar.irf
econometrics.core.svar.sign
econometrics.core.svar.bootstrap
econometrics.core.svar.tests
econometrics.core.svar.unitroot
econometrics.core.svar.model
```

| Module | What it holds |
|---|---|
| `core.regression` | OLS, WLS, GLS, FGLS with classical, HC, HAC and clustered errors; VIF; logit, probit, Poisson |
| `core.diagnostics` | RESET, Breusch-Pagan, White, Durbin-Watson, Breusch-Godfrey, Jarque-Bera, Cook's distance, Ljung-Box, ARCH-LM, ADF/KPSS, Phillips-Perron, Engle-Granger |
| `core.panel` | pooled, fixed and random effects; Hausman, Mundlak, Wooldridge, Pesaran CD (needs the `panel` extra) |
| `core.iv` | 2SLS, LIML, GMM, 3SLS with first-stage and overidentification tests (needs the `panel` extra) |
| `core.did` | 2x2 difference-in-differences, event study, sharp regression discontinuity (event study needs the `panel` extra) |
| `core.timeseries` | ARIMA and VECM |
| `core.svar.*` | VAR and block-exogenous VAR estimation, impulse responses, FEVD, sign restrictions, bootstrap bands, Granger and exogeneity tests, lag selection, unit roots and Johansen rank, the SVAR pipeline |

## The promise

- A module's public names are its `__all__` when it has one, otherwise the functions and
  classes it defines whose names do not start with an underscore.
- `tests/fixtures/public_api.json` records those names. `tests/test_public_api.py` fails when
  the code and the snapshot differ.
- Adding a name: run `python scripts/public_api.py --write` and commit the snapshot with the code.
- Removing or renaming a name is allowed only in a release that raises the major version.
- Below 1.0 the argument lists of these functions may still change in a minor release. Pin an
  exact tag (see `docs/RELEASING.md`).

The time-varying SVAR (`core.tvsvar`), the replication harness (`core.replication`), the
screening pipeline and the command line are not part of this surface.
