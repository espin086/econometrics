# Changelog

All notable changes to this project are recorded here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[SemVer](https://semver.org/). A push to `main` whose version has no GitHub
release yet creates the tag and the release (see `docs/RELEASING.md`).

## [Unreleased]

### Documentation

- README rewritten value first: why it matters, what you can do with it, then setup (#34).

## [0.2.0] - 2026-11-30

### Changed

- The package is renamed from `csuf-fullerton` to `econometrics`: the distribution, the import package and the command. Nothing was released under the old name, so there is no alias (#25, change 0006).
- Project links point at `github.com/espin086/econometrics`.
- Releases are GitHub releases: the default release target tags the version and attaches the wheel and sdist, and nothing is uploaded to PyPI. The name `econometrics` on PyPI belongs to an unrelated project, so the `pypi` and `testpypi` targets are refused until the distribution has its own name there. Install with `pip install "econometrics @ git+https://github.com/espin086/econometrics@v0.2.0"` (change 0006).

### Added

- `core.regression`: OLS, WLS, GLS and FGLS with classical, HC0 to HC3, Newey-West and clustered standard errors, VIF, and logit, probit and Poisson with average marginal effects (#25, change 0006).
- `core.diagnostics`: RESET, Breusch-Pagan, White, Durbin-Watson, Breusch-Godfrey, Jarque-Bera, Cook's distance, Ljung-Box, ARCH-LM, the ADF/KPSS pair, Phillips-Perron and Engle-Granger, each reporting the null, the consequence of a rejection and the usual fix (change 0006).
- `core.panel`, `core.iv` and `core.did`: pooled, fixed-effects and random-effects models with Hausman, Mundlak, Wooldridge and Pesaran tests; 2SLS, LIML, GMM and 3SLS with first-stage and overidentification tests; 2x2 difference-in-differences, event study and sharp regression discontinuity. They need the new `panel` extra (`linearmodels`) and name it when it is missing (change 0006).
- `core.timeseries`: ARIMA and VECM fits (change 0006).
- `core.svar`: Granger causality test, sign-restricted identification, long-run impact matrix and a stability report (change 0006).
- A declared public API (`docs/PUBLIC_API.md`) with a snapshot test: removing a public name fails CI unless the major version rises (change 0006).
- `docs/CONSUMERS.md`: the projects that should import this package, the copy each deletes and its tracking issue (change 0006).
- `svar` command: block-exogenous SVAR (Cushman and Zha 1997) estimated block by block, recursive identification, bootstrap impulse-response bands that keep the restriction in every draw, FEVD, historical decomposition, Sims-corrected LR and lag-augmented Wald tests of the restriction, and a `run.json` audit record (#2, change 0002).
- `screen` command: grades every theory-admissible foreign/domestic split on theory and on statistics separately (unit roots, Johansen rank, bootstrap Toda-Yamamoto block Wald with Holm correction, weak exogeneity, instantaneous causality, Clark-West, DirectLiNGAM ordering), ranks them, and checks headline impulse responses for robustness (#2, change 0004).
- `fetch` command: FRED and IMF SDMX series from a TOML recipe into one aligned CSV with a sources sidecar (change 0004).
- `init` command: stores a FRED API key in the OS keychain or a `0600` file; `FRED_API_KEY` takes precedence (change 0004).
- Nicaragua example (`examples/nicaragua/`) and report (`reports/nicaragua/report.md`, Word version, estimation-sample and candidate CSVs).
- Brazil time-varying SVAR results as a preprint-style paper, `papers/brazil-time-varying-svar.pdf`: theory, data, method, results, robustness and references, linked to the source at a fixed commit (#20).
- `tvsvar` command: time-varying block-exogenous SVARs for a small open economy whose main trading partner changes. M0 constant baseline with Chow and bootstrap sup-LR stability tests; M1 trade-weighted SVAR (`star` GVAR loading and `interacted` variants) with impulse responses at frozen trade weights, draw-by-draw difference bands and bootstrap LR tests of time variation; M2 kernel time-varying SVAR (Giraitis, Kapetanios and Yates 2014) with a bandwidth guard; M3 TVP-VAR with stochastic volatility (Primiceri 2005, Del Negro and Primiceri 2015 sampler order) on a precision-based smoother. Block exogeneity holds at every date and in every draw (#16, change 0005).
- `trade-weights` command: annual goods exports plus imports by partner from IMF IMTS, for moving-average trade weights (change 0005).
- `replicate` command and `replication/` registry: simulation-recovery, software-parity (statsmodels VAR and Kalman smoother, change 0002 estimator) and published-result cases (Primiceri 2005 volatility peak, Cesa-Bianchi et al. 2012 direction, Nicaragua regression) with SHA-256-pinned fixtures, golden values, `scorecard.json` and `replication.md`. The fast suite runs in `make check` and CI; the full suite runs by `workflow_dispatch` (change 0005).
- Brazil example (`examples/brazil/`) and report (`reports/brazil/report.md`) with every output rebuilt by `scripts/reproduce_brazil.sh`; `scripts/reproduce_nicaragua.sh` and `scripts/compare_outputs.py` rebuild and verify the Nicaragua report; `QUICKSTART.md` walks through both (change 0005).
- Secret scanning: `make secrets` (gitleaks over history and the working tree), GitHub secret scanning with push protection, and a test that the FRED key never reaches fetched data or records (change 0005).

### Changed

- PR gates exempt bot authors (Dependabot) from the OpenSpec, CHANGELOG, title and issue gates; the version gate still applies. Dependabot commits now use `build(deps)` / `ci(deps)` prefixes. The Claude review and conformance jobs skip bot PRs and, when `ANTHROPIC_API_KEY` is unset, warn and pass instead of failing (#10).

- Every pull request closes a GitHub issue. PR gate 5 checks GitHub's `closingIssuesReferences`, and a `pr-issue-link` hook stops Claude Code and Codex from opening an unlinked PR. Planning PRs close a `Plan:` sub-issue (#7).

## [0.1.0] - 2026-09-16

### Added

- Template scaffolding: `src/` layout with pure `core/` and thin `cli/`, architecture tests,
  CI (ruff, mypy, pytest matrix, build smoke, Docker build + Trivy, pip-audit, CodeQL),
  version-gated release to PyPI, Docker Hub and GHCR, PR gates (OpenSpec, CHANGELOG,
  SemVer, Conventional Commits), Claude PR review, the shared Claude/Codex harness under
  `.claude/` and `.agents/`, and a `context-lake/` folder for non-code project context.

[Unreleased]: https://github.com/espin086/econometrics/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/espin086/econometrics/releases/tag/v0.2.0
[0.1.0]: https://github.com/espin086/econometrics/releases/tag/v0.1.0
