# econometrics

Block-exogenous structural VARs for small open economies, with a screen that decides which
variables can be treated as exogenous before the SVAR is estimated.

Built for ECON 505 research papers and M.A. VAR theses at CSUF. Standard and recursive SVARs are
easy in EViews or Stata; block-exogenous SVARs (Cushman and Zha 1997) are not, and neither tool
helps you justify the split between foreign and domestic variables. This package does both.

Applications: [Nicaragua report](reports/nicaragua/report.md) (block-exogenous SVAR) and
[Brazil report](reports/brazil/report.md) (time-varying SVAR as China replaced the United States
as Brazil's largest trading partner). Start with [QUICKSTART.md](QUICKSTART.md) to rebuild both
from code.

## What it does

| Command | What it answers |
|---|---|
| `econometrics init` | Stores your FRED API key securely (OS keychain, or a `0600` file) |
| `econometrics fetch` | Downloads FRED and IMF series from a recipe into one aligned CSV |
| `econometrics screen` | Which variables are exogenous to the domestic economy, judged by theory and by the data, across every candidate split |
| `econometrics svar` | Impulse responses, variance decompositions and the block-exogeneity tests for the split you choose |
| `econometrics trade-weights` | Annual exports plus imports by partner (IMF IMTS) for trade weights |
| `econometrics tvsvar` | Time-varying SVARs: stability tests (M0), trade-weighted SVAR (M1), kernel SVAR (M2), TVP-VAR with stochastic volatility (M3) |
| `econometrics replicate` | The evaluation suite: every estimator against simulated known answers, reference software and published results |

### The screen, in one paragraph

You write a theory file that gives each variable a prior (`exogenous`, `candidate`,
`endogenous`) with a reason and a citation. The screen enumerates every foreign block that
theory allows, then for each one runs the tests applied researchers use: Toda-Yamamoto
lag-augmented Granger tests (valid when series have unit roots) with a bootstrap p-value and a
Holm correction across candidates, the Sims-corrected LR test, instantaneous causality, weak
exogeneity of the foreign block when the system is cointegrated, a Clark-West out-of-sample
test, information criteria, residual and stability checks, and a DirectLiNGAM causal ordering
of the residuals as advisory evidence on contemporaneous direction. Each candidate gets a
theory grade and a statistical verdict, kept separate, and a rank. The report names a
recommendation and a runner-up and shows whether the headline impulse responses keep their
sign across every surviving specification and alternative ordering. It recommends; you choose.

Why separate grades: Granger tests only speak to lags. Whether the foreign block reacts to
domestic shocks within the month is an identifying assumption that the data cannot test
without non-Gaussianity, so the report says which claims rest on data and which on theory.
Design and sources: `openspec/changes/0004-exogeneity-screening/design.md`.

## Quick start

```
make install                  # venv + editable install + dev tools
.venv/bin/econometrics init # optional; paste a key from https://fred.stlouisfed.org/docs/api/api_key.html

econometrics fetch examples/nicaragua/data.toml --out data/nicaragua.csv
econometrics screen data/nicaragua.csv examples/nicaragua/theory.toml --out results/screen
econometrics svar data/nicaragua.csv \
  --foreign ffr,us_ip,commodity,ni_er --domestic ni_ip,ni_cpi,ni_m2 \
  --lags 4 --seasonal --dmax 2 --draws 1000 --bands hall --out results/svar
```

`screen` writes `screen.md`, `candidates.csv`, figures and `run.json`. `svar` writes `svar.md`,
`irf.csv` (responses, bands and FEVD in long form), `irf.png` and `run.json`. Every `run.json`
records the input file's SHA-256, every setting and the package version, so a run can be
repeated exactly.

## Use it as a library

Other projects install a tagged release and import the estimators. The package is not on PyPI
(that name belongs to an unrelated project), so install from this repository:

```bash
pip install "econometrics[panel] @ git+https://github.com/espin086/econometrics@v0.2.0"
```

```python
from econometrics.core.regression import regress
from econometrics.core.panel import fit_panel
from econometrics.core.svar.estimate import fit_block_var
```

`docs/PUBLIC_API.md` lists the importable modules and what may change between releases.

## FRED API key

The key is looked up in this order:

1. `FRED_API_KEY` environment variable
2. OS keychain (service `econometrics`), written by `econometrics init`
3. `~/.config/econometrics/credentials.toml`, mode `0600`, written by `init --file` or when
   no keychain is available

`init` reads the key with a hidden prompt and never prints it; `init --check` makes one FRED
request to verify it. Without a key, `fetch` falls back to FRED's public CSV download. The key is
never written to outputs, logs or `run.json`.

## Another country

Copy `examples/nicaragua/`, then edit:

- `data.toml`: one `[[series]]` per variable. `source = "fred"` takes an `id`; `source = "imf"`
  takes a `dataflow` and `filters` on the IMF SDMX dimensions. `transform` is `level`, `log` or
  `log100`. FRED holds mostly annual data for small economies, so monthly domestic series
  usually come from the IMF.
- `theory.toml`: priors with reasons, candidate size bounds, alternative orderings of the
  domestic block, and the `[[headline]]` responses you want checked for robustness.

## Layout

```
src/econometrics/core/svar/  estimator, tests, screening, report text (pure, no I/O)
src/econometrics/core/tvsvar/  time-varying models M0 to M3, trade weights, simulations
src/econometrics/core/replication/  replication cases and their functions
src/econometrics/core/recipe.py  data recipe parsing and alignment
src/econometrics/data/       FRED and IMF drivers, credential storage
src/econometrics/cli/        Typer commands and matplotlib figures
examples/{nicaragua,brazil}/   data recipes and theory files
reports/{nicaragua,brazil}/    reports and committed outputs
replication/                   cases, pinned fixtures and the scripts that make them
scripts/reproduce_*.sh         rebuild a report's outputs from code
openspec/changes/              0002 (estimator), 0004 (screening), 0005 (time-varying) specs
```

## Contributing

Spec-driven (OpenSpec): issue, planning change, then implementation. `make check` runs ruff,
mypy, the offline test suite, `openspec validate` and the fast replication suite; `make secrets`
runs gitleaks over history and the working tree. See `CONTRIBUTING.md` and
`docs/AGENT-HARNESS.md`. The repository started from a Python CLI template; release and hosting
docs are in `docs/RELEASING.md` and `docs/HOSTING-PROFILES.md`.
