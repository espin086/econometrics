<p align="center">
  <img src="docs/assets/banner.svg" alt="econometrics: test which variables are exogenous before you estimate the SVAR" width="100%">
</p>

**Helps students and applied economists show which outside variables a small economy can be treated as independent of, then measure how foreign shocks move its output and prices, with every result rebuildable from code.**

[![CI](https://github.com/espin086/econometrics/actions/workflows/ci.yml/badge.svg)](https://github.com/espin086/econometrics/actions/workflows/ci.yml)
[![CodeQL](https://github.com/espin086/econometrics/actions/workflows/codeql.yml/badge.svg)](https://github.com/espin086/econometrics/actions/workflows/codeql.yml)
[![License](https://img.shields.io/github/license/espin086/econometrics)](https://github.com/espin086/econometrics/blob/main/LICENSE)

## Why it matters

Many papers on small open economies, such as ECON 505 research papers and M.A. VAR theses at CSUF,
assume that foreign variables (US interest rates, world commodity prices) are not moved by the home
economy. Standard and recursive SVARs are easy in EViews or Stata. The block-exogenous SVAR that
encodes this assumption (Cushman and Zha 1997) is not, and neither tool helps a researcher defend the
foreign/domestic split to a committee. The usual test also misleads on data in levels: in a simulation
in this repository (an I(1) simulation, T = 150, 300 draws; see
[design.md section 6](openspec/changes/0004-exogeneity-screening/design.md#6-validation)), the standard Wald
test rejects a true restriction 37 percent of the time at a nominal 5 percent. This package runs the better test, ranks every admissible split, and estimates the
SVAR for the one you choose.

## What you can do with it

| You want to | econometrics gives you |
|---|---|
| Defend which variables are foreign | A ranked list of every split your theory allows, with theory grade and statistical verdict kept separate, a recommendation and a runner-up |
| Measure how a foreign shock moves home output and prices | Impulse responses with confidence bands, variance decompositions and block-exogeneity tests for the split you pick |
| Find out whether transmission changed when trade partners changed | Three time-varying models (M1 to M3), checked first with stability tests (M0), with responses frozen at early and late trade weights |
| Skip the manual data cleanup | One command that pulls FRED and IMF series from a recipe file into one aligned table, plus annual trade weights by partner |
| Trust the estimators | A replication suite that checks every estimator against simulated known answers, reference software and published results |
| Rerun a result exactly | A `run.json` beside each `screen`, `svar` and `tvsvar` output with the input file's hash, every setting, the seed and the package version |
| Reuse the estimators in your own project | Importable regression, panel, instrumental-variable, difference-in-differences, diagnostic and time-series functions |
| Study another country | Copy the Nicaragua example, edit one data recipe and one theory file |

## See it in action

When China replaced the United States as Brazil's largest trading partner, how much more did Brazil's
output respond to Chinese activity? The first panel shows the answer from the Brazil report: the change
in the response of industrial production, using 2009 and 2019 trade weights against 2000, with 68 percent
bands. At month 8 the 2019 response is 1.93 points higher than the 2000 response (68 percent band 1.92 to
2.70). For context, the peak response to a one standard deviation Chinese shock is 1.80 percent with 2019
weights and 0.69 percent with 2000 weights.

![Change in Brazil's responses to Chinese and US activity under 2009 and 2019 trade weights, against 2000](reports/brazil/outputs/m1_p4/frozen_diff.png)

Full write-ups, each rebuilt from code by the commands in [QUICKSTART.md](QUICKSTART.md): the
[Nicaragua report](reports/nicaragua/report.md) (block-exogenous SVAR, with the exogeneity screen) and the
[Brazil report](reports/brazil/report.md) (time-varying SVAR).

## Get started

```bash
make install                  # venv, editable install, dev tools
.venv/bin/econometrics fetch examples/nicaragua/data.toml --out data/nicaragua.csv
.venv/bin/econometrics screen data/nicaragua.csv examples/nicaragua/theory.toml --out results/screen
.venv/bin/econometrics svar data/nicaragua.csv --foreign ffr,us_ip,commodity,ni_er \
  --domestic ni_ip,ni_cpi,ni_m2 --lags 4 --seasonal --dmax 2 --draws 1000 --bands hall --out results/svar
```

`screen` writes `screen.md`, `candidates.csv`, figures and `run.json`. `svar` writes `svar.md`, `irf.csv`,
`irf.png` and `run.json`. A FRED API key is optional (`econometrics init` stores one); without it, `fetch`
uses FRED's public CSV download. [QUICKSTART.md](QUICKSTART.md) walks through the full Nicaragua and
Brazil rebuilds.

## How it works

You describe your variables in two small files: a data recipe (which FRED or IMF series, which
transform) and a theory file (a prior for each variable with a reason and a citation). The package
fetches and aligns the data, screens every foreign block the theory allows, estimates the SVAR or a
time-varying version for the split you choose, and writes a report-ready table, figures and a `run.json`
that records everything needed to repeat the run.

```mermaid
flowchart LR
    D[Data recipe] --> F[fetch]
    F --> S[screen: rank every admissible split]
    T[Theory file] --> S
    S --> V[svar or tvsvar for the split you choose]
    V --> O[Tables, figures and run.json]
```

**Built with**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Typer](https://img.shields.io/badge/Typer-000000?logo=typer&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black)
![pre-commit](https://img.shields.io/badge/pre--commit-FAB040?logo=pre-commit&logoColor=black)
![OpenSpec](https://img.shields.io/badge/OpenSpec-444444)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

## Status and roadmap

In use, version 0.2.0 (alpha), released as a GitHub release; it is not on PyPI because that name belongs
to an unrelated project. The Nicaragua and Brazil reports were built with it, and four other projects are
moving their own copies of the regression, panel and time-series code onto it ([docs/CONSUMERS.md](docs/CONSUMERS.md)).

Not done yet:

- **A PyPI release.** Needs a distribution name the project owns; the `pypi` release targets are refused until then.
- **Consumers switching over.** Each of the projects in [docs/CONSUMERS.md](docs/CONSUMERS.md) tracks its own replacement in an issue.

Open the [issues](https://github.com/espin086/econometrics/issues) for current work.

## For developers

### Commands

| Command | What it answers |
|---|---|
| `econometrics init` | Stores your FRED API key securely (OS keychain, or a `0600` file) |
| `econometrics fetch` | Downloads FRED and IMF series from a recipe into one aligned CSV |
| `econometrics screen` | Which variables are exogenous to the domestic economy, judged by theory and by the data, across every candidate split |
| `econometrics svar` | Impulse responses, variance decompositions and the block-exogeneity tests for the split you choose |
| `econometrics trade-weights` | Annual exports plus imports by partner (IMF IMTS) for trade weights |
| `econometrics tvsvar` | Time-varying SVARs: stability tests (M0), trade-weighted SVAR (M1), kernel SVAR (M2), TVP-VAR with stochastic volatility (M3). Details in [docs/tvsvar.md](docs/tvsvar.md) |
| `econometrics replicate` | The evaluation suite: every estimator against simulated known answers, reference software and published results |

### The screen, in one paragraph

You write a theory file that gives each variable a prior (`exogenous`, `candidate`, `endogenous`) with a
reason and a citation. The screen enumerates every foreign block that theory allows, then for each one
runs the tests applied researchers use: Toda-Yamamoto lag-augmented Granger tests (valid when series have
unit roots) with a bootstrap p-value and a Holm correction across candidates, the Sims-corrected LR test,
instantaneous causality, weak exogeneity of the foreign block when the system is cointegrated, a
Clark-West out-of-sample test, information criteria, residual and stability checks, and a DirectLiNGAM
causal ordering of the residuals as advisory evidence on contemporaneous direction. Each candidate gets a
theory grade and a statistical verdict, kept separate, and a rank. The report names a recommendation and a
runner-up and shows whether the headline impulse responses keep their sign across every surviving
specification and alternative ordering. It recommends; you choose.

Why separate grades: Granger tests only speak to lags. Whether the foreign block reacts to domestic
shocks within the month is an identifying assumption that the data cannot test without non-Gaussianity,
so the report says which claims rest on data and which on theory. Design and sources:
`openspec/changes/0004-exogeneity-screening/design.md`.

### Install options

```bash
make install        # venv, editable install, dev tools, pre-commit hooks
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"   # without make
```

Python 3.11 or later.

### Use it as a library

Other projects install a tagged release and import the estimators. The package is not on PyPI (that name
belongs to an unrelated project), so install from this repository:

```bash
pip install "econometrics[panel] @ git+https://github.com/espin086/econometrics@v0.2.0"
```

```python
from econometrics.core.regression import regress
from econometrics.core.panel import fit_panel
from econometrics.core.svar.estimate import fit_block_var
```

[docs/PUBLIC_API.md](docs/PUBLIC_API.md) lists the importable modules and what may change between releases.

### FRED API key

The key is looked up in this order:

1. `FRED_API_KEY` environment variable
2. OS keychain (service `econometrics`), written by `econometrics init`
3. `~/.config/econometrics/credentials.toml`, mode `0600`, written by `init --file` or when no keychain is available

`init` reads the key with a hidden prompt and never prints it; `init --check` makes one FRED request to
verify it. Without a key, `fetch` falls back to FRED's public CSV download. The key is never written to
outputs, logs or `run.json`.

### Another country

Copy `examples/nicaragua/`, then edit:

- `data.toml`: one `[[series]]` per variable. `source = "fred"` takes an `id`; `source = "imf"` takes a
  `dataflow` and `filters` on the IMF SDMX dimensions. `transform` is `level`, `log` or `log100`. FRED
  holds mostly annual data for small economies, so monthly domestic series usually come from the IMF.
- `theory.toml`: priors with reasons, candidate size bounds, alternative orderings of the domestic block,
  and the `[[headline]]` responses you want checked for robustness.

### Layout

```
src/econometrics/core/svar/         estimator, tests, screening, report text (pure, no I/O)
src/econometrics/core/tvsvar/       time-varying models M0 to M3, trade weights, simulations
src/econometrics/core/replication/  replication cases and their functions
src/econometrics/core/recipe.py     data recipe parsing and alignment
src/econometrics/data/              FRED and IMF drivers, credential storage
src/econometrics/cli/               Typer commands and matplotlib figures
examples/{nicaragua,brazil}/        data recipes and theory files
reports/{nicaragua,brazil}/         reports and committed outputs
replication/                        cases, pinned fixtures and the scripts that make them
scripts/reproduce_*.sh              rebuild a report's outputs from code
openspec/changes/                   0002 (estimator), 0004 (screening), 0005 (time-varying), 0006 (estimator home) specs
```

### Contributing

Spec-driven (OpenSpec): issue, planning change, then implementation. `make check` runs ruff, mypy, the
offline test suite, `openspec validate` and the fast replication suite; `make secrets` runs gitleaks over
history and the working tree. See [CONTRIBUTING.md](CONTRIBUTING.md) and
[docs/AGENT-HARNESS.md](docs/AGENT-HARNESS.md). The repository started from a Python CLI template; release
and hosting docs are in [docs/RELEASING.md](docs/RELEASING.md) and
[docs/HOSTING-PROFILES.md](docs/HOSTING-PROFILES.md).

## License

MIT, see [LICENSE](LICENSE).
