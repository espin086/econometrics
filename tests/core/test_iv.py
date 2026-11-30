"""IV, 2SLS, LIML, GMM and 3SLS: simulated DGPs, the Mroz textbook cases, the weak-instrument flag.

Spec 0006 shared-estimators: instrumental variables.
"""

from __future__ import annotations

import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from econometrics.core import iv

warnings.simplefilter("ignore")

# Wooldridge (2020), Introductory Econometrics, 7th ed., Examples 15.1, 15.5 and 15.8 (MROZ,
# working women; rows with a wage).
MROZ_TOLERANCE = 5e-4
MROZ_CASES: list[dict[str, Any]] = [
    {
        "name": "simple IV, fatheduc for educ (Example 15.1)",
        "endogenous": ["educ"],
        "instruments": ["fatheduc"],
        "exogenous": [],
        "coef": {"educ": 0.0591},
        "se": {"educ": 0.0351},
    },
    {
        "name": "2SLS, motheduc and fatheduc for educ (Example 15.5)",
        "endogenous": ["educ"],
        "instruments": ["motheduc", "fatheduc"],
        "exogenous": ["exper", "expersq"],
        "coef": {"educ": 0.0614, "exper": 0.0442},
        "se": {"educ": 0.0314, "exper": 0.0134},
        "ols_coef": {"educ": 0.1075},
        "sargan": 0.378,
        "sargan_p": 0.539,
    },
]


@pytest.fixture(scope="module")
def mroz() -> pd.DataFrame:
    from linearmodels.datasets import mroz as mroz_data

    return mroz_data.load().dropna(subset=["wage"]).copy()


def _endogenous(seed: int, n: int, first_stage: float) -> pd.DataFrame:
    """y = 1 + 1.0 x + u with x = first_stage * z + u + v: u is in both x and the error."""
    rng = np.random.default_rng(seed)
    z, u, v = rng.normal(size=(3, n))
    x = first_stage * z + u + v
    return pd.DataFrame({"y": 1 + 1.0 * x + u, "x": x, "z": z})


def test_2sls_recovers_simulated_effect() -> None:
    """Scenario: 2SLS recovers the effect OLS misses (true effect 1.0, strong instrument)."""
    r = iv.iv_regress(_endogenous(seed=21, n=5000, first_stage=1.0), "y", ["x"], ["z"])
    assert r.method == "2SLS" and r.n_obs == 5000
    assert r.first_stage_f["x"] > 10 and r.weak == ()
    assert abs(r.coef("x") - 1.0) < 3 * r.terms["x"].se
    # plim b_OLS = 1 + Cov(x, u) / Var(x) = 1 + 1/3
    ols = r.ols_terms["x"]
    assert abs(ols.coefficient - 1.0) > 3 * ols.se
    assert ols.coefficient == pytest.approx(4 / 3, abs=0.03)
    assert r.endogeneity is not None and r.endogeneity.reject
    assert r.overid is None  # exactly identified


def test_weak_instrument_reported() -> None:
    """Scenario: weak instrument is reported (first-stage F below 10)."""
    d = _endogenous(seed=0, n=500, first_stage=0.02)
    # the classical first-stage F of x on (1, z), computed here independently of the estimator
    design = np.column_stack([np.ones(len(d)), d.z])
    resid = d.x - design @ np.linalg.lstsq(design, d.x, rcond=None)[0]
    tss = float(((d.x - d.x.mean()) ** 2).sum())
    f_stat = (tss - float(resid @ resid)) / (float(resid @ resid) / (len(d) - 2))
    assert f_stat < 10
    r = iv.iv_regress(d, "y", ["x"], ["z"])
    assert r.first_stage_f["x"] < iv.WEAK_F
    assert r.weak == ("x",)
    assert "weak" in r.report()[0]


@pytest.mark.parametrize("case", MROZ_CASES, ids=lambda c: str(c["name"]))
def test_mroz_replication(mroz: pd.DataFrame, case: dict[str, Any]) -> None:
    r = iv.iv_regress(
        mroz,
        "lwage",
        case["endogenous"],
        case["instruments"],
        case["exogenous"],
        cov_type="unadjusted",
    )
    for k, v in case["coef"].items():
        assert r.coef(k) == pytest.approx(v, abs=MROZ_TOLERANCE), k
    for k, v in case["se"].items():
        assert r.terms[k].se == pytest.approx(v, abs=MROZ_TOLERANCE), k
    for k, v in case.get("ols_coef", {}).items():
        assert r.ols_terms[k].coefficient == pytest.approx(v, abs=MROZ_TOLERANCE)
    if "sargan" in case:
        assert r.overid is not None
        assert r.overid.statistic == pytest.approx(case["sargan"], abs=MROZ_TOLERANCE)
        assert r.overid.pvalue == pytest.approx(case["sargan_p"], abs=MROZ_TOLERANCE)
    else:
        assert r.overid is None  # exactly identified


def test_iv_report_has_first_stage_and_endogeneity(mroz: pd.DataFrame) -> None:
    r = iv.iv_regress(mroz, "lwage", ["educ"], ["motheduc", "fatheduc"], ["exper", "expersq"])
    assert r.first_stage_f["educ"] > 10 and not r.weak
    assert 0 < r.first_stage_partial_r2["educ"] < 1
    assert r.endogeneity is not None and r.endogeneity.name == "Durbin-Wu-Hausman"
    assert r.durbin is not None
    text = "\n".join(r.report())
    assert "first-stage F" in text and "OLS is biased" in text


def test_liml_and_gmm_close_to_2sls(mroz: pd.DataFrame) -> None:
    args = (mroz, "lwage", ["educ"], ["motheduc", "fatheduc"], ["exper", "expersq"])
    base = iv.iv_regress(*args).coef("educ")
    for m in ("liml", "gmm"):
        r = iv.iv_regress(*args, method=m)
        assert r.coef("educ") == pytest.approx(base, abs=0.002)
        assert r.endogeneity is None and r.overid is not None
    # GMM has no unadjusted covariance; the fit falls back to robust and still estimates
    g = iv.iv_regress(*args, method="gmm", cov_type="unadjusted")
    assert g.coef("educ") == pytest.approx(base, abs=0.002)


def test_clustered_errors_keep_the_point_estimate(mroz: pd.DataFrame) -> None:
    args = (mroz, "lwage", ["educ"], ["motheduc", "fatheduc"], ["exper", "expersq"])
    base = iv.iv_regress(*args)
    clusters = pd.Series(np.arange(len(mroz)) % 40, index=mroz.index)
    c = iv.iv_regress(*args, cov_type="clustered", clusters=clusters)
    assert c.cov_type == "clustered"
    assert c.coef("educ") == pytest.approx(base.coef("educ"), abs=1e-12)


def test_three_sls_recovers_structure() -> None:
    rng = np.random.default_rng(1)
    n = 2000
    z1, z2, e1, e2 = rng.normal(size=(4, n))
    y2 = 1 + z2 + 0.5 * e1 + e2
    y1 = 2 + 0.7 * y2 + z1 + e1
    d = pd.DataFrame({"y1": y1, "y2": y2, "z1": z1, "z2": z2})
    s = iv.three_sls({"eq1": "y1 ~ 1 + z1 + [y2 ~ z2]"}, d)
    assert s.method == "3SLS" and s.n_obs == n
    assert s.equations["eq1"]["y2"].coefficient == pytest.approx(0.7, abs=0.05)
    two = iv.three_sls({"eq1": "y1 ~ 1 + z1 + [y2 ~ z2]"}, d, method="2sls")
    assert two.method == "2SLS"
    assert two.equations["eq1"]["y2"].coefficient == pytest.approx(0.7, abs=0.05)


def test_bad_method_and_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    d = _endogenous(seed=2, n=200, first_stage=1.0)
    with pytest.raises(ValueError, match="method must be"):
        iv.iv_regress(d, "y", ["x"], ["z"], method="ols")
    monkeypatch.setitem(sys.modules, "linearmodels", None)
    with pytest.raises(ImportError, match=r"econometrics\[panel\]"):
        iv.iv_regress(d, "y", ["x"], ["z"])
    with pytest.raises(ImportError, match=r"econometrics\[panel\]"):
        iv.three_sls({"eq1": "y ~ 1 + [x ~ z]"}, d)
