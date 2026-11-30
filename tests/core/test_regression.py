"""Regression against hand-computed answers, statsmodels and the Mroz textbook numbers.

Spec 0006 shared-estimators: regression with stated error assumptions; discrete choice.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from econometrics.core import regression as reg

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def mroz() -> pd.DataFrame:
    from linearmodels.datasets import mroz as mroz_data

    return mroz_data.load().dropna(subset=["wage"]).copy()


def test_ols_matches_hand_computed() -> None:
    """Scenario: OLS matches a hand-computed answer.

    x = 1..10, y = 1 + 2x + e with e = +1, -1, +1, ... Then Sxx = 82.5, Sxe = -5, so
    b = 2 - 5/82.5 = 64/33 and a = 12 - 5.5 b = 4/3. SSR = 10 - 25/82.5 = 320/33,
    s^2 = SSR/8 = 40/33, se(b) = sqrt(s^2/Sxx) = 4/33 and
    se(a) = sqrt(s^2 (1/10 + 5.5^2/82.5)) = sqrt(56/99).
    """
    x = np.arange(1.0, 11.0)
    e = np.array([1.0, -1.0] * 5)
    r = reg.regress(1 + 2 * x + e, x.reshape(-1, 1), robust="none")
    assert r.method == "OLS" and r.robust == "none" and r.n_obs == 10
    assert r.coef("x1") == pytest.approx(64 / 33, abs=1e-10)
    assert r.coef("const") == pytest.approx(4 / 3, abs=1e-10)
    assert r.terms["x1"].se == pytest.approx(4 / 33, abs=1e-10)
    assert r.terms["const"].se == pytest.approx(math.sqrt(56 / 99), abs=1e-10)


def test_ols_matches_textbook(mroz: pd.DataFrame) -> None:
    # Wooldridge (2020) Example 15.1, OLS column: educ 0.1075 (0.0141) on the Mroz sample
    r = reg.regress(mroz.lwage, mroz[["educ", "exper", "expersq"]], robust="none")
    assert r.coef("educ") == pytest.approx(0.1075, abs=5e-4)
    assert r.terms["educ"].se == pytest.approx(0.0141, abs=5e-4)
    assert r.n_obs == 428


@pytest.mark.parametrize("kind", ["hc0", "hc1", "hc2", "hc3"])
def test_hc_errors_match_statsmodels(mroz: pd.DataFrame, kind: str) -> None:
    x = mroz[["educ", "exper"]]
    r = reg.regress(mroz.lwage, x, robust=kind)
    ref = sm.OLS(mroz.lwage.to_numpy(), sm.add_constant(x.to_numpy())).fit(cov_type=kind.upper())
    assert np.allclose([t.se for t in r.terms.values()], ref.bse, atol=1e-12)


def test_hac_lag_rule() -> None:
    """Scenario: HAC lag rule. floor(4 (100/100)^(2/9)) = 4, and the result reports it."""
    assert reg.newey_west_lags(100) == 4
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"x": rng.normal(size=100)})
    y = 1 + 2 * x.x + rng.normal(size=100)
    r = reg.regress(y, x, robust="hac")
    assert r.robust == "hac" and r.hac_lags == 4
    ref = sm.OLS(y.to_numpy(), sm.add_constant(x.to_numpy())).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4}
    )
    assert np.allclose([t.se for t in r.terms.values()], ref.bse)


def test_cluster_and_wls() -> None:
    rng = np.random.default_rng(4)
    g = np.repeat(np.arange(40), 10)
    x = pd.DataFrame({"x": rng.normal(size=400)})
    y = 1 + 0.5 * x.x + rng.normal(size=40)[g] + rng.normal(size=400)
    r = reg.regress(y, x, robust="cluster", groups=g)
    ref = sm.OLS(y.to_numpy(), sm.add_constant(x.to_numpy())).fit(
        cov_type="cluster", cov_kwds={"groups": g}
    )
    assert np.allclose([t.se for t in r.terms.values()], ref.bse)
    w = 1 / (1 + x.x**2)
    rw = reg.regress(y, x, robust="none", weights=w)
    refw = sm.WLS(y.to_numpy(), sm.add_constant(x.to_numpy()), weights=w.to_numpy()).fit()
    assert rw.method == "WLS" and np.allclose(rw.coef("x"), refw.params[1])
    with pytest.raises(ValueError, match="needs groups"):
        reg.regress(y, x, robust="cluster")


def test_gls_and_fgls_recover_slope() -> None:
    rng = np.random.default_rng(5)
    n = 2000
    x = pd.DataFrame({"x": rng.uniform(1, 5, n)})
    sd = np.exp(0.4 * x.x)
    y = 1 + 2 * x.x + sd * rng.normal(size=n)
    g = reg.gls(y, x, sd**2)
    f = reg.fgls(y, x)
    assert g.method == "GLS" and f.method == "FGLS"
    assert g.coef("x") == pytest.approx(2, abs=0.15)
    assert f.coef("x") == pytest.approx(2, abs=0.15)
    assert f.terms["x"].se < reg.regress(y, x).terms["x"].se


def test_vif_known_collinear() -> None:
    """Scenario: collinearity is reported. One column is another plus small noise."""
    rng = np.random.default_rng(6)
    a = rng.normal(size=200)
    x = pd.DataFrame({"a": a, "b": a + 0.01 * rng.normal(size=200), "c": rng.normal(size=200)})
    vif = reg.vif_table(x)
    assert vif["a"] > 10 and vif["b"] > 10 and vif["c"] < 2
    assert reg.vif_table(x[["c"]]) == {"c": 1.0}
    r = reg.regress(a + rng.normal(size=200), x)
    assert set(r.vif_flags) == {"a", "b"}


def test_logit_recovers_simulated_coefficients() -> None:
    """Scenario: logit recovers simulated coefficients (20,000 draws, fixed seed)."""
    rng = np.random.default_rng(7)
    n = 20_000
    x = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    truth = {"const": -0.5, "x1": 1.0, "x2": -0.7}
    index = truth["const"] + truth["x1"] * x.x1 + truth["x2"] * x.x2
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-index))).astype(float)
    fit = reg.discrete_choice(y, x, model="logit")
    assert fit.n_obs == n
    for name, value in truth.items():
        term = fit.terms[name]
        assert abs(term.coefficient - value) < 3 * term.se, name


def test_discrete_marginal_effects_match_statsmodels() -> None:
    from linearmodels.datasets import mroz as mroz_data

    d = mroz_data.load()
    cols = ["nwifeinc", "educ", "exper", "expersq", "age", "kidslt6", "kidsge6"]
    for model, cls in (("probit", sm.Probit), ("logit", sm.Logit)):
        f = reg.discrete_choice(d.inlf, d[cols], model=model)
        ref = cls(d.inlf.to_numpy(), sm.add_constant(d[cols].to_numpy())).fit(disp=0).get_margeff()
        assert np.allclose([t.coefficient for t in f.marginal_effects.values()], ref.margeff)
    # Wooldridge (2020) Example 17.1: probit coefficient on kidslt6 is -0.868
    probit = reg.discrete_choice(d.inlf, d[cols], model="probit")
    assert probit.terms["kidslt6"].coefficient == pytest.approx(-0.868, abs=1e-3)
    with pytest.raises(ValueError, match="model must be"):
        reg.discrete_choice(d.inlf, d[cols], model="tobit")


def test_bad_inputs() -> None:
    with pytest.raises(ValueError, match="robust must be"):
        reg.regress([1.0] * 30, np.arange(30.0).reshape(-1, 1), robust="bogus")
    with pytest.raises(ValueError, match="observations"):
        reg.regress([1.0, 2.0, 3.0], np.arange(3.0).reshape(-1, 1))
