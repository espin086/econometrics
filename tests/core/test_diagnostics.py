"""The misspecification battery against statsmodels' own tests, and the unit-root pairing.

Spec 0006 shared-estimators: residual and stationarity diagnostics.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from econometrics.core import diagnostics as diag
from econometrics.core import regression as reg
from econometrics.core.svar import unitroot

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def fit() -> reg.Regression:
    from linearmodels.datasets import mroz

    m = mroz.load().dropna(subset=["wage"])
    return reg.regress(m.lwage, m[["educ", "exper", "expersq"]], robust="none")


def _ref(fit: reg.Regression) -> sm.regression.linear_model.RegressionResultsWrapper:
    return sm.OLS(fit.target, fit.design).fit()


def test_reset_matches_statsmodels(fit: reg.Regression) -> None:
    from statsmodels.stats.diagnostic import linear_reset

    ref = linear_reset(_ref(fit), power=3, test_type="fitted", use_f=True)
    got = diag.reset(fit, 3)
    assert got.statistic == pytest.approx(float(ref.fvalue), rel=1e-6)
    assert got.pvalue == pytest.approx(float(ref.pvalue), rel=1e-6)


def test_breusch_godfrey_matches_statsmodels(fit: reg.Regression) -> None:
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey

    lm, p, _, _ = acorr_breusch_godfrey(_ref(fit), nlags=4)
    got = diag.breusch_godfrey(fit, 4)
    assert got.statistic == pytest.approx(lm, rel=1e-6)
    assert got.pvalue == pytest.approx(p, rel=1e-6)


def test_cooks_distance_matches_statsmodels(fit: reg.Regression) -> None:
    ref = _ref(fit).get_influence().cooks_distance[0]
    got = diag.cooks_distance(fit)
    assert np.allclose(got.cooks_d, ref)
    assert got.threshold == pytest.approx(4 / fit.n_obs)
    assert got.max_d == pytest.approx(float(ref.max()))


def test_breusch_pagan_flags_heteroskedastic_dgp() -> None:
    """Scenario: heteroskedasticity is flagged. Error s.d. rises with the regressor."""
    rng = np.random.default_rng(11)
    x = pd.DataFrame({"x": rng.uniform(0, 3, 500)})
    hetero = reg.regress(1 + x.x + (0.2 + x.x) * rng.normal(size=500), x)
    homo = reg.regress(1 + x.x + rng.normal(size=500), x)
    got = diag.breusch_pagan(hetero)
    assert got.reject and got.pvalue < 0.05
    assert "robust" in got.fix and got.consequence
    assert "reject" in got.verdict
    calm = diag.breusch_pagan(homo)
    assert not calm.reject and calm.fix == "" and "do not reject" in calm.verdict


def test_battery_names_consequence_and_fix(fit: reg.Regression) -> None:
    b = diag.linear_battery(fit)
    assert b.model_class == "linear"
    assert [t.name for t in b.tests] == [
        "RESET",
        "Breusch-Pagan",
        "White",
        "Durbin-Watson",
        "Breusch-Godfrey",
        "Jarque-Bera",
    ]
    for t in b.failed:
        assert t.consequence and t.fix
    report = b.report()
    assert any("VIF" in line for line in report)  # exper and expersq are collinear
    assert any("Cook's distance" in line for line in report)


def test_white_and_jarque_bera_reject_on_bad_errors() -> None:
    rng = np.random.default_rng(7)
    x = pd.DataFrame({"x": rng.uniform(0, 3, 600)})
    y = 1 + x.x + (0.2 + x.x) * rng.standard_t(3, 600)
    f = reg.regress(y, x)
    assert diag.white(f).reject and diag.jarque_bera(f.resid).reject


def test_durbin_watson_flags_serial_correlation() -> None:
    rng = np.random.default_rng(8)
    x = pd.DataFrame({"x": rng.normal(size=400)})
    e = np.zeros(400)
    shocks = rng.normal(size=400)
    for t in range(1, 400):
        e[t] = 0.8 * e[t - 1] + shocks[t]
    assert diag.durbin_watson(reg.regress(1 + x.x + e, x)).reject
    assert not diag.durbin_watson(reg.regress(1 + x.x + shocks, x)).reject


def test_stationarity_separates_random_walk_from_ar1() -> None:
    """Scenario: random walk versus stationary series (AR(1), coefficient 0.5)."""
    rng = np.random.default_rng(1)
    shocks = rng.normal(size=300)
    walk = np.cumsum(shocks)
    ar1 = np.zeros(300)
    for t in range(1, 300):
        ar1[t] = 0.5 * ar1[t - 1] + shocks[t]
    s_walk, s_ar1 = diag.stationarity(walk), diag.stationarity(ar1)
    assert s_walk.conclusion == "unit root" and s_walk.agree
    assert s_ar1.conclusion == "stationary" and s_ar1.agree
    assert diag.integration_order("walk", walk, trend=False).order == 1
    assert diag.integration_order("ar1", ar1, trend=False).order == 0


def test_unit_root_code_is_not_duplicated() -> None:
    """Design 0006: diagnostics re-exports the svar implementation instead of copying it."""
    assert diag.integration_order is unitroot.integration_order
    assert diag.johansen_rank is unitroot.johansen_rank


def test_engle_granger_cointegrated_pair() -> None:
    """Scenario: cointegrated pair. Two series share one stochastic trend."""
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.normal(size=400))
    y = 0.8 * x + rng.normal(size=400)
    got = diag.engle_granger(y, x)
    assert got.reject and got.pvalue < 0.05
    unrelated = np.cumsum(rng.normal(size=400))
    assert not diag.engle_granger(unrelated, x).reject


def test_phillips_perron() -> None:
    rng = np.random.default_rng(2)
    assert not diag.phillips_perron(np.cumsum(rng.normal(size=400))).reject
    assert diag.phillips_perron(rng.normal(size=400)).reject


def test_ljung_box_and_arch() -> None:
    rng = np.random.default_rng(3)
    e = rng.normal(size=500)
    assert not diag.ljung_box(e).reject
    s = np.ones(500)
    for t in range(1, 500):
        s[t] = np.sqrt(0.1 + 0.8 * (s[t - 1] * e[t - 1]) ** 2)
    assert diag.arch_lm(s * e).reject
