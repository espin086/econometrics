"""Panel estimators against the within estimator, Baltagi's Grunfeld table and simulated DGPs.

Spec 0006 shared-estimators: panel estimators. Spec 0006 distribution: optional panel extra.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from econometrics.core import panel

warnings.simplefilter("ignore")

# Baltagi (2021), Econometric Analysis of Panel Data, 6th ed., Table 2.1 and the Hausman example
# in section 4.3 (Grunfeld investment, 10 firms, 1935-1954): coefficient and standard error.
BALTAGI = {
    "pooled": {"value": (0.116, 0.006), "capital": (0.231, 0.025)},
    "fe": {"value": (0.110, 0.012), "capital": (0.310, 0.017)},
    "re": {"value": (0.110, 0.010), "capital": (0.308, 0.017)},
}
BALTAGI_HAUSMAN = 2.33


@pytest.fixture(scope="module")
def grunfeld() -> pd.DataFrame:
    g = sm.datasets.grunfeld.load_pandas().data
    g = g[g.firm != "American Steel"].copy()
    g["year"] = g.year.astype(int)
    return g


def _correlated_effects(seed: int = 0) -> pd.DataFrame:
    """y = x + 2 a_i + e with x = a_i + noise, so the unit effect correlates with x."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(80):
        a = rng.normal()
        for t in range(6):
            x = a + rng.normal()
            rows.append({"i": i, "t": t, "x": x, "y": 1.0 * x + 2 * a + rng.normal()})
    return pd.DataFrame(rows)


def test_fixed_effects_matches_within_estimator() -> None:
    """Scenario: fixed effects equals the within estimator (balanced fixture, 1e-10)."""
    rng = np.random.default_rng(11)
    n, t = 30, 8
    unit = np.repeat(np.arange(n), t)
    alpha = rng.normal(size=n)[unit]
    x1 = alpha + rng.normal(size=n * t)
    x2 = rng.normal(size=n * t)
    y = 1.5 * x1 - 0.8 * x2 + 3 * alpha + rng.normal(size=n * t)
    d = pd.DataFrame({"i": unit, "t": np.tile(np.arange(t), n), "x1": x1, "x2": x2, "y": y})

    def demean(v: np.ndarray) -> np.ndarray:
        return (v.reshape(n, t) - v.reshape(n, t).mean(axis=1, keepdims=True)).ravel()

    within = np.linalg.lstsq(np.column_stack([demean(x1), demean(x2)]), demean(y), rcond=None)[0]
    f = panel.fit_panel(d, "y", ["x1", "x2"], estimator="fe", entity="i", time="t")
    assert f.balanced and f.n_entities == n and f.n_periods == t and f.n_obs == n * t
    assert f.coef("x1") == pytest.approx(within[0], abs=1e-10)
    assert f.coef("x2") == pytest.approx(within[1], abs=1e-10)


def test_hausman_rejects_when_effects_correlated() -> None:
    """Scenario: Hausman rejects under correlated effects.

    y = x + a_i + e with x = 0.5 a_i + noise: the unit effect is correlated with the regressor,
    so RE is inconsistent (its slope is pulled above 1) while FE stays at 1.
    """
    rng = np.random.default_rng(0)
    n, t = 200, 3
    unit = np.repeat(np.arange(n), t)
    a = rng.normal(size=n)[unit]
    x = 0.5 * a + rng.normal(size=n * t)
    y = x + a + rng.normal(size=n * t)
    d = pd.DataFrame({"i": unit, "t": np.tile(np.arange(t), n), "x": x, "y": y})
    fe = panel.fit_panel(d, "y", ["x"], estimator="fe", entity="i", time="t", cov_type="unadjusted")
    re = panel.fit_panel(d, "y", ["x"], estimator="re", entity="i", time="t", cov_type="unadjusted")
    h = panel.hausman(fe, re)
    assert h.statistic > 0 and h.df == 1
    assert h.pvalue < 0.05 and h.reject
    assert h.fix  # a rejection names the fix (use fixed effects)
    assert abs(fe.coef("x") - 1.0) < 3 * fe.terms["x"].se
    assert re.coef("x") - 1.0 > 3 * re.terms["x"].se
    assert re.theta is not None and 0 < re.theta < 1


def test_missing_extra_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario: missing extra gives a fix."""
    monkeypatch.setitem(sys.modules, "linearmodels", None)
    with pytest.raises(ImportError, match=r"econometrics\[panel\]"):
        panel.fit_panel(_correlated_effects(), "y", ["x"], entity="i", time="t")
    with pytest.raises(ImportError, match=r"econometrics\[panel\]"):
        panel.compare(_correlated_effects(), "y", ["x"], entity="i", time="t")


@pytest.mark.parametrize("est", ["pooled", "fe", "re"])
def test_baltagi_table(grunfeld: pd.DataFrame, est: str) -> None:
    f = panel.fit_panel(
        grunfeld,
        "invest",
        ["value", "capital"],
        estimator=est,
        entity="firm",
        time="year",
        cov_type="unadjusted",
    )
    for name, (coef, se) in BALTAGI[est].items():
        assert round(f.coef(name), 3) == pytest.approx(coef, abs=1e-3), name
        assert round(f.terms[name].se, 3) == pytest.approx(se, abs=1e-3), name
    assert f.n_entities == 10 and f.n_periods == 20 and f.balanced
    assert f.cluster is None


def test_hausman_and_comparison(grunfeld: pd.DataFrame) -> None:
    c = panel.compare(grunfeld, "invest", ["value", "capital"], entity="firm", time="year")
    assert c.hausman.statistic == pytest.approx(BALTAGI_HAUSMAN, abs=0.01)
    assert not c.hausman.reject and c.preferred == "re"
    assert c.fe.cov_type == "clustered" and c.fe.cluster == "entity"
    assert c.serial.reject  # Grunfeld errors are serially correlated within firms
    assert c.serial.fix  # the result names the fix (cluster by entity)


def test_comparison_prefers_fe_when_effects_correlated() -> None:
    # with effects this strong V_FE - V_RE is negative in the sample, so the classic statistic
    # is negative and compare() falls back to the Mundlak regression form
    c = panel.compare(_correlated_effects(), "y", ["x"], entity="i", time="t")
    assert "Mundlak" in c.hausman.null and c.hausman.statistic > 0
    assert c.hausman.reject and c.preferred == "fe"
    assert c.fe.coef("x") == pytest.approx(1.0, abs=0.1)
    assert c.pooled.coef("x") > 1.5  # pooled OLS absorbs the fixed effect


def test_mundlak_separates_correlated_from_random_effects() -> None:
    d = _correlated_effects()
    assert panel.mundlak(d, "y", ["x"], entity="i", time="t").reject
    rng = np.random.default_rng(12)
    unit = np.repeat(np.arange(80), 6)
    x = rng.normal(size=480)
    y = x + rng.normal(size=80)[unit] + rng.normal(size=480)  # effects independent of x
    r = pd.DataFrame({"i": unit, "t": np.tile(np.arange(6), 80), "x": x, "y": y})
    m = panel.mundlak(r.set_index(["i", "t"]), "y", ["x"])  # MultiIndex input, no column names
    assert m.statistic >= 0 and not m.reject


def test_wooldridge_serial_separates_ar1_from_white_noise() -> None:
    rng = np.random.default_rng(13)
    n, t = 100, 10
    unit = np.repeat(np.arange(n), t)
    x = rng.normal(size=n * t)
    white = rng.normal(size=(n, t))
    ar = np.zeros((n, t))
    ar[:, 0] = white[:, 0]
    for s in range(1, t):
        ar[:, s] = 0.7 * ar[:, s - 1] + white[:, s]
    base = pd.DataFrame({"i": unit, "t": np.tile(np.arange(t), n), "x": x})
    iid = base.assign(y=x + white.ravel())
    serial = base.assign(y=x + ar.ravel())
    assert not panel.wooldridge_serial(iid, "y", ["x"], entity="i", time="t").reject
    w = panel.wooldridge_serial(serial, "y", ["x"], entity="i", time="t")
    assert w.reject and w.df == (1, n - 1)


def test_first_differences_and_twfe(grunfeld: pd.DataFrame) -> None:
    args = (grunfeld, "invest", ["value", "capital"])
    fd = panel.fit_panel(*args, estimator="fd", entity="firm", time="year")
    tw = panel.fit_panel(*args, estimator="twfe", entity="firm", time="year", cluster="both")
    assert fd.estimator == "fd" and 0 < fd.coef("value") < 0.2
    assert tw.cluster == "both" and 0 < tw.coef("value") < 0.2


def test_pesaran_cd_detects_common_shock() -> None:
    rng = np.random.default_rng(1)
    common = rng.normal(size=30)
    idx = pd.MultiIndex.from_product([range(20), range(30)])
    e = pd.Series([common[t] + 0.5 * rng.normal() for _ in range(20) for t in range(30)], index=idx)
    assert panel.pesaran_cd(e).reject
    iid = pd.Series(rng.normal(size=600), index=idx)
    assert not panel.pesaran_cd(iid).reject


def test_bad_inputs(grunfeld: pd.DataFrame) -> None:
    args = (grunfeld, "invest", ["value", "capital"])
    with pytest.raises(ValueError, match="estimator must be"):
        panel.fit_panel(*args, estimator="between", entity="firm", time="year")
    with pytest.raises(ValueError, match="cov_type must be"):
        panel.fit_panel(*args, cov_type="bogus", entity="firm", time="year")
    with pytest.raises(ValueError, match="MultiIndex"):
        panel.fit_panel(*args)
