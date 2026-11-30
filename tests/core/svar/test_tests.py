"""Hypothesis tests: size, power, criteria and Holm."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from statsmodels.tsa.api import VAR

from econometrics.core.svar.data import deterministic
from econometrics.core.svar.estimate import fit_block_var, fit_var
from econometrics.core.svar.tests import (
    bootstrap_block_wald,
    granger,
    holm,
    instantaneous_block,
    lag_augmented_wald,
    lr_block_exogeneity,
    portmanteau,
    select_lags,
)
from tests.core.svar.sim import block_dgp


def test_lr_size_under_true_restriction() -> None:
    rej = [
        lr_block_exogeneity(block_dgp(n=400, seed=s).values, 1, deterministic(400), 2).pvalue < 0.05
        for s in range(150)
    ]
    assert 0.0 <= np.mean(rej) <= 0.12


def test_lr_rejects_false_restriction() -> None:
    rej = [
        lr_block_exogeneity(
            block_dgp(n=400, seed=s, feedback=0.3).values, 1, deterministic(400), 2
        ).pvalue
        < 0.05
        for s in range(30)
    ]
    assert np.mean(rej) >= 0.9


def test_lag_augmented_matches_lr_on_stationary_data() -> None:
    d = block_dgp(n=400, seed=7, feedback=0.2)
    det = deterministic(400)
    la = lag_augmented_wald(d.values, 1, 1, det, [2, 3, 4], [0, 1])
    assert la.pvalue < 0.05 and la.df == 6


def test_bootstrap_block_wald_p_in_unit_interval() -> None:
    d = block_dgp(n=150, seed=8, unit_root=True)
    res = bootstrap_block_wald(
        d.values, 2, 1, deterministic(150, True), [0, 1], 49, np.random.default_rng(0)
    )
    assert 0.0 < res.pvalue <= 1.0 and res.df == 12


def test_instantaneous_block_detects_correlation() -> None:
    d = block_dgp(n=400, seed=9)
    fit = fit_var(d.values, 1, deterministic(400))
    assert instantaneous_block(fit.resid, 2).pvalue < 0.01


def test_select_lags_finds_var1() -> None:
    d = block_dgp(n=600, seed=10)
    assert select_lags(d.values, 4, deterministic(600))["bic"] == 1


def test_portmanteau_does_not_reject_white_residuals() -> None:
    d = block_dgp(n=600, seed=11)
    assert portmanteau(fit_var(d.values, 1, deterministic(600))).pvalue > 0.01


def test_holm_known_answer() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _independent_ar1_pair(n: int, rng: np.random.Generator) -> np.ndarray:
    """Two AR(1) series with independent Gaussian shocks: neither Granger-causes the other."""
    e = rng.standard_normal((n + 50, 2))
    y = np.zeros((n + 50, 2))
    for t in range(1, n + 50):
        y[t] = np.array([0.5, 0.3]) * y[t - 1] + e[t]
    return y[50:]


def test_granger_size_under_null() -> None:
    """Scenario: Granger test size. 500 simulations with no causal link reject at the 5%
    level in between 3% and 8% of them."""
    rng = np.random.default_rng(0)
    n = 200
    det = deterministic(n)
    rej = [
        granger(fit_var(_independent_ar1_pair(n, rng), 2, det), [1], [0]).pvalue < 0.05
        for _ in range(500)
    ]
    assert 0.03 <= np.mean(rej) <= 0.08


def test_granger_rejects_true_causal_link() -> None:
    """f1 enters the d1 equation with coefficient 0.3 in the simulated process; d1 does not
    enter the f1 equation."""
    d = block_dgp(n=400, seed=41)
    fit = fit_var(d.values, 1, deterministic(400))
    assert granger(fit, [0], [2]).pvalue < 0.01
    assert granger(fit, [0], [2]).df == 1
    assert granger(fit, [2, 3, 4], [0, 1]).df == 6


def test_granger_matches_statsmodels_wald() -> None:
    d = block_dgp(n=250, seed=42)
    res = granger(fit_var(d.values, 2, deterministic(250)), [1], [0])
    ref = VAR(d.values).fit(2, trend="c").test_causality(0, [1], kind="wald")
    assert res.stat == pytest.approx(float(ref.test_statistic), rel=1e-8)
    assert res.df == 2
    assert res.pvalue == pytest.approx(float(stats.chi2.sf(ref.test_statistic, 2)), rel=1e-8)


def test_granger_needs_unrestricted_fit() -> None:
    d = block_dgp(n=200, seed=43)
    with pytest.raises(ValueError, match="unrestricted"):
        granger(fit_block_var(d.values, 1, deterministic(200), 2), [2], [0])
