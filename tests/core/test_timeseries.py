"""ARIMA and VECM: statsmodels parity and recovery of simulated parameters."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from statsmodels.tsa.arima.model import ARIMA

from econometrics.core.timeseries import fit_arima, fit_vecm


def _arma11(n: int, phi: float, theta: float, seed: int) -> np.ndarray:
    """y_t = 1 + phi (y_{t-1} - 1) + e_t + theta e_{t-1} with standard normal shocks."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 100)
    y = np.zeros(n + 100)
    for t in range(1, n + 100):
        y[t] = phi * y[t - 1] + e[t] + theta * e[t - 1]
    return y[100:] + 1.0


def _ar1(n: int, phi: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    return y


def test_arima_matches_statsmodels() -> None:
    """Scenario: ARIMA parity. ARIMA(1,0,1) coefficients match a direct statsmodels fit."""
    y = _arma11(400, 0.6, 0.3, seed=12)
    fit = fit_arima(y, (1, 0, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = ARIMA(y, order=(1, 0, 1), trend="c").fit()
    assert list(fit.params) == ["const", "ar.L1", "ma.L1", "sigma2"]
    np.testing.assert_allclose(list(fit.params.values()), ref.params, atol=1e-8, rtol=0)
    np.testing.assert_allclose(list(fit.bse.values()), ref.bse, atol=1e-8, rtol=0)
    assert fit.loglik == pytest.approx(float(ref.llf), abs=1e-8)
    assert fit.n_obs == 400 and fit.trend == "c"
    # and the fit is near the simulated truth
    assert fit.params["ar.L1"] == pytest.approx(0.6, abs=0.15)
    assert fit.params["ma.L1"] == pytest.approx(0.3, abs=0.15)


def test_arima_recovers_ar_coefficient() -> None:
    y = _ar1(600, 0.6, seed=9)
    fit = fit_arima(y, (1, 0, 0), steps=4)
    assert fit.params["ar.L1"] == pytest.approx(0.6, abs=0.06)
    assert len(fit.forecast) == 4
    assert np.all(fit.forecast_lower < fit.forecast) and np.all(fit.forecast < fit.forecast_upper)
    assert not fit.ljung_box.reject
    assert fit.ljung_box.df == 9  # 10 lags less one AR coefficient


def test_arima_seasonal_and_default_trend() -> None:
    y = _ar1(600, 0.6, seed=9)
    seasonal = fit_arima(y, (1, 0, 0), seasonal_order=(1, 0, 0, 4), steps=2)
    assert "ar.S.L4" in seasonal.params
    differenced = fit_arima(np.cumsum(y), (1, 1, 0), steps=2)
    assert differenced.trend == "n" and "const" not in differenced.params
    assert differenced.params["ar.L1"] == pytest.approx(0.6, abs=0.08)


def test_vecm_recovers_cointegrating_vector() -> None:
    """Scenario: VECM recovers the cointegrating vector (1, -2)."""
    rng = np.random.default_rng(10)
    x = np.cumsum(rng.normal(size=500))
    y = 2.0 * x + rng.normal(size=500)
    fit = fit_vecm(np.column_stack([y, x]), 1, 1)
    assert fit.beta.shape == (2, 1)
    assert fit.beta_normalized[0, 0] == pytest.approx(1.0)
    assert abs(fit.beta_normalized[1, 0] - (-2.0)) < 0.1
    assert fit.alpha[0, 0] < 0  # y corrects toward the relation
    assert fit.n_obs == 498 and fit.coint_rank == 1 and fit.deterministic == "ci"
