"""Univariate ARIMA and vector error-correction fits.

ARIMA(p, d, q)(P, D, Q)_s is estimated by exact maximum likelihood through the state space
form and the Kalman filter (Box and Jenkins 1970; Durbin and Koopman 2012, ch. 7).

VECM (Johansen 1995): ``Delta y_t = alpha beta' y_{t-1} + sum_i Gamma_i Delta y_{t-i} + u_t``
estimated by reduced-rank maximum likelihood (Lütkepohl 2005, 7.2).

Both are thin, typed wrappers over statsmodels that return frozen records of arrays and
numbers. Pure functions; no I/O. VAR code lives in ``econometrics.core.svar``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from econometrics.core.diagnostics import TestResult

Array = NDArray[np.float64]


@dataclass(frozen=True)
class ArimaFit:
    """``params`` and ``bse`` are keyed by the statsmodels parameter names (``const``,
    ``ar.L1``, ``ma.L1``, ``ar.S.L4``, ``sigma2``). ``forecast`` holds ``steps`` values with
    the ``1 - alpha`` interval in ``forecast_lower`` and ``forecast_upper``."""

    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    trend: str
    n_obs: int
    params: dict[str, float]
    bse: dict[str, float]
    aic: float
    bic: float
    loglik: float
    ljung_box: TestResult
    forecast: Array
    forecast_lower: Array
    forecast_upper: Array
    resid: Array
    method: str = "exact ML, state space (statsmodels ARIMA)"


def fit_arima(
    y: Any,
    order: tuple[int, int, int],
    *,
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
    trend: str | None = None,
    steps: int = 8,
    alpha: float = 0.05,
    lb_lags: int = 10,
) -> ArimaFit:
    """ARIMA or seasonal ARIMA by exact ML, with an h-step forecast and a Ljung-Box check of
    the residuals (Ljung and Box 1978; df reduced by the number of ARMA coefficients).

    ``trend`` defaults to a constant when the series is not differenced and to none
    otherwise. The first ``max(d, 1)`` residuals are left out of the Ljung-Box statistic
    because they come from the diffuse initialization.
    """
    from statsmodels.tsa.arima.model import ARIMA

    from econometrics.core.diagnostics import ljung_box

    v = np.asarray(y, dtype="float64")
    tr = trend if trend is not None else ("c" if order[1] == 0 and seasonal_order[1] == 0 else "n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res: Any = ARIMA(v, order=order, seasonal_order=seasonal_order, trend=tr).fit()
    fc = res.get_forecast(steps)
    ci = np.asarray(fc.conf_int(alpha=alpha), dtype="float64")
    names = [str(n) for n in res.model.param_names]
    p_arma = order[0] + order[2] + seasonal_order[0] + seasonal_order[2]
    lb = ljung_box(res.resid[max(order[1], 1) :], lags=lb_lags, model_df=p_arma)
    return ArimaFit(
        order,
        seasonal_order,
        tr,
        int(res.nobs),
        dict(zip(names, (float(x) for x in res.params), strict=True)),
        dict(zip(names, (float(x) for x in res.bse), strict=True)),
        float(res.aic),
        float(res.bic),
        float(res.llf),
        lb,
        np.asarray(fc.predicted_mean, dtype="float64"),
        ci[:, 0],
        ci[:, 1],
        np.asarray(res.resid, dtype="float64"),
    )


@dataclass(frozen=True)
class VecmFit:
    """``alpha`` (k x r) loadings, ``beta`` (k x r) cointegrating vectors, ``gamma``
    (k x k * k_ar_diff) short-run coefficients, ``sigma`` residual covariance."""

    k_ar_diff: int
    coint_rank: int
    deterministic: str
    alpha: Array
    beta: Array
    gamma: Array
    sigma: Array
    loglik: float
    n_obs: int
    method: str = "Johansen reduced rank ML (statsmodels VECM)"

    @property
    def beta_normalized(self) -> Array:
        """Cointegrating vectors normalized on the first variable."""
        out: Array = self.beta / self.beta[0]
        return out


def fit_vecm(y: Any, k_ar_diff: int, coint_rank: int, *, deterministic: str = "ci") -> VecmFit:
    """VECM with ``coint_rank`` cointegrating relations and ``k_ar_diff`` lagged differences
    (Johansen 1995). ``deterministic`` follows statsmodels: ``"n"`` none, ``"co"`` constant
    outside the relation, ``"ci"`` constant inside it, ``"lo"``/``"li"`` linear trend
    outside/inside."""
    from statsmodels.tsa.vector_ar.vecm import VECM

    v = np.asarray(y, dtype="float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res: Any = VECM(
            v, k_ar_diff=k_ar_diff, coint_rank=coint_rank, deterministic=deterministic
        ).fit()
    return VecmFit(
        k_ar_diff,
        coint_rank,
        deterministic,
        np.asarray(res.alpha, dtype="float64"),
        np.asarray(res.beta, dtype="float64"),
        np.asarray(res.gamma, dtype="float64"),
        np.asarray(res.sigma_u, dtype="float64"),
        float(np.real(res.llf)),
        int(res.nobs),
    )
