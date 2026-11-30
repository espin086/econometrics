"""Misspecification tests: the battery for linear models and the time series checks.

Math and sources
----------------
Linear model (Wooldridge 2020, ch. 8, 9, 12; Greene 2018):
    RESET: add yhat^2 .. yhat^q to the regression, F test that they are zero (Ramsey 1969)
    Breusch-Pagan (1979): n R^2 of e^2 on X, chi2(k)
    White (1980): n R^2 of e^2 on X, squares and cross products
    Durbin-Watson (1950): d = sum (e_t - e_{t-1})^2 / sum e_t^2, about 2 (1 - rho)
    Breusch-Godfrey (1978; Godfrey 1978): n R^2 of e_t on X and e_{t-1} .. e_{t-p}, chi2(p)
    Jarque-Bera (1980): n/6 (S^2 + (K - 3)^2 / 4), chi2(2)
    Cook's distance (1977): D_i = e_i^2 h_i / (k s^2 (1 - h_i)^2), flagged above 4/n
Time series (Hamilton 1994; Luetkepohl 2005):
    ADF (Dickey and Fuller 1979; Said and Dickey 1984) with lags by AIC; KPSS (Kwiatkowski
    et al. 1992).
    Read as a confirmatory pair: ADF has a unit root as its null, KPSS has stationarity.
    Phillips-Perron (1988) Z_t with a Bartlett long-run variance, MacKinnon (1994, 2010) p-values.
    Engle-Granger (1987) residual test; Johansen (1991) trace test with the Reinsel and Ahn (1992)
    small-sample scaling (T - k p) / T.
    Ljung-Box (1978) Q on residuals; Engle (1982) ARCH-LM: n R^2 of e_t^2 on its own lags.

Integration order and Johansen rank live in ``core/svar/unitroot.py`` and are re-exported here.
Pure functions; no I/O.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from econometrics.core.regression import Regression
from econometrics.core.svar.unitroot import (
    JohansenResult,
    OrderResult,
    integration_order,
    johansen_rank,
)

ALPHA = 0.05

# consequence of a rejection and the standard fix, reported with every failed test
CONSEQUENCES: dict[str, tuple[str, str]] = {
    "RESET": (
        "functional form is wrong; coefficients are biased",
        "add nonlinear terms, logs or interactions",
    ),
    "Breusch-Pagan": (
        "OLS standard errors are wrong under heteroskedasticity",
        "use HC robust standard errors or FGLS",
    ),
    "White": (
        "OLS standard errors are wrong under heteroskedasticity",
        "use HC robust standard errors or FGLS",
    ),
    "Durbin-Watson": (
        "first-order serial correlation; standard errors too small",
        "use HAC errors or model the dynamics",
    ),
    "Breusch-Godfrey": (
        "serial correlation; standard errors wrong, lagged-y models inconsistent",
        "use HAC errors, add lags, or model the error process",
    ),
    "Jarque-Bera": (
        "non-normal errors; small-sample t and F are approximate",
        "rely on large-sample inference or bootstrap; check outliers",
    ),
    "Cook's distance": (
        "a few observations drive the estimates",
        "inspect them, report the fit without them",
    ),
    "VIF": (
        "collinear regressors; individual coefficients imprecise",
        "drop or combine regressors, or test jointly",
    ),
    "Ljung-Box": (
        "residual autocorrelation; the dynamics are underspecified",
        "add lags or MA terms",
    ),
    "portmanteau": (
        "VAR residuals are autocorrelated; the lag order is too short",
        "add lags and re-check",
    ),
    "ARCH-LM": (
        "conditional heteroskedasticity; intervals too narrow in volatile periods",
        "use robust errors or a GARCH model",
    ),
    "first-stage F": (
        "weak instruments; 2SLS biased toward OLS and t tests oversized",
        "find stronger instruments, use LIML",
    ),
    "Sargan-Hansen": (
        "at least one instrument is invalid or the model is wrong",
        "drop the suspect instrument and re-test",
    ),
    "Durbin-Wu-Hausman": (
        "the regressor is endogenous; OLS is inconsistent",
        "keep the IV estimate",
    ),
    "Hausman": (
        "random effects are inconsistent; effects correlate with regressors",
        "use fixed effects",
    ),
    "Wooldridge serial correlation": (
        "serial correlation within units; panel errors too small",
        "cluster by entity",
    ),
    "Pesaran CD": (
        "cross-section dependence; standard errors too small",
        "use Driscoll-Kraay errors or time effects",
    ),
    "stability": (
        "the VAR is explosive; impulse responses do not die out",
        "difference, add cointegration (VECM) or fewer lags",
    ),
}


@dataclass(frozen=True)
class TestResult:
    name: str
    statistic: float
    df: Any
    pvalue: float
    reject: bool
    null: str
    consequence: str = ""
    fix: str = ""

    @property
    def verdict(self) -> str:
        if not self.reject:
            return f"{self.name}: do not reject ({self.null}), p = {self.pvalue:.3g}"
        return (
            f"{self.name}: reject ({self.null}), p = {self.pvalue:.3g}. "
            f"Consequence: {self.consequence}. Fix: {self.fix}"
        )


def result(
    name: str,
    stat: float,
    df: Any,
    p: float,
    null: str,
    alpha: float = ALPHA,
    reject: bool | None = None,
) -> TestResult:
    c, f = CONSEQUENCES.get(name, ("", ""))
    rej = bool(p < alpha) if reject is None else bool(reject)
    return TestResult(
        name, float(stat), df, float(p), rej, null, c if rej else "", f if rej else ""
    )


# --------------------------------------------------------------------------- linear model


def _r2(y: np.ndarray, x: np.ndarray) -> float:
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ b
    tss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(e @ e) / tss if tss > 0 else 0.0


def reset(reg: Regression, power: int = 3) -> TestResult:
    """Ramsey RESET with fitted powers 2..``power``; F(power - 1, n - k - power + 1)."""
    from scipy import stats

    x, y = reg.design, reg.target
    yhat = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    scale = np.std(yhat) or 1.0
    aug = np.column_stack([x] + [(yhat / scale) ** j for j in range(2, power + 1)])
    rss_r = float(np.sum((y - yhat) ** 2))
    e_u = y - aug @ np.linalg.lstsq(aug, y, rcond=None)[0]
    rss_u = float(e_u @ e_u)
    q, n, k = power - 1, len(y), aug.shape[1]
    f = ((rss_r - rss_u) / q) / (rss_u / (n - k))
    return result(
        "RESET", f, (q, n - k), float(stats.f.sf(f, q, n - k)), "functional form is correct"
    )


def breusch_pagan(reg: Regression) -> TestResult:
    return result(
        "Breusch-Pagan",
        reg.breusch_pagan_statistic,
        reg.design.shape[1] - 1,
        reg.breusch_pagan_pvalue,
        "homoskedastic errors",
    )


def white(reg: Regression) -> TestResult:
    from statsmodels.stats.diagnostic import het_white

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lm, lm_p, _, _ = het_white(reg.resid, reg.design)
    return result("White", lm, "chi2", lm_p, "homoskedastic errors")


def durbin_watson(reg: Regression) -> TestResult:
    """No exact p-value without the bounds tables; flagged outside [1.5, 2.5] (rule of thumb)."""
    d = reg.durbin_watson
    return result(
        "Durbin-Watson",
        d,
        None,
        float("nan"),
        "no first-order serial correlation",
        reject=not 1.5 <= d <= 2.5,
    )


def breusch_godfrey(reg: Regression, lags: int = 4) -> TestResult:
    from scipy import stats

    e = reg.resid
    n = len(e)
    lagged = np.column_stack([np.r_[np.zeros(j), e[:-j]] for j in range(1, lags + 1)])
    lm = n * _r2(e, np.column_stack([reg.design, lagged]))
    return result(
        "Breusch-Godfrey",
        lm,
        lags,
        float(stats.chi2.sf(lm, lags)),
        "no serial correlation up to the lag",
    )


def jarque_bera(resid: Any) -> TestResult:
    from statsmodels.stats.stattools import jarque_bera as jb

    stat, p, _, _ = jb(np.asarray(resid))
    return result("Jarque-Bera", stat, 2, p, "normal errors")


@dataclass(frozen=True)
class Influence:
    cooks_d: np.ndarray = field(repr=False, compare=False)
    threshold: float
    flagged: tuple[int, ...]
    max_d: float


def cooks_distance(reg: Regression) -> Influence:
    x, e = reg.design, reg.resid
    n, k = x.shape
    q, _ = np.linalg.qr(x)
    h = np.sum(q**2, axis=1)
    s2 = float(e @ e) / (n - k)
    d = e**2 * h / (k * s2 * (1 - h) ** 2)
    thr = 4.0 / n
    return Influence(d, thr, tuple(int(i) for i in np.flatnonzero(d > thr)), float(d.max()))


@dataclass(frozen=True)
class Battery:
    model_class: str
    tests: tuple[TestResult, ...]
    vif_flags: tuple[str, ...] = ()
    influence: Influence | None = None

    @property
    def failed(self) -> tuple[TestResult, ...]:
        return tuple(t for t in self.tests if t.reject)

    def report(self) -> list[str]:
        lines = [t.verdict for t in self.tests]
        if self.vif_flags:
            c, f = CONSEQUENCES["VIF"]
            lines.append(
                f"VIF above 10 for {', '.join(self.vif_flags)}. Consequence: {c}. Fix: {f}"
            )
        if self.influence and self.influence.flagged:
            c, f = CONSEQUENCES["Cook's distance"]
            rows = len(self.influence.flagged)
            lines.append(f"Cook's distance above 4/n for {rows} rows. Consequence: {c}. Fix: {f}")
        return lines


def linear_battery(reg: Regression, *, reset_power: int = 3, bg_lags: int = 4) -> Battery:
    """The misspecification battery for a linear regression (a ``regression.Regression``)."""
    tests = (
        reset(reg, reset_power),
        breusch_pagan(reg),
        white(reg),
        durbin_watson(reg),
        breusch_godfrey(reg, bg_lags),
        jarque_bera(reg.resid),
    )
    return Battery("linear", tests, tuple(reg.vif_flags), cooks_distance(reg))


# --------------------------------------------------------------------------- time series


def ljung_box(resid: Any, lags: int = 10, model_df: int = 0) -> TestResult:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    out = acorr_ljungbox(np.asarray(resid), lags=[lags], model_df=model_df)
    return result(
        "Ljung-Box",
        float(out["lb_stat"].iloc[0]),
        lags - model_df,
        float(out["lb_pvalue"].iloc[0]),
        "no residual autocorrelation",
    )


def arch_lm(resid: Any, lags: int = 4) -> TestResult:
    from statsmodels.stats.diagnostic import het_arch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # statsmodels return-type deprecation notice
        lm, p, _, _ = het_arch(np.asarray(resid), nlags=lags)
    return result("ARCH-LM", lm, lags, p, "no ARCH effects")


@dataclass(frozen=True)
class Stationarity:
    adf_stat: float
    adf_p: float
    adf_lags: int
    kpss_stat: float
    kpss_p: float
    agree: bool
    conclusion: str
    verdict: str
    regression: str


def stationarity(x: Any, *, trend: bool = False, alpha: float = ALPHA) -> Stationarity:
    """ADF and KPSS with their disagreement stated, never resolved by fiat."""
    from statsmodels.tsa.stattools import adfuller, kpss

    v = np.asarray(x, dtype="float64")
    v = v[~np.isnan(v)]
    reg = "ct" if trend else "c"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS p-values are interpolated from a table
        adf = adfuller(v, regression=reg, autolag="AIC")
        kp = kpss(v, regression=reg, nlags="auto")
    adf_stat_ = adf[1] < alpha
    kpss_stat_ = kp[1] >= alpha
    agree = adf_stat_ == kpss_stat_
    if agree:
        conclusion = "stationary" if adf_stat_ else "unit root"
        verdict = f"both tests conclude {conclusion}"
    elif adf_stat_:
        conclusion = "inconclusive"
        verdict = (
            "the tests disagree: ADF rejects a unit root but KPSS rejects stationarity; "
            "consistent with a trend-stationary or near-integrated series"
        )
    else:
        conclusion = "inconclusive"
        verdict = (
            "the tests disagree: KPSS does not reject stationarity but ADF cannot reject a "
            "unit root; the sample may be too short to tell"
        )
    return Stationarity(
        float(adf[0]),
        float(adf[1]),
        int(adf[2]),
        float(kp[0]),
        float(kp[1]),
        agree,
        conclusion,
        verdict,
        reg,
    )


def phillips_perron(x: Any, *, lags: int | None = None) -> TestResult:
    """Phillips-Perron Z_t with a constant; unit root under the null."""
    from statsmodels.tsa.adfvalues import mackinnonp

    v = np.asarray(x, dtype="float64")
    y, ylag = v[1:], v[:-1]
    t = len(y)
    xm = np.column_stack([np.ones(t), ylag])
    b = np.linalg.lstsq(xm, y, rcond=None)[0]
    u = y - xm @ b
    s2 = float(u @ u) / (t - 2)
    se_rho = float(np.sqrt(s2 * np.linalg.inv(xm.T @ xm)[1, 1]))
    t_rho = (b[1] - 1.0) / se_rho
    nlag = int(np.floor(4 * (t / 100) ** (2 / 9))) if lags is None else lags
    g0 = float(u @ u) / t
    lam2 = g0 + 2 * sum(
        (1 - j / (nlag + 1)) * float(u[j:] @ u[:-j]) / t for j in range(1, nlag + 1)
    )
    z = np.sqrt(g0 / lam2) * t_rho - (lam2 - g0) / (2 * np.sqrt(lam2)) * (t * se_rho / np.sqrt(s2))
    p = float(mackinnonp(z, regression="c", N=1))
    return result("Phillips-Perron", z, nlag, p, "unit root")


def engle_granger(y: Any, x: Any) -> TestResult:
    """Residual-based cointegration test; the null is no cointegration."""
    from statsmodels.tsa.stattools import coint

    stat, p, _ = coint(np.asarray(y, dtype="float64"), np.asarray(x, dtype="float64"))
    return result("Engle-Granger", stat, None, p, "no cointegration")


__all__ = [
    "ALPHA",
    "CONSEQUENCES",
    "Battery",
    "Influence",
    "JohansenResult",
    "OrderResult",
    "Stationarity",
    "TestResult",
    "arch_lm",
    "breusch_godfrey",
    "breusch_pagan",
    "cooks_distance",
    "durbin_watson",
    "engle_granger",
    "integration_order",
    "jarque_bera",
    "johansen_rank",
    "linear_battery",
    "ljung_box",
    "phillips_perron",
    "reset",
    "result",
    "stationarity",
    "white",
]
