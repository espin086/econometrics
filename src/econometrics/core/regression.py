"""Linear regression with named inference, plus the limited dependent variable models.

Math and sources
----------------
    y = X b + e,  b_OLS = (X'X)^-1 X'y                                   (least squares)
    WLS: b = (X'WX)^-1 X'Wy with W = diag(w)                              (Aitken 1935)
    GLS: b = (X' Omega^-1 X)^-1 X' Omega^-1 y for a known Omega
    FGLS (multiplicative heteroskedasticity, Wooldridge 2020, 8.4): regress ln(e^2) on X,
         h = exp(fitted), then WLS with w = 1/h
    Standard errors: classical; HC0 to HC3 (White 1980; MacKinnon and White 1985);
         HAC with the Bartlett kernel and L = floor(4 (n/100)^(2/9)) (Newey and West 1987, 1994);
         clustered by group (Liang and Zeger 1986; Cameron and Miller 2015). The kind used is
         always named in the result.
    VIF_j = 1 / (1 - R_j^2) from regressing x_j on the other regressors; above 10 is flagged.
    Durbin-Watson (1950); Breusch-Pagan (1979) on the regressors; the joint F of all slopes.
    Logit, probit and Poisson by maximum likelihood with average marginal effects
         (Wooldridge 2010, ch. 15 and 18).

Pure functions; no I/O.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ROBUST_KINDS: tuple[str, ...] = ("none", "hc0", "hc1", "hc2", "hc3", "hac", "cluster")
VIF_FLAG = 10.0
MIN_OBS_PER_REGRESSOR = 5


@dataclass(frozen=True)
class Term:
    coefficient: float
    se: float
    t: float
    p: float

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Regression:
    """Inputs (names, n), method, estimates (terms, fit) and diagnostics of one linear fit."""

    method: str
    robust: str
    hac_lags: int | None
    n_obs: int
    names: tuple[str, ...]
    terms: dict[str, Term]
    r2: float
    adj_r2: float
    f_statistic: float
    f_pvalue: float
    durbin_watson: float
    breusch_pagan_statistic: float
    breusch_pagan_pvalue: float
    vif: dict[str, float]
    resid: np.ndarray = field(repr=False, compare=False)
    fitted: np.ndarray = field(repr=False, compare=False)
    design: np.ndarray = field(repr=False, compare=False)
    target: np.ndarray = field(repr=False, compare=False)

    @property
    def vif_flags(self) -> list[str]:
        return [name for name, value in self.vif.items() if value > VIF_FLAG]

    @property
    def heteroskedastic(self) -> bool:
        return self.breusch_pagan_pvalue < 0.05

    def coef(self, name: str) -> float:
        return self.terms[name].coefficient


def newey_west_lags(n_obs: int) -> int:
    """Newey and West (1994) automatic bandwidth: floor(4 (n/100)^(2/9))."""
    return int(np.floor(4.0 * (n_obs / 100.0) ** (2.0 / 9.0)))


def _frame(y: Any, x: Any) -> tuple[Any, list[str]]:
    import pandas as pd

    xf = x.copy() if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x, dtype="float64"))
    if not isinstance(x, pd.DataFrame):
        xf.columns = [f"x{i + 1}" for i in range(xf.shape[1])]
    ys = (
        y.copy()
        if isinstance(y, pd.Series)
        else pd.Series(np.asarray(y, dtype="float64"), index=xf.index)
    )
    frame = pd.concat([ys.rename("__y__"), xf], axis=1, join="inner").dropna()
    return frame, [str(c) for c in xf.columns]


def vif_table(x: Any) -> dict[str, float]:
    """Variance inflation factor per column; a single regressor has VIF 1 by definition."""
    import pandas as pd

    x = x if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x, dtype="float64"))
    if x.shape[1] < 2:
        return {str(c): 1.0 for c in x.columns}
    out: dict[str, float] = {}
    values = x.to_numpy(dtype="float64")
    for j, name in enumerate(x.columns):
        others = np.column_stack([np.ones(len(values)), np.delete(values, j, axis=1)])
        beta = np.linalg.lstsq(others, values[:, j], rcond=None)[0]
        resid = values[:, j] - others @ beta
        tss = float(((values[:, j] - values[:, j].mean()) ** 2).sum())
        r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else 0.0
        out[str(name)] = float("inf") if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return out


def _cov_kwargs(
    robust: str, n: int, hac_lags: int | None, groups: Any
) -> tuple[dict[str, Any], int | None]:
    if robust not in ROBUST_KINDS:
        raise ValueError(f"robust must be one of {', '.join(ROBUST_KINDS)}, got {robust!r}")
    if robust == "hac":
        lags = newey_west_lags(n) if hac_lags is None else int(hac_lags)
        return {"cov_type": "HAC", "cov_kwds": {"maxlags": lags}}, lags
    if robust == "cluster":
        if groups is None:
            raise ValueError("robust='cluster' needs groups")
        return {"cov_type": "cluster", "cov_kwds": {"groups": np.asarray(groups)}}, None
    if robust == "none":
        return {}, None
    return {"cov_type": robust.upper()}, None


def regress(
    y: Any,
    x: Any,
    *,
    robust: str = "hc1",
    hac_lags: int | None = None,
    weights: Any = None,
    groups: Any = None,
    add_constant: bool = True,
) -> Regression:
    """OLS (or WLS when ``weights`` is given) of ``y`` on ``x`` with the named covariance estimator.

    ``groups`` (aligned with the rows) is required for ``robust="cluster"``.
    """
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson

    frame, cols = _frame(y, x)
    keep = frame.index
    n, k = len(frame), len(cols)
    if n < MIN_OBS_PER_REGRESSOR * (k + 1):
        need = MIN_OBS_PER_REGRESSOR * (k + 1)
        raise ValueError(f"{n} observations for {k} regressor(s); at least {need} needed")
    xv = frame[cols].to_numpy(dtype="float64")
    design = sm.add_constant(xv, has_constant="add") if add_constant else xv
    target = frame["__y__"].to_numpy(dtype="float64")
    if groups is not None and hasattr(groups, "loc"):
        groups = groups.loc[keep]
    kwargs, lags = _cov_kwargs(robust, n, hac_lags, groups)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # rank warnings are reported through VIF
        if weights is None:
            fit = sm.OLS(target, design).fit(**kwargs)
            method = "OLS"
        else:
            w = weights.loc[keep].to_numpy() if hasattr(weights, "loc") else np.asarray(weights)
            fit = sm.WLS(target, design, weights=w).fit(**kwargs)
            method = "WLS"
        bp_stat, bp_p, _, _ = het_breuschpagan(
            fit.resid, design if add_constant else sm.add_constant(design)
        )
    names = (("const",) if add_constant else ()) + tuple(cols)
    return _pack(
        fit,
        method,
        robust,
        lags,
        names,
        design,
        target,
        frame[cols],
        float(bp_stat),
        float(bp_p),
        float(durbin_watson(fit.resid)),
    )


def _pack(
    fit: Any,
    method: str,
    robust: str,
    lags: int | None,
    names: tuple[str, ...],
    design: Any,
    target: Any,
    xframe: Any,
    bp_stat: float,
    bp_p: float,
    dw: float,
) -> Regression:
    params, bse, tv, pv = (np.asarray(a) for a in (fit.params, fit.bse, fit.tvalues, fit.pvalues))
    terms = {
        nm: Term(float(params[i]), float(bse[i]), float(tv[i]), float(pv[i]))
        for i, nm in enumerate(names)
    }
    fval = getattr(fit, "fvalue", np.nan)
    fp = getattr(fit, "f_pvalue", np.nan)
    return Regression(
        method=method,
        robust=robust,
        hac_lags=lags,
        n_obs=len(target),
        names=tuple(names),
        terms=terms,
        r2=float(fit.rsquared),
        adj_r2=float(fit.rsquared_adj),
        f_statistic=float(np.squeeze(fval)) if fval is not None else float("nan"),
        f_pvalue=float(np.squeeze(fp)) if fp is not None else float("nan"),
        durbin_watson=dw,
        breusch_pagan_statistic=bp_stat,
        breusch_pagan_pvalue=bp_p,
        vif=vif_table(xframe),
        resid=np.asarray(fit.resid),
        fitted=np.asarray(fit.fittedvalues),
        design=design,
        target=target,
    )


def gls(y: Any, x: Any, sigma: Any, *, add_constant: bool = True) -> Regression:
    """GLS with a known error covariance ``sigma`` (n x n, or a length-n vector of variances)."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.stattools import durbin_watson

    frame, cols = _frame(y, x)
    xv = frame[cols].to_numpy(dtype="float64")
    design = sm.add_constant(xv, has_constant="add") if add_constant else xv
    target = frame["__y__"].to_numpy(dtype="float64")
    fit = sm.GLS(target, design, sigma=np.asarray(sigma, dtype="float64")).fit()
    bp_stat, bp_p, _, _ = het_breuschpagan(fit.resid, design)
    names = (("const",) if add_constant else ()) + tuple(cols)
    return _pack(
        fit,
        "GLS",
        "none",
        None,
        names,
        design,
        target,
        frame[cols],
        float(bp_stat),
        float(bp_p),
        float(durbin_watson(fit.resid)),
    )


def fgls(y: Any, x: Any, *, robust: str = "hc1") -> Regression:
    """Feasible GLS for multiplicative heteroskedasticity: weights 1 / exp(fitted ln e^2).

    Robust errors stay on by default, so a wrong variance model costs efficiency, not validity.
    """
    first = regress(y, x, robust="none")
    import statsmodels.api as sm

    g = sm.OLS(np.log(first.resid**2 + 1e-300), first.design).fit()
    h = np.exp(np.asarray(g.fittedvalues))
    frame, cols = _frame(y, x)
    res = regress(frame["__y__"], frame[cols], robust=robust, weights=1.0 / h)
    return Regression(**{**res.__dict__, "method": "FGLS"})


@dataclass(frozen=True)
class DiscreteFit:
    model: str
    n_obs: int
    terms: dict[str, Term]
    marginal_effects: dict[str, Term]
    loglik: float
    pseudo_r2: float
    method: str = "maximum likelihood; average marginal effects"


def discrete_choice(y: Any, x: Any, *, model: str = "logit") -> DiscreteFit:
    """Logit, probit or Poisson with a constant; average marginal effects (``dydx``, overall)."""
    import statsmodels.api as sm

    classes = {"logit": sm.Logit, "probit": sm.Probit, "poisson": sm.Poisson}
    if model not in classes:
        raise ValueError(f"model must be one of {', '.join(classes)}")
    frame, cols = _frame(y, x)
    design = sm.add_constant(frame[cols].to_numpy(dtype="float64"), has_constant="add")
    fit = classes[model](frame["__y__"].to_numpy(dtype="float64"), design).fit(disp=0)
    names = ("const", *cols)
    terms = {
        nm: Term(
            float(fit.params[i]), float(fit.bse[i]), float(fit.tvalues[i]), float(fit.pvalues[i])
        )
        for i, nm in enumerate(names)
    }
    me = fit.get_margeff(at="overall", method="dydx")
    mfx = {
        nm: Term(
            float(me.margeff[i]),
            float(me.margeff_se[i]),
            float(me.tvalues[i]),
            float(me.pvalues[i]),
        )
        for i, nm in enumerate(cols)
    }
    return DiscreteFit(model, int(fit.nobs), terms, mfx, float(fit.llf), float(fit.prsquared))
