"""Instrumental variables: 2SLS, LIML and GMM with the weak-instrument, overidentification and
endogeneity tests, plus 3SLS for systems of equations.

Math and sources
----------------
    y = X b + e with E[X e] != 0 for the endogenous columns; instruments Z with E[Z e] = 0.
    2SLS: b = (X' P_Z X)^-1 X' P_Z y, P_Z = Z (Z'Z)^-1 Z' (Theil 1953; Basmann 1957)
    LIML: the k-class estimator with k = the smallest root of det(W_1 - k W) = 0
          (Anderson and Rubin 1949); less biased than 2SLS when instruments are weak.
    GMM: b = (X' Z W Z' X)^-1 X' Z W Z' y with the efficient W = S^-1 (Hansen 1982).
    Weak instruments: the first-stage F of the excluded instruments, compared with the Stock
          and Yogo (2005) critical values; the rule of thumb is F above 10
          (Staiger and Stock 1997).
    Overidentification: Sargan (1958) n R^2 of the 2SLS residuals on Z, chi2(L - K); the
          Hansen J under GMM.
    Endogeneity: Durbin (1954), Wu (1973) and Hausman (1978): add the first-stage residuals to
          the structural equation and test them (the control-function form), Wu-Hausman F and
          Durbin chi2.
    OLS is biased under endogeneity: plim b_OLS = b + Cov(x, e) / Var(x).
    3SLS: 2SLS equation by equation, then FGLS on the stacked system with the cross-equation
          covariance (Zellner and Theil 1962).

Built over linearmodels (IV2SLS, IVLIML, IVGMM, IV3SLS; the ``panel`` extra), imported lazily.
Pure functions; no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from econometrics.core._extras import require_panel
from econometrics.core.diagnostics import TestResult, result
from econometrics.core.regression import Term

WEAK_F = 10.0
METHODS = ("2sls", "liml", "gmm")


@dataclass(frozen=True)
class IVResult:
    """Inputs (variable roles), method, estimates and the IV diagnostics of one fit."""

    method: str
    cov_type: str
    dependent: str
    endogenous: tuple[str, ...]
    exogenous: tuple[str, ...]
    instruments: tuple[str, ...]
    n_obs: int
    terms: dict[str, Term]
    first_stage_f: dict[str, float]
    first_stage_partial_r2: dict[str, float]
    overid: TestResult | None
    endogeneity: TestResult | None
    durbin: TestResult | None
    ols_terms: dict[str, Term]

    @property
    def weak(self) -> tuple[str, ...]:
        """Endogenous regressors whose first-stage F is below 10 (Staiger and Stock 1997)."""
        return tuple(k for k, f in self.first_stage_f.items() if f < WEAK_F)

    def coef(self, name: str) -> float:
        return self.terms[name].coefficient

    def report(self) -> list[str]:
        lines = []
        for k, f in self.first_stage_f.items():
            flag = " (weak, below 10)" if f < WEAK_F else ""
            lines.append(f"first-stage F for {k}: {f:.2f}{flag}")
        for t in (self.overid, self.endogeneity):
            if t is not None:
                lines.append(t.verdict)
        for name in self.endogenous:
            b_iv, b_ols = self.terms[name].coefficient, self.ols_terms[name].coefficient
            lines.append(
                f"{name}: IV {b_iv:.4g} vs OLS {b_ols:.4g}; "
                f"OLS is biased when {name} correlates with the error"
            )
        return lines


def _terms(res: Any) -> dict[str, Term]:
    return {
        str(k): Term(
            float(res.params[k]),
            float(res.std_errors[k]),
            float(res.tstats[k]),
            float(res.pvalues[k]),
        )
        for k in res.params.index
    }


def _from_stat(name: str, ws: Any, null: str) -> TestResult | None:
    try:
        return result(name, float(ws.stat), getattr(ws, "df", None), float(ws.pval), null)
    except Exception:  # not available (exactly identified, or the estimator does not define it)
        return None


def iv_regress(
    data: Any,
    dependent: str,
    endogenous: list[str],
    instruments: list[str],
    exogenous: list[str] | None = None,
    *,
    method: str = "2sls",
    cov_type: str = "robust",
    clusters: Any = None,
) -> IVResult:
    """IV estimate of ``dependent`` on ``exogenous`` (a constant is added) and ``endogenous``.

    ``endogenous`` is instrumented by ``instruments``; ``method`` is 2SLS
    (b = (X' P_Z X)^-1 X' P_Z y), LIML or efficient GMM. ``cov_type`` is ``unadjusted``,
    ``robust``, ``kernel`` (HAC) or ``clustered``.
    """
    require_panel()
    import pandas as pd
    from linearmodels.iv import IV2SLS, IVGMM, IVLIML

    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    exo = list(exogenous or [])
    cols = [dependent, *exo, *endogenous, *instruments]
    df = data[cols].dropna()
    exog = pd.concat([pd.Series(1.0, index=df.index, name="const"), df[exo]], axis=1)
    cls = {"2sls": IV2SLS, "liml": IVLIML, "gmm": IVGMM}[method]
    fit_kw: dict[str, Any] = {"cov_type": cov_type}
    if cov_type == "clustered":
        fit_kw["clusters"] = clusters.loc[df.index] if hasattr(clusters, "loc") else clusters
    if method == "gmm" and cov_type == "unadjusted":
        fit_kw["cov_type"] = "robust"
    res = cls(df[dependent], exog, df[endogenous], df[instruments]).fit(**fit_kw)
    ols_cov = cov_type if cov_type != "clustered" else "robust"
    ols = IV2SLS(df[dependent], pd.concat([exog, df[endogenous]], axis=1), None, None).fit(
        cov_type=ols_cov
    )
    fs = res.first_stage.diagnostics
    if len(instruments) > len(endogenous):
        ws = res.j_stat if method == "gmm" else res.sargan
        overid = _from_stat("Sargan-Hansen", ws, "all instruments are valid")
    else:
        overid = None
    endog = durb = None
    if method == "2sls":
        null = "the regressors are exogenous"
        endog = _from_stat("Durbin-Wu-Hausman", res.wu_hausman(), null)
        durb = _from_stat("Durbin-Wu-Hausman", res.durbin(), null)
    return IVResult(
        method=method.upper(),
        cov_type=cov_type,
        dependent=dependent,
        endogenous=tuple(endogenous),
        exogenous=tuple(exo),
        instruments=tuple(instruments),
        n_obs=int(res.nobs),
        terms=_terms(res),
        first_stage_f={str(k): float(fs.loc[k, "f.stat"]) for k in fs.index},
        first_stage_partial_r2={str(k): float(fs.loc[k, "partial.rsquared"]) for k in fs.index},
        overid=overid,
        endogeneity=endog,
        durbin=durb,
        ols_terms=_terms(ols),
    )


@dataclass(frozen=True)
class SystemResult:
    method: str
    equations: dict[str, dict[str, Term]]
    n_obs: int


def three_sls(equations: dict[str, str], data: Any, *, method: str = "3sls") -> SystemResult:
    """Simultaneous equations by 3SLS (Zellner and Theil 1962), or ``"2sls"`` equation by equation.

    ``equations`` maps a label to a linearmodels formula such as
    ``"y1 ~ 1 + x1 + [y2 ~ z1 + z2]"``.
    """
    require_panel()
    from linearmodels.system import IV3SLS

    mod = IV3SLS.from_formula(equations, data)
    res = mod.fit(method="ols" if method == "2sls" else "gls", cov_type="unadjusted")
    out: dict[str, dict[str, Term]] = {label: _terms(res.equations[label]) for label in equations}
    n_obs = int(np.asarray(res.nobs).ravel()[0]) if np.ndim(res.nobs) else int(res.nobs)
    return SystemResult(method.upper(), out, n_obs)
