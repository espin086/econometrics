"""Panel data: pooled OLS, fixed effects, random effects, first differences, the Hausman test,
clustered errors and the within-panel misspecification checks.

Math and sources
----------------
    y_it = x_it' b + a_i + e_it                          (Wooldridge 2010, ch. 10; Baltagi 2021)
    Pooled OLS ignores a_i; consistent only when a_i is uncorrelated with x_it.
    Fixed effects (within): demean by unit,
        y_it - ybar_i = (x_it - xbar_i)' b + (e_it - ebar_i); optional time effects.
    Random effects (Swamy and Arora 1972): quasi-demean with
        theta = 1 - sqrt(s_e^2 / (s_e^2 + T s_a^2)).
    First differences: Delta y_it = Delta x_it' b + Delta e_it.
    Hausman (1978): H = (b_FE - b_RE)' [V_FE - V_RE]^-1 (b_FE - b_RE), chi2(K), on the common
        slopes; under the null both are consistent and RE is efficient. Computed from the
        unadjusted covariances. When V_FE - V_RE is not positive definite in the sample, the
        Mundlak (1978) regression form is used instead.
    Clustered errors by entity (Arellano 1987), or two-way by entity and time
        (Cameron, Gelbach and Miller 2011).
    Serial correlation within units (Wooldridge 2010, 10.6.3; Drukker 2003): regress the
        first-differenced residuals on their own lag; under no serial correlation in e the
        slope is -0.5.
    Cross-section dependence: Pesaran (2004) CD = sqrt(2 T / (N (N - 1))) sum_{i<j} rho_ij,
        N(0, 1).

linearmodels (the ``panel`` extra) is imported lazily. Pure functions; no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from econometrics.core._extras import require_panel
from econometrics.core.diagnostics import TestResult, result
from econometrics.core.regression import Term

ESTIMATORS = ("pooled", "fe", "re", "fd", "twfe")
COV_TYPES = ("unadjusted", "robust", "clustered", "kernel")


@dataclass(frozen=True)
class PanelFit:
    """Inputs (entity and time names), method, estimates and fit statistics of one estimate."""

    estimator: str
    cov_type: str
    cluster: str | None
    n_obs: int
    n_entities: int
    n_periods: int
    balanced: bool
    terms: dict[str, Term]
    r2_within: float
    r2_overall: float
    theta: float | None
    params: Any = None  # pandas Series, kept for the Hausman test
    cov: Any = None  # pandas DataFrame
    resid: Any = None  # pandas Series indexed by (entity, time)

    def coef(self, name: str) -> float:
        return self.terms[name].coefficient


def _indexed(data: Any, entity: str | None, time: str | None) -> Any:
    import pandas as pd

    df = data.set_index([entity, time]) if entity is not None and time is not None else data
    if not isinstance(df.index, pd.MultiIndex) or df.index.nlevels != 2:
        raise ValueError(
            "panel data needs an (entity, time) MultiIndex or entity= and time= columns"
        )
    return df.sort_index()


def fit_panel(
    data: Any,
    dependent: str,
    regressors: list[str],
    *,
    estimator: str = "fe",
    entity: str | None = None,
    time: str | None = None,
    cov_type: str = "clustered",
    cluster: str = "entity",
) -> PanelFit:
    """Estimate one panel model: pooled, within (``fe``, ``twfe``), Swamy-Arora ``re`` or ``fd``.

    ``cov_type="clustered"`` clusters by ``cluster`` (``entity``, ``time`` or ``both``).
    """
    require_panel()
    import pandas as pd
    from linearmodels.panel import FirstDifferenceOLS, PanelOLS, PooledOLS, RandomEffects

    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {', '.join(ESTIMATORS)}")
    if cov_type not in COV_TYPES:
        raise ValueError(f"cov_type must be one of {', '.join(COV_TYPES)}")
    df = _indexed(data, entity, time)[[dependent, *regressors]].dropna()
    y = df[dependent]
    x = df[regressors]
    xc = pd.concat([pd.Series(1.0, index=df.index, name="const"), x], axis=1)
    mod: Any
    if estimator == "pooled":
        mod = PooledOLS(y, xc)
    elif estimator == "fe":
        mod = PanelOLS(y, x, entity_effects=True)
    elif estimator == "twfe":
        mod = PanelOLS(y, x, entity_effects=True, time_effects=True)
    elif estimator == "re":
        mod = RandomEffects(y, xc)
    else:
        mod = FirstDifferenceOLS(y, x)
    kw: dict[str, Any] = {"cov_type": cov_type}
    if cov_type == "clustered":
        kw["cluster_entity"] = cluster in ("entity", "both")
        if estimator != "fd":  # first differences cluster by entity only
            kw["cluster_time"] = cluster in ("time", "both")
    res = mod.fit(**kw)
    terms = {
        str(k): Term(
            float(res.params[k]),
            float(res.std_errors[k]),
            float(res.tstats[k]),
            float(res.pvalues[k]),
        )
        for k in res.params.index
    }
    counts = df.groupby(level=0).size()
    theta = None
    if estimator == "re":
        theta = float(np.asarray(res.theta).ravel().mean())
    return PanelFit(
        estimator=estimator,
        cov_type=cov_type,
        cluster=cluster if cov_type == "clustered" else None,
        n_obs=int(res.nobs),
        n_entities=int(df.index.get_level_values(0).nunique()),
        n_periods=int(df.index.get_level_values(1).nunique()),
        balanced=bool(counts.nunique() == 1),
        terms=terms,
        r2_within=float(getattr(res, "rsquared_within", np.nan)),
        r2_overall=float(getattr(res, "rsquared_overall", np.nan)),
        theta=theta,
        params=res.params,
        cov=res.cov,
        resid=res.resids,
    )


def hausman(fe: PanelFit, re: PanelFit) -> TestResult:
    """Hausman (1978) test on the slopes common to both fits: d' [V_FE - V_RE]^+ d, chi2(K).

    Pass fits with ``cov_type="unadjusted"``. In finite samples ``V_FE - V_RE`` need not be
    positive definite, so the statistic can be negative and the test then does not reject;
    ``compare`` falls back to the Mundlak form in that case.
    """
    from scipy import stats

    common = [k for k in fe.params.index if k in re.params.index and k != "const"]
    d = (fe.params[common] - re.params[common]).to_numpy()
    v = (fe.cov.loc[common, common] - re.cov.loc[common, common]).to_numpy()
    stat = float(d @ np.linalg.pinv(v) @ d)
    df = len(common)
    return result(
        "Hausman", stat, df, float(stats.chi2.sf(stat, df)), "random effects are consistent"
    )


def mundlak(
    data: Any,
    dependent: str,
    regressors: list[str],
    *,
    entity: str | None = None,
    time: str | None = None,
) -> TestResult:
    """Regression form of the Hausman test (Mundlak 1978; Wooldridge 2010, 10.7.3).

    Add the unit means of the regressors to a pooled regression and Wald-test them with
    entity-clustered errors. Always non-negative and robust to heteroskedasticity and serial
    correlation.
    """
    import pandas as pd
    import statsmodels.api as sm
    from scipy import stats

    df = _indexed(data, entity, time)[[dependent, *regressors]].dropna()
    means = df[regressors].groupby(level=0).transform("mean").add_suffix("_mean")
    x = sm.add_constant(pd.concat([df[regressors], means], axis=1).to_numpy(dtype=float))
    codes, _ = pd.factorize(df.index.get_level_values(0))
    fit = sm.OLS(df[dependent].to_numpy(dtype=float), x).fit(
        cov_type="cluster", cov_kwds={"groups": codes}
    )
    k = len(regressors)
    idx = list(range(1 + k, 1 + 2 * k))
    b = np.asarray(fit.params)[idx]
    v = np.asarray(fit.cov_params())[np.ix_(idx, idx)]
    stat = float(b @ np.linalg.solve(v, b))
    return result(
        "Hausman",
        stat,
        k,
        float(stats.chi2.sf(stat, k)),
        "random effects are consistent (Mundlak regression form, clustered by entity)",
    )


def wooldridge_serial(
    data: Any,
    dependent: str,
    regressors: list[str],
    *,
    entity: str | None = None,
    time: str | None = None,
) -> TestResult:
    """Wooldridge (2010, 10.6.3) test for serial correlation in the idiosyncratic error.

    Regress the first-differenced residuals on their own lag and test the slope against -0.5
    with entity-clustered errors (Drukker 2003).
    """
    import pandas as pd
    import statsmodels.api as sm
    from scipy import stats

    df = _indexed(data, entity, time)[[dependent, *regressors]].dropna()
    d = df.groupby(level=0).diff().dropna()
    fd = sm.OLS(d[dependent].to_numpy(), d[regressors].to_numpy()).fit()
    e = d[[]].assign(e=fd.resid)
    e["lag"] = e.groupby(level=0)["e"].shift(1)
    e = e.dropna()
    codes, uniques = pd.factorize(e.index.get_level_values(0))
    aux = sm.OLS(e["e"].to_numpy(), e[["lag"]].to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": codes}
    )
    b, se = float(aux.params[0]), float(aux.bse[0])
    f = ((b + 0.5) / se) ** 2
    n_g = len(uniques)
    return result(
        "Wooldridge serial correlation",
        f,
        (1, n_g - 1),
        float(stats.f.sf(f, 1, n_g - 1)),
        "no first-order serial correlation in the idiosyncratic error",
    )


def pesaran_cd(resid: Any) -> TestResult:
    """Pesaran (2004) CD on panel residuals indexed by (entity, time).

    CD = sqrt(2 T / (N (N - 1))) sum_{i<j} rho_ij, N(0, 1); pairwise-complete correlations.
    """
    from scipy import stats

    wide = resid.unstack(level=0)
    n = wide.shape[1]
    t = wide.shape[0]
    corr = wide.corr(min_periods=3).to_numpy()
    rho = corr[np.triu_indices(n, 1)]
    rho = rho[~np.isnan(rho)]
    cd = float(np.sqrt(2 * t / (n * (n - 1))) * rho.sum())
    return result(
        "Pesaran CD", cd, None, float(2 * stats.norm.sf(abs(cd))), "no cross-section dependence"
    )


@dataclass(frozen=True)
class PanelComparison:
    pooled: PanelFit
    fe: PanelFit
    re: PanelFit
    hausman: TestResult
    serial: TestResult
    cross_section: TestResult
    preferred: str
    reason: str


def compare(
    data: Any,
    dependent: str,
    regressors: list[str],
    *,
    entity: str | None = None,
    time: str | None = None,
    cov_type: str = "clustered",
) -> PanelComparison:
    """Pooled, FE and RE side by side, the Hausman test and the within-panel checks.

    The Hausman (1978) statistic uses the unadjusted covariances; when it is negative the
    Mundlak (1978) regression form replaces it. The stated choice follows the test.
    """
    require_panel()

    def fit(estimator: str, cov: str) -> PanelFit:
        return fit_panel(
            data, dependent, regressors, estimator=estimator, entity=entity, time=time, cov_type=cov
        )

    pooled = fit("pooled", cov_type)
    fe = fit("fe", cov_type)
    re = fit("re", cov_type)
    h = hausman(fit("fe", "unadjusted"), fit("re", "unadjusted"))
    if h.statistic < 0:  # V_FE - V_RE not positive definite in this sample: regression form
        h = mundlak(data, dependent, regressors, entity=entity, time=time)
    serial = wooldridge_serial(data, dependent, regressors, entity=entity, time=time)
    cd = pesaran_cd(fe.resid)
    if h.reject:
        pref = "fe"
        why = (
            "Hausman rejects: the unit effects correlate with the regressors, so RE is inconsistent"
        )
    else:
        pref = "re"
        why = (
            "Hausman does not reject: RE is consistent and more efficient; "
            "FE stays as the robustness check"
        )
    return PanelComparison(pooled, fe, re, h, serial, cd, pref, why)
