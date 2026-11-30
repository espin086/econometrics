"""Difference-in-differences, event studies and the sharp regression discontinuity.

Math and sources
----------------
2x2 difference-in-differences (Angrist and Pischke 2009, ch. 5; Card and Krueger 1994):
    y_it = b0 + b1 treated_i + b2 post_t + d (treated_i x post_t) + x_it' g + e_it
    with no controls, d = (ybar_T,post - ybar_T,pre) - (ybar_C,post - ybar_C,pre) exactly.
    Identifying assumption: parallel trends in the untreated outcome. Errors clustered by the
    unit of treatment assignment (Bertrand, Duflo and Mullainathan 2004).
Event study (two-way fixed effects with relative-time dummies; Freyaldenhoven et al. 2021):
    y_it = a_i + l_t + sum_{k != -1} d_k 1[t - E_i = k] + e_it, E_i the first treated period.
    The leads (k < -1) test pre-trends jointly; with staggered adoption and heterogeneous
    effects TWFE weights can be negative (Goodman-Bacon 2021; Sun and Abraham 2021), so the
    result says so.
Sharp regression discontinuity (Imbens and Lemieux 2008; Cattaneo, Idrobo and Titiunik 2020):
    local linear regression with a triangular kernel within bandwidth h of the cutoff c:
    y = a + t D + b (x - c) + g D (x - c), D = 1[x >= c]; t is the jump at the cutoff.

The event study needs linearmodels (the ``panel`` extra), imported lazily. Pure functions;
no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from econometrics.core._extras import require_panel
from econometrics.core.diagnostics import TestResult, result
from econometrics.core.regression import Regression, Term, regress


@dataclass(frozen=True)
class DidResult:
    outcome: str
    treated: str
    post: str
    controls: tuple[str, ...]
    robust: str
    n_obs: int
    att: Term
    means: dict[str, float]  # treated_pre, treated_post, control_pre, control_post
    regression: Regression
    method: str = "2x2 difference-in-differences by OLS with the interaction term"

    @property
    def means_did(self) -> float:
        m = self.means
        return (m["treated_post"] - m["treated_pre"]) - (m["control_post"] - m["control_pre"])


def did(
    data: Any,
    outcome: str,
    treated: str,
    post: str,
    controls: list[str] | None = None,
    *,
    cluster: str | None = None,
    robust: str = "hc1",
) -> DidResult:
    """2x2 DiD: the coefficient on treated x post in y = b0 + b1 T + b2 P + d (T x P) + x'g + e.

    ``cluster`` names the column to cluster on (the treatment unit).
    """
    ctrl = list(controls or [])
    cols = [outcome, treated, post, *ctrl] + ([cluster] if cluster else [])
    df = data[cols].dropna().copy()
    df["treated_x_post"] = df[treated] * df[post]
    x = df[[treated, post, "treated_x_post", *ctrl]].astype(float)
    if cluster:
        reg = regress(df[outcome].astype(float), x, robust="cluster", groups=df[cluster])
        rob = "cluster"
    else:
        reg = regress(df[outcome].astype(float), x, robust=robust)
        rob = robust
    g = df.groupby([treated, post])[outcome].mean()
    means = {
        "control_pre": float(g.loc[(0, 0)]),
        "control_post": float(g.loc[(0, 1)]),
        "treated_pre": float(g.loc[(1, 0)]),
        "treated_post": float(g.loc[(1, 1)]),
    }
    return DidResult(
        outcome,
        treated,
        post,
        tuple(ctrl),
        rob,
        reg.n_obs,
        reg.terms["treated_x_post"],
        means,
        reg,
    )


@dataclass(frozen=True)
class EventStudy:
    window: tuple[int, int]
    reference: int
    coefficients: dict[int, Term]
    pretrend: TestResult
    n_obs: int
    warning: str
    method: str = "two-way fixed effects with relative-time dummies, errors clustered by entity"


def event_study(
    data: Any,
    outcome: str,
    entity: str,
    time: str,
    first_treated: str,
    *,
    window: tuple[int, int] = (-4, 4),
    reference: int = -1,
) -> EventStudy:
    """TWFE event study: y_it = a_i + l_t + sum_{k != reference} d_k 1[t - E_i = k] + e_it.

    ``first_treated`` holds each unit's first treated period (NaN for never-treated units).
    Event times outside the window are binned into the end points.
    """
    require_panel()
    import pandas as pd
    from linearmodels.panel import PanelOLS
    from scipy import stats

    df = data[[outcome, entity, time, first_treated]].copy()
    rel = (df[time] - df[first_treated]).clip(window[0], window[1])
    ks = [k for k in range(window[0], window[1] + 1) if k != reference]
    names = []
    for k in ks:
        nm = f"ev_m{-k}" if k < 0 else f"ev_p{k}"
        df[nm] = (rel == k).astype(float).fillna(0.0)
        names.append(nm)
    df = df.set_index([entity, time]).sort_index()
    res = PanelOLS(df[outcome], df[names], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    coefs = {
        k: Term(
            float(res.params[n]),
            float(res.std_errors[n]),
            float(res.tstats[n]),
            float(res.pvalues[n]),
        )
        for k, n in zip(ks, names, strict=True)
    }
    leads = [n for k, n in zip(ks, names, strict=True) if k < reference]
    null = "no effect before treatment"
    if leads:
        b = res.params[leads].to_numpy()
        v = res.cov.loc[leads, leads].to_numpy()
        w = float(b @ np.linalg.solve(v, b))
        pre = result("pre-trend Wald", w, len(leads), float(stats.chi2.sf(w, len(leads))), null)
    else:
        pre = result("pre-trend Wald", 0.0, 0, 1.0, null)
    staggered = pd.Series(data[first_treated]).dropna().nunique() > 1
    warn = (
        (
            "staggered adoption: TWFE can weight some effects negatively; check with a "
            "heterogeneity-robust estimator (Sun and Abraham 2021; Callaway and Sant'Anna 2021)"
        )
        if staggered
        else ""
    )
    return EventStudy(window, reference, coefs, pre, int(res.nobs), warn)


@dataclass(frozen=True)
class RDResult:
    cutoff: float
    bandwidth: float
    jump: Term
    n_left: int
    n_right: int
    kernel: str = "triangular"
    method: str = "sharp RD, local linear with separate slopes, HC1 errors"


def rd_sharp(data: Any, outcome: str, running: str, cutoff: float, bandwidth: float) -> RDResult:
    """Sharp RD: local linear y = a + t D + b (x - c) + g D (x - c) within ``bandwidth`` of c.

    Triangular kernel weights 1 - |x - c| / h (Imbens and Lemieux 2008); t is the jump.
    """
    import pandas as pd

    df = data[[outcome, running]].dropna()
    xc = df[running].to_numpy(dtype=float) - cutoff
    keep = np.abs(xc) < bandwidth
    xc = xc[keep]
    y = df[outcome].to_numpy(dtype=float)[keep]
    d = (xc >= 0).astype(float)
    w = 1.0 - np.abs(xc) / bandwidth
    x = pd.DataFrame({"D": d, "x": xc, "D_x": d * xc})
    reg = regress(pd.Series(y), x, robust="hc1", weights=w)
    return RDResult(cutoff, bandwidth, reg.terms["D"], int((d == 0).sum()), int((d == 1).sum()))
