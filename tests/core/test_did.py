"""Difference-in-differences, event study and sharp RD on data with known effects.

Spec 0006 shared-estimators: difference-in-differences, event study and regression discontinuity.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from econometrics.core import did as dd

warnings.simplefilter("ignore")


def _two_by_two(seed: int = 0, n: int = 600, effect: float = 2.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"unit": np.repeat(np.arange(n // 2), 2), "post": np.tile([0, 1], n // 2)})
    d["treated"] = (d.unit % 2).astype(int)
    d["x"] = rng.normal(size=n)
    d["y"] = (
        1
        + 0.5 * d.treated
        + 0.3 * d.post
        + effect * d.treated * d.post
        + 0.4 * d.x
        + rng.normal(size=n)
    )
    return d


def _staggered(seed: int = 2) -> pd.DataFrame:
    """Unit and time effects plus a 1.5 jump at adoption (period 5, 7 or never): parallel trends."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(90):
        ft = [5, 7, np.nan][i % 3]
        for t in range(12):
            eff = 1.5 if (not np.isnan(ft) and t >= ft) else 0.0
            y = 0.1 * i + 0.2 * t + eff + rng.normal(scale=0.5)
            rows.append({"i": i, "t": t, "ft": ft, "y": y})
    return pd.DataFrame(rows)


def test_did_equals_four_means() -> None:
    """Scenario: DiD equals the difference of four means (2x2, no covariates, 1e-10)."""
    d = _two_by_two()
    y = d.y.to_numpy()
    tr, po = d.treated.to_numpy() == 1, d.post.to_numpy() == 1
    four_means = (y[tr & po].mean() - y[tr & ~po].mean()) - (
        y[~tr & po].mean() - y[~tr & ~po].mean()
    )
    r = dd.did(d, "y", "treated", "post", cluster="unit")
    assert r.att.coefficient == pytest.approx(four_means, abs=1e-10)
    assert r.means_did == pytest.approx(four_means, abs=1e-10)
    assert r.means["treated_post"] == pytest.approx(y[tr & po].mean(), abs=1e-12)
    assert r.att.coefficient == pytest.approx(2.0, abs=0.3)
    assert r.robust == "cluster" and r.n_obs == 600 and r.controls == ()


def test_did_with_controls() -> None:
    d = _two_by_two(seed=1)
    r = dd.did(d, "y", "treated", "post", ["x"])
    assert r.robust == "hc1" and r.controls == ("x",)
    assert r.regression.coef("x") == pytest.approx(0.4, abs=0.15)
    assert abs(r.att.coefficient - 2.0) < 3 * r.att.se


def test_event_study_pre_trend_zero() -> None:
    """Scenario: no pre-trend in a clean design (parallel trends by construction)."""
    es = dd.event_study(_staggered(), "y", "i", "t", "ft", window=(-3, 3))
    leads = [k for k in es.coefficients if k < es.reference]
    assert leads == [-3, -2]
    for k in leads:
        assert es.coefficients[k].p > 0.05, k
    assert not es.pretrend.reject and es.pretrend.df == 2


def test_event_study_recovers_effect_and_warns_on_staggering() -> None:
    es = dd.event_study(_staggered(), "y", "i", "t", "ft", window=(-3, 3))
    assert es.window == (-3, 3) and es.reference == -1 and -1 not in es.coefficients
    assert es.n_obs == 90 * 12
    assert all(abs(es.coefficients[k].coefficient) < 0.4 for k in (-3, -2))
    assert all(es.coefficients[k].coefficient == pytest.approx(1.5, abs=0.4) for k in (0, 1, 2))
    assert "staggered" in es.warning


def test_event_study_without_leads_or_staggering() -> None:
    d = _staggered()
    d = d[d.ft != 7]  # one adoption date and the never-treated
    es = dd.event_study(d, "y", "i", "t", "ft", window=(-1, 2))
    assert es.warning == ""
    assert es.pretrend.statistic == 0.0 and es.pretrend.pvalue == 1.0 and not es.pretrend.reject
    assert es.coefficients[0].coefficient == pytest.approx(1.5, abs=0.4)


def test_event_study_missing_extra_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "linearmodels", None)
    with pytest.raises(ImportError, match=r"econometrics\[panel\]"):
        dd.event_study(_staggered(), "y", "i", "t", "ft")


def test_rd_recovers_jump() -> None:
    """Scenario: RD recovers the jump (2.0 at the cutoff)."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, 3000)
    y = 0.5 * x + 2.0 * (x >= 0) + rng.normal(scale=0.3, size=3000)
    r = dd.rd_sharp(pd.DataFrame({"y": y, "x": x}), "y", "x", 0.0, 0.5)
    assert abs(r.jump.coefficient - 2.0) < 3 * r.jump.se
    assert r.jump.se < 0.1  # the bound above is not met by an uninformative estimate
    assert r.cutoff == 0.0 and r.bandwidth == 0.5 and r.kernel == "triangular"
    assert r.n_left == int(((x < 0) & (x > -0.5)).sum())
    assert r.n_right == int(((x >= 0) & (x < 0.5)).sum())


def test_rd_at_nonzero_cutoff() -> None:
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 10, 4000)
    y = 1 + 0.3 * x - 1.0 * (x >= 6) + rng.normal(scale=0.3, size=4000)
    r = dd.rd_sharp(pd.DataFrame({"y": y, "x": x}), "y", "x", 6.0, 2.0)
    assert abs(r.jump.coefficient + 1.0) < 3 * r.jump.se
