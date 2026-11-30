"""Estimator known answers: statsmodels equivalence and simulated block recovery."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.tsa.api import VAR

from econometrics.core.svar.data import deterministic, lag_matrix, make_dataset
from econometrics.core.svar.estimate import VarFit, fit_block_var, fit_var, max_root, stability
from tests.core.svar.sim import A_TRUE, block_dgp


def test_unrestricted_matches_statsmodels() -> None:
    d = block_dgp(n=250, seed=3)
    fit = fit_var(d.values, 2, deterministic(250))
    ref = VAR(d.values).fit(2, trend="c")
    np.testing.assert_allclose(fit.coef, ref.params, atol=1e-8)
    np.testing.assert_allclose(fit.resid, ref.resid, atol=1e-8)


def test_recovers_simulated_block_dgp() -> None:
    d = block_dgp(n=4000, seed=4)
    fit = fit_block_var(d.values, 1, deterministic(4000), 2)
    assert np.all(fit.A[0][:2, 2:] == 0.0)
    assert abs(fit.A[0][2, 0] - 0.3) < 0.05
    assert abs(fit.A[0][0, 0] - 0.5) < 0.05
    assert max_root(fit) < 1


def test_restricted_equals_unrestricted_when_foreign_block_unrelated() -> None:
    """Domestic equations of the block fit keep every lag, so their residual variance can
    only be at least as small as the restricted foreign equations allow."""
    d = block_dgp(n=300, seed=5)
    det = deterministic(300)
    r = fit_block_var(d.values, 1, det, 2)
    u = fit_var(d.values, 1, det)
    assert np.linalg.det(r.sigma) >= np.linalg.det(u.sigma) - 1e-12


def test_make_dataset_keeps_last_complete_block() -> None:
    vals = np.array([[1.0, 2.0], [np.nan, 1.0], [3.0, 4.0], [5.0, 6.0]])
    ds = make_dataset(["a", "b"], vals, ["d0", "d1", "d2", "d3"], [1, 2, 3, 4])
    assert ds.dates == ("d2", "d3")
    assert ds.season is not None and list(ds.season) == [3, 4]


def test_lag_matrix_layout() -> None:
    y = np.arange(10.0).reshape(5, 2)
    x = lag_matrix(y, 2)
    np.testing.assert_array_equal(x[0], [2.0, 3.0, 0.0, 1.0])


def test_seasonal_dummies_are_centred() -> None:
    season = np.array([1 + (t % 12) for t in range(24)])
    det = deterministic(24, trend=True, season=season, period=12)
    assert det.shape == (24, 13)
    np.testing.assert_allclose(det[:, 2:].sum(axis=0), 0.0, atol=1e-12)


def _fit_from(a: np.ndarray) -> VarFit:
    """A VarFit that carries only the lag matrices ``a`` (p, k, k); the rest is filler."""
    k = a.shape[1]
    zero = np.zeros((1, k))
    return VarFit(a.shape[0], 0, a, np.zeros((k, 1)), zero, np.eye(k), 0, 1, np.zeros((1, 1)), zero)


def test_stability_known_stable_var() -> None:
    """Triangular A_1: the companion roots are its diagonal."""
    rep = stability(_fit_from(np.array([[[0.5, 0.0], [0.3, 0.8]]])))
    assert rep.stable
    assert rep.max_root == pytest.approx(0.8)
    assert rep.moduli == pytest.approx((0.8, 0.5))


def test_stability_known_explosive_var() -> None:
    rep = stability(_fit_from(np.array([[[1.1, 0.0], [0.2, 0.3]]])))
    assert not rep.stable
    assert rep.max_root == pytest.approx(1.1)


def test_stability_unit_root_is_not_stable() -> None:
    assert not stability(_fit_from(np.array([[[1.0]]]))).stable


def test_stability_ar2_roots_closed_form() -> None:
    """y_t = 0.5 y_{t-1} + 0.3 y_{t-2}: roots of z^2 - 0.5 z - 0.3 = 0."""
    rep = stability(_fit_from(np.array([[[0.5]], [[0.3]]])))
    disc = np.sqrt(0.25 + 1.2)
    assert rep.moduli == pytest.approx(((0.5 + disc) / 2, (disc - 0.5) / 2))
    assert rep.stable


def test_stability_agrees_with_estimated_stable_process() -> None:
    d = block_dgp(n=4000, seed=4)
    rep = stability(fit_var(d.values, 1, deterministic(4000)))
    assert rep.stable
    # true roots of the simulated A are its diagonal blocks' eigenvalues, the largest near 0.59
    assert rep.max_root == pytest.approx(np.max(np.abs(np.linalg.eigvals(A_TRUE))), abs=0.05)
