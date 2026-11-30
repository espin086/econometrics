"""Impulse responses and variance decompositions."""

from __future__ import annotations

import numpy as np
import pytest

from econometrics.core.svar.data import deterministic
from econometrics.core.svar.estimate import VarFit, fit_block_var, fit_var
from econometrics.core.svar.irf import (
    fevd,
    historical_decomposition,
    irf,
    long_run_impact,
    ma_coefficients,
)
from econometrics.core.svar.sign import sign_restrictions
from tests.core.svar.sim import block_dgp


def test_foreign_irf_to_domestic_shock_is_zero() -> None:
    d = block_dgp(n=300, seed=1)
    theta = irf(fit_block_var(d.values, 2, deterministic(300), 2), 24)
    assert np.all(theta[:, :2, 2:] == 0.0)


def test_recursive_a0_block_triangular() -> None:
    d = block_dgp(n=300, seed=2)
    theta = irf(fit_block_var(d.values, 1, deterministic(300), 2), 0)
    assert np.allclose(np.triu(theta[0], 1), 0.0)


def test_fevd_rows_sum_to_one() -> None:
    d = block_dgp(n=300, seed=3)
    share = fevd(irf(fit_var(d.values, 2, deterministic(300)), 12))
    np.testing.assert_allclose(share.sum(axis=2), 1.0)


def test_ma_coefficients_var1_powers() -> None:
    a = np.array([[[0.5, 0.1], [0.0, 0.3]]])
    phi = ma_coefficients(a, 3)
    np.testing.assert_allclose(phi[3], np.linalg.matrix_power(a[0], 3))


def test_historical_decomposition_adds_up_to_shock_driven_part() -> None:
    d = block_dgp(n=200, seed=4)
    fit = fit_var(d.values, 1, deterministic(200))
    hd = historical_decomposition(fit)
    # with zero initial deviation the shock contributions rebuild y_t minus its baseline:
    # the first row is just the impact of the first residual
    np.testing.assert_allclose(hd[0].sum(axis=1), fit.resid[0], atol=1e-10)


def _three_variable_fit(p: int = 1) -> VarFit:
    d = block_dgp(n=400, seed=7).select(["f1", "d1", "d2"])
    return fit_var(d.values, p, deterministic(400))


def test_long_run_impact_closed_form() -> None:
    """A_1 = 0.5 I gives C(1) = 2 I, so the long-run impact matrix is chol(Sigma) itself."""
    sigma = np.array([[1.0, 0.5], [0.5, 2.0]])
    zero = np.zeros((1, 2))
    fit = VarFit(
        1, 0, 0.5 * np.eye(2)[None], np.zeros((2, 1)), zero, sigma, 0, 1, np.zeros((1, 1)), zero
    )
    expected = np.array([[1.0, 0.0], [0.5, np.sqrt(1.75)]])
    np.testing.assert_allclose(long_run_impact(fit), expected, atol=1e-12)


def test_long_run_impact_is_lower_triangular_in_the_long_run() -> None:
    """``(I - A_1 - ... - A_p)^{-1} P`` is lower triangular with a positive diagonal, equals
    the Cholesky factor of the long-run covariance, and ``P P' = Sigma``."""
    fit = _three_variable_fit(p=2)
    pm = long_run_impact(fit)
    c1 = np.linalg.inv(np.eye(3) - fit.A[0] - fit.A[1])
    np.testing.assert_allclose(pm @ pm.T, fit.sigma, atol=1e-12)
    np.testing.assert_allclose(np.triu(c1 @ pm, 1), 0.0, atol=1e-12)
    assert np.all(np.diag(c1 @ pm) > 0)
    np.testing.assert_allclose(c1 @ pm, np.linalg.cholesky(c1 @ fit.sigma @ c1.T), atol=1e-12)
    # the cumulated responses converge to the long-run matrix
    np.testing.assert_allclose(irf(fit, 400, impact=pm).sum(axis=0), c1 @ pm, atol=1e-8)


def test_long_run_impact_uses_supplied_sigma() -> None:
    fit = _three_variable_fit()
    sigma = 2.0 * fit.sigma
    pm = long_run_impact(fit, sigma)
    np.testing.assert_allclose(pm @ pm.T, sigma, atol=1e-12)


def test_sign_restrictions_satisfied_in_every_draw() -> None:
    """Scenario: sign restrictions hold in every accepted draw. Responses are rebuilt here
    as ``A^h P`` (VAR(1)) rather than read from the function's own bands."""
    fit = _three_variable_fit()
    signs = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 0]])
    restrict = 2
    res = sign_restrictions(fit, signs, horizon=8, restrict_horizon=restrict, draws=60, seed=3)
    assert res.accepted == 60 == res.impacts.shape[0]
    assert res.tried >= res.accepted
    a1 = fit.A[0]
    for pm in res.impacts:
        np.testing.assert_allclose(pm @ pm.T, fit.sigma, atol=1e-10)
        for h in range(restrict + 1):
            resp = np.linalg.matrix_power(a1, h) @ pm
            for i in range(3):
                for j in range(3):
                    if signs[i, j] != 0:
                        assert np.sign(resp[i, j]) == signs[i, j], (h, i, j)


def test_sign_restrictions_are_seeded_and_banded() -> None:
    fit = _three_variable_fit()
    signs = [[1, 1, 0], [1, -1, 0], [1, 0, 0]]
    a = sign_restrictions(fit, signs, horizon=8, draws=40, seed=3)
    b = sign_restrictions(fit, signs, horizon=8, draws=40, seed=3)
    c = sign_restrictions(fit, signs, horizon=8, draws=40, seed=4)
    assert np.array_equal(a.impacts, b.impacts)
    assert not np.array_equal(a.impacts, c.impacts)
    assert a.median.shape == (9, 3, 3)
    assert np.all(a.lower <= a.median) and np.all(a.median <= a.upper)
    # the restricted impact responses keep their sign across the whole band
    assert np.all(a.lower[0, :, 0] > 0) and a.upper[0, 1, 1] < 0


def test_sign_restrictions_reject_bad_input() -> None:
    fit = _three_variable_fit()
    with pytest.raises(ValueError, match="k x k"):
        sign_restrictions(fit, [[1, 0], [0, 1]])


def test_sign_restrictions_raise_when_no_rotation_can_satisfy_them() -> None:
    """With Sigma = I every candidate impact matrix is orthogonal. Two orthogonal columns
    cannot both have entries of one sign throughout (their inner product would not be zero),
    so asking shocks 0 and 1 to move all three variables up is infeasible, flips included."""
    zero = np.zeros((1, 3))
    fit = VarFit(
        1, 0, 0.5 * np.eye(3)[None], np.zeros((3, 1)), zero, np.eye(3), 0, 1, np.zeros((1, 1)), zero
    )
    with pytest.raises(ValueError, match="no rotation"):
        sign_restrictions(fit, [[1, 1, 0], [1, 1, 0], [1, 1, 0]], draws=5, seed=0, max_tries=300)
