"""Set identification by sign restrictions.

``P = chol(Sigma_u) Q`` with ``Q`` drawn uniformly (Haar measure) from the orthogonal group
by the QR decomposition of a Gaussian matrix, the diagonal of ``R`` made positive
(Rubio-Ramírez, Waggoner and Zha 2010, Algorithm 2). A draw is kept when its impulse
responses obey the declared signs over the restricted horizons (Uhlig 2005). Every kept
``P`` satisfies ``P P' = Sigma_u``; the reported bands are pointwise quantiles over the kept
draws, so they describe the identified set and not one structural model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from econometrics.core.svar.data import Array
from econometrics.core.svar.estimate import VarFit
from econometrics.core.svar.irf import impact_matrix, ma_coefficients


@dataclass(frozen=True)
class SignResult:
    """Accepted rotations. ``impacts`` is (accepted, k, k); ``median``, ``lower`` and
    ``upper`` are (horizon + 1, k, k) pointwise quantiles of the accepted responses."""

    accepted: int
    tried: int
    horizon: int
    median: Array
    lower: Array
    upper: Array
    impacts: Array
    seed: int


def sign_restrictions(
    fit: VarFit,
    signs: Array | Sequence[Sequence[float]],
    *,
    horizon: int = 20,
    restrict_horizon: int = 0,
    draws: int = 1000,
    seed: int = 0,
    level: float = 0.68,
    max_tries: int | None = None,
) -> SignResult:
    """Sign-restricted SVAR (Uhlig 2005; Rubio-Ramírez, Waggoner and Zha 2010).

    ``signs`` is k x k with +1, -1 or 0 (free): the sign of variable i's response to shock j
    at horizons ``0..restrict_horizon``. A column that fails but whose negation passes is
    flipped (a shock is identified up to sign). Stops after ``draws`` accepted rotations or
    ``max_tries`` candidates (default ``200 * draws``); raises when none is accepted.
    """
    s = np.asarray(signs, dtype=float)
    k = fit.k
    if s.shape != (k, k):
        raise ValueError("signs must be k x k")
    rng = np.random.default_rng(seed)
    chol = impact_matrix(fit.sigma)
    phi = ma_coefficients(fit.A, horizon)
    keep: list[Array] = []
    tries = 0
    limit = max_tries or draws * 200
    mask = s != 0
    while len(keep) < draws and tries < limit:
        tries += 1
        q, r = np.linalg.qr(rng.standard_normal((k, k)))
        q = q @ np.diag(np.sign(np.diag(r)))
        cand = chol @ q
        resp = np.einsum("hik,kj->hij", phi[: restrict_horizon + 1], cand)
        ok = True
        for j in range(k):
            col = mask[:, j]
            if not col.any():
                continue
            good = bool(np.all(np.sign(resp[:, col, j]) == s[col, j]))
            if not good and np.all(np.sign(-resp[:, col, j]) == s[col, j]):
                cand[:, j] *= -1
                resp[:, :, j] *= -1
                good = True
            if not good:
                ok = False
                break
        if ok:
            keep.append(cand)
    if not keep:
        raise ValueError("no rotation satisfied the sign restrictions; check them for consistency")
    imps = np.stack(keep)
    theta = np.einsum("hik,dkj->dhij", phi, imps)
    a = (1 - level) / 2
    lo, med, hi = np.quantile(theta, [a, 0.5, 1 - a], axis=0)
    return SignResult(len(keep), tries, horizon, med, lo, hi, imps, seed)
