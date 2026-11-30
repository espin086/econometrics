"""Guard for optional extras, so a missing package fails with the install command."""

from __future__ import annotations

import importlib

PANEL_HINT = 'this estimator needs linearmodels. Install it with: pip install "econometrics[panel]"'


def require_panel() -> None:
    """Raise ``ImportError`` naming the ``panel`` extra when ``linearmodels`` is missing."""
    try:
        importlib.import_module("linearmodels")
    except ImportError as exc:
        raise ImportError(PANEL_HINT) from exc
