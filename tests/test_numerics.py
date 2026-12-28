"""Checks for equivalent designs and the two independent samples."""

import numpy as np
import pytest

from calibration import (
    IdentificationError,
    bootstrap_rc,
    calibrated_values,
    hc1,
    rc_fit,
)


def test_hc1_with_nearly_redundant_control():
    d, w, y = np.random.default_rng(410).normal(size=(3, 100))
    v = np.column_stack((np.ones(len(d)), d))
    # Partialling w out on v gives the slope's HC1 variance directly.
    r = w - v @ np.linalg.lstsq(v, w, rcond=None)[0]
    full = np.column_stack((v, w))
    e = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]
    se = np.sqrt(len(y) / (len(y) - 3)) * np.linalg.norm(r * e) / (r @ r)

    # Replacing w by d + s*w divides its slope and SE by s.
    s = 1e-8
    _, actual = hc1(np.column_stack((v, d + s * w)), y)
    np.testing.assert_allclose(s * actual[2], se, rtol=1e-6)


def test_ridge_ignores_redundant_penalized_features():
    d, p, x = np.random.default_rng(12).normal(size=(3, 100))
    v = np.column_stack((np.ones(len(d)), d))
    ref = calibrated_values(v, p[:, None], x, v, p[:, None], 0.1)
    extra = np.column_stack((p, 100 * d, 1 + 2 * d, np.ones(len(d))))
    actual = calibrated_values(v, extra, x, v, extra, 0.1)
    np.testing.assert_allclose(actual, ref, atol=1e-12)
    np.testing.assert_allclose(v.T @ (x - actual), 0, atol=1e-12)

    # If every surrogate lies in the span of V, there is no separate control.
    with pytest.raises(IdentificationError):
        rc_fit((v, extra[:, 1:], x, None), (v, extra[:, 1:], None, x), 0.1)


@pytest.mark.parametrize("scale", [1e-180, 1e-18, 1.0, 1e18, 1e180])
def test_ridge_is_invariant_to_individual_proxy_units(scale):
    d, p, w, x = np.random.default_rng(73).normal(size=(4, 100))
    v = np.column_stack((np.ones(len(d)), d))
    features = np.column_stack((p, w))
    base = calibrated_values(v, features, x, v, features, 0.1)
    changed = features * [1, scale]
    actual = calibrated_values(v, changed, x, v, changed, 0.1)
    np.testing.assert_allclose(actual, base, atol=1e-12)


@pytest.mark.parametrize("penalty", [0, 0.1])
def test_reject_misaligned_proxy_columns(penalty):
    d, p, w, x = np.random.default_rng(41).normal(size=(4, 30))
    v = np.column_stack((np.ones(len(d)), d))
    features = np.column_stack((p, w))
    with pytest.raises(ValueError, match="proxy columns"):
        calibrated_values(v, features, x, v, features[:, :1], penalty)
    with pytest.raises(ValueError, match="rows"):
        calibrated_values(v, features, x, v, features[:1], penalty)


def test_bootstrap_needs_no_target_labels_or_calibration_outcomes():
    rng = np.random.default_rng(13)

    def draw(n):
        d, w, u, e = rng.normal(size=(4, n))
        x = d + w + u
        v = np.column_stack((np.ones(n), d))
        return v, w[:, None], x, 0.5 * d + x + e

    cal, target = draw(80), draw(200)
    expected = bootstrap_rc(cal, target, np.random.default_rng(7), draws=11)
    actual = bootstrap_rc(
        (*cal[:3], None),
        (*target[:2], None, target[3]),
        np.random.default_rng(7),
        draws=11,
    )
    np.testing.assert_allclose(actual, expected)

    with pytest.raises(ValueError, match="matching rows"):
        bootstrap_rc(cal, (*target[:2], None, target[3][:-1]), rng, draws=11)
