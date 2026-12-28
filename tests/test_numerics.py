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


@pytest.mark.parametrize("scale", [1e-180, 1e16, 1e180])
def test_ols_rank_and_hc1_are_independent_of_units(scale):
    a = np.array([1.0, -1.0, 1.0, -1.0])
    b = np.array([1.0, 1.0, -1.0, -1.0])
    design = np.column_stack((np.ones(4), a * scale))
    beta, se = hc1(design, 1 + a + b)
    np.testing.assert_allclose(beta * [1, scale], [1, 1], atol=1e-12)
    # The residual is b, with all squared residuals one and 4 - 2 df.
    np.testing.assert_allclose(se * [1, scale], np.sqrt(0.5), atol=1e-12)
    other = np.column_stack((np.ones(4), b))
    m = calibrated_values(other, scale * a, 1 + a, other, scale * a)
    np.testing.assert_allclose(m, 1 + a, atol=1e-12)


@pytest.mark.parametrize("copies", [2, 6])
def test_tiny_positive_ridge_penalty_on_duplicate_proxies(copies):
    v = np.ones((4, 1))
    x = np.array([1.0, -1.0, 1.0, -1.0])
    p = np.tile(x[:, None], (1, copies))
    penalty = 1e-17
    m = calibrated_values(v, p, x, v, p, penalty)
    np.testing.assert_allclose(m, x * copies / (copies + penalty), atol=1e-12)
    with pytest.raises(IdentificationError):
        calibrated_values(v, p, x, v, p, penalty=0)


def test_ridge_assigns_equal_weights_to_identical_proxies():
    x = np.random.default_rng(11).normal(size=100)
    proxy = np.tile([1.0, -1.0], 50)
    v = np.ones((len(x), 1))
    p = np.column_stack((proxy, proxy))
    # Evaluate each coefficient separately by varying one target proxy at a time.
    m = calibrated_values(v, p, x, np.ones((2, 1)), np.eye(2), 1e-17)
    np.testing.assert_allclose(m, x.mean() + proxy @ x / (2 * len(x)), atol=1e-12)


def test_bootstrap_accepts_the_same_lists_as_rc_fit():
    d, w, x, y = np.random.default_rng(614).normal(size=(4, 20))
    v = np.column_stack((np.ones(20), d))
    expected = bootstrap_rc(
        (v, w, x, None), (v, w, None, y), np.random.default_rng(1), 7
    )
    actual = bootstrap_rc(
        (v.tolist(), w.tolist(), x.tolist(), None),
        (v.tolist(), w.tolist(), None, y.tolist()),
        np.random.default_rng(1),
        7,
    )
    np.testing.assert_allclose(actual, expected)


def test_ridge_nearly_redundant_proxy_keeps_control_moments():
    rng = np.random.default_rng(17)
    d, w, e = rng.normal(size=(3, 80))
    v = np.column_stack((np.ones(len(d)), d))
    x = d + w + e
    proxy = d + 1e-10 * w
    m = calibrated_values(v, proxy, x, v, proxy, 0.1)
    np.testing.assert_allclose(v.T @ (x - m), 0, atol=1e-12)
    ref = calibrated_values(v, w, x, v, w, 0.1)
    # Storing the perturbation in float64 already loses some precision.
    np.testing.assert_allclose(m, ref, atol=1e-5)


@pytest.mark.parametrize("unit", [1.0, 1000.0])
def test_centered_time_is_redundant_with_intercept_and_timestamp(unit):
    rng = np.random.default_rng(6)
    elapsed = rng.integers(0, 86400, 20).astype(float)
    x = rng.normal(size=len(elapsed))
    target = np.array([10.0, 20000.0, 86400.0])

    def controls(times):
        return np.column_stack((np.ones(len(times)), (times + 1_700_000_000) * unit))

    p = elapsed - elapsed.mean()
    pt = target - elapsed.mean()
    expected = x.mean() + pt * ((p @ x) / (p @ p))
    actual = calibrated_values(
        controls(elapsed), p, x, controls(target), pt, penalty=0.1
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
