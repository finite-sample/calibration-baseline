"""Regression calibration with independent labeled and target samples."""

import numpy as np


class IdentificationError(ValueError):
    """The requested unregularized regression has no unique coefficient."""


def _scaled_fit(design, outcome):
    design = np.asarray(design, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    if design.ndim != 2 or outcome.ndim not in (1, 2) or len(outcome) != len(design):
        raise ValueError("Incompatible regression arrays")
    if not np.isfinite(design).all() or not np.isfinite(outcome).all():
        raise ValueError("Regression arrays must be finite")
    # Rank should reflect dependence between columns, not their reporting units.
    units = np.max(np.abs(design), axis=0, initial=0)
    if np.any(units == 0):
        raise IdentificationError("Regressor matrix is rank deficient")
    design = design / units
    coef, _, rank, _ = np.linalg.lstsq(design, outcome, rcond=None)
    if rank < design.shape[1]:
        raise IdentificationError("Regressor matrix is rank deficient")
    return design, coef, units


def ols(design, outcome):
    """Return full-rank least-squares coefficients in the original units."""
    _, coef, units = _scaled_fit(design, outcome)
    return coef / (units if coef.ndim == 1 else units[:, None])


def hc1(design, outcome):
    """OLS coefficients and heteroskedasticity-robust standard errors."""
    outcome = np.asarray(outcome, dtype=float)
    if outcome.ndim != 1:
        raise ValueError("HC1 requires a single outcome vector")
    design, coef, units = _scaled_fit(design, outcome)
    n, p = design.shape
    if n <= p:
        raise IdentificationError("No residual degrees of freedom")
    residual = outcome - design @ coef
    # Form the influence matrix directly. Inverting X'X squares the
    # condition number and can turn a positive variance into a negative one.
    q, r = np.linalg.qr(design)
    influence = np.linalg.solve(r, q.T * residual)
    se = np.sqrt(n / (n - p)) * np.hypot.reduce(influence, axis=1)
    return coef / units, se / units


def _design(v, p):
    v, p = np.asarray(v, dtype=float), np.asarray(p, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if v.ndim != 2 or p.ndim != 2 or v.shape[0] != p.shape[0]:
        raise ValueError("V and P must have matching rows")
    if not np.isfinite(v).all() or not np.isfinite(p).all():
        raise ValueError("Calibration and target designs must be finite")
    return v, p


def calibrated_values(v_cal, p_cal, x_cal, v_target, p_target, penalty=0.0):
    """Fit X on [V,P], leaving all downstream observed regressors V unpenalized.

    Positive penalty minimizes mean squared residual plus penalty * ||b||^2
    after residualizing P against V and standardizing its residual columns.
    The residualization and scale are learned on the calibration sample only.
    Proxies with no numerically distinct variation beyond V are excluded
    from the ridge fit. Unpenalized OLS still requires full column rank.
    """
    v_cal, p_cal = _design(v_cal, p_cal)
    v_target, p_target = _design(v_target, p_target)
    if v_cal.shape[1] != v_target.shape[1] or p_cal.shape[1] != p_target.shape[1]:
        raise ValueError("Calibration and target need matching V and proxy columns")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    if penalty == 0:
        coef = ols(np.column_stack((v_cal, p_cal)), x_cal)
        return np.column_stack((v_target, p_target)) @ coef
    # With an explicit intercept we can shift each control toward zero
    # without changing its span. Otherwise subtracting large fitted terms
    # (e.g., Unix timestamps) can give a redundant proxy spurious variation.
    intercept = (v_cal == 1).all(axis=0) & (v_target == 1).all(axis=0)
    if intercept.any() and len(v_cal):
        origin = np.clip(0.0, v_cal.min(axis=0), v_cal.max(axis=0))
        origin[intercept] = 0.0
        v_cal = v_cal - origin
        v_target = v_target - origin
    projection = ols(v_cal, p_cal)
    x_projection = ols(v_cal, x_cal)
    residual_p = p_cal - v_cal @ projection
    # Reorthogonalize before scaling a nearly redundant proxy. Apply this
    # small correction separately so adding it to projection cannot erase it.
    correction = ols(v_cal, residual_p)
    residual_p -= v_cal @ correction
    residual_x = x_cal - v_cal @ x_projection
    # A proxy in the span of V has no residual information. Standardizing
    # roundoff would manufacture a predictor. Use a relative tolerance for
    # each column so that changing a proxy's units cannot erase its signal.
    norm = np.hypot.reduce(residual_p, axis=0)
    rtol = max(v_cal.shape) * np.finfo(float).eps
    keep = norm > rtol * np.hypot.reduce(p_cal, axis=0)
    if not keep.any():
        return v_target @ x_projection
    scale = norm[keep] / np.sqrt(len(v_cal))
    standardized = residual_p[:, keep] / scale
    # Forming Z'Z can round a small positive penalty away. Use the SVD
    # directly with NumPy's relative rank tolerance. An absolute cutoff
    # can give exact duplicate columns different weights as n grows.
    u, s, vt = np.linalg.svd(standardized, full_matrices=False)
    keep_s = s > max(standardized.shape) * np.finfo(float).eps * s[0]
    n = len(standardized)
    gain = (s[keep_s] / n) / (s[keep_s] ** 2 / n + penalty)
    coef = (vt[keep_s].T * gain) @ (u[:, keep_s].T @ residual_x)
    target_p = p_target[:, keep] - v_target @ projection[:, keep]
    target_p -= v_target @ correction[:, keep]
    return v_target @ x_projection + (target_p / scale) @ coef


def rc_fit(calibration, target, penalty=0.0):
    """Return coefficients and imputed X; samples are (V, P, X, Y)."""
    v_c, p_c, x_c, _ = calibration
    v_u, p_u, _, y_u = target
    m = calibrated_values(v_c, p_c, x_c, v_u, p_u, penalty)
    return ols(np.column_stack((v_u, m)), y_u), m


def resample(sample, rng):
    n = len(sample[0])
    if any(a is not None and len(a) != n for a in sample):
        raise ValueError("Sample arrays must have matching rows")
    indices = rng.integers(n, size=n)
    return tuple(
        None if array is None else np.asarray(array)[indices] for array in sample
    )


def bootstrap_rc(calibration, target, rng, draws=399):
    """Percentile interval, refitting low-dimensional OLS calibration each time.

    Independent iid samples and a regular, identified, fixed-dimensional model
    are the intended setting. A failed fit raises rather than disappearing.
    Calibration Y and target X may be None. Neither enters the estimator.
    """
    if draws < 2:
        raise ValueError("At least two bootstrap draws are required")
    estimates = np.array(
        [
            rc_fit(resample(calibration, rng), resample(target, rng))[0]
            for _ in range(draws)
        ]
    )
    return np.quantile(estimates, [0.025, 0.975], axis=0)
