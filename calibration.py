"""Regression calibration with independent labeled and target samples."""

import numpy as np


class IdentificationError(ValueError):
    """The requested unregularized regression has no unique coefficient."""


def ols(design, outcome):
    design = np.asarray(design, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    if design.ndim != 2 or len(outcome) != len(design):
        raise ValueError("Incompatible regression arrays")
    if not np.isfinite(design).all() or not np.isfinite(outcome).all():
        raise ValueError("Regression arrays must be finite")
    coef, _, rank, _ = np.linalg.lstsq(design, outcome, rcond=None)
    if rank < design.shape[1]:
        raise IdentificationError("Regressor matrix is rank deficient")
    return coef


def hc1(design, outcome):
    """OLS coefficients and heteroskedasticity-robust standard errors."""
    design = np.asarray(design, dtype=float)
    outcome = np.asarray(outcome, dtype=float)
    if outcome.ndim != 1:
        raise ValueError("HC1 requires a single outcome vector")
    coef = ols(design, outcome)
    n, p = design.shape
    if n <= p:
        raise IdentificationError("No residual degrees of freedom")
    residual = outcome - design @ coef
    # Form the influence matrix directly. Inverting X'X squares the
    # condition number and can turn a positive variance into a negative one.
    q, r = np.linalg.qr(design)
    influence = np.linalg.solve(r, q.T * residual)
    return coef, np.sqrt(n / (n - p)) * np.linalg.norm(influence, axis=1)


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
    projection = ols(v_cal, p_cal)
    x_projection = ols(v_cal, x_cal)
    residual_p = p_cal - v_cal @ projection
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
    n, p = standardized.shape
    if p <= n:
        coef = np.linalg.solve(
            standardized.T @ standardized + n * penalty * np.eye(p),
            standardized.T @ residual_x,
        )
    else:
        coef = standardized.T @ np.linalg.solve(
            standardized @ standardized.T + n * penalty * np.eye(n), residual_x
        )
    target_p = p_target[:, keep] - v_target @ projection[:, keep]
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
    return tuple(None if array is None else array[indices] for array in sample)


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
