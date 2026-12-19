"""Observed order of accuracy from errors at several resolutions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any, NamedTuple

import numpy as np

from .checks import EXACT, FAIL, INCONCLUSIVE, PASS, OrderResult, Result


def check_time_grid(t, t0: float, t_end: float, rtol: float | None = None) -> Result:
    """Check increasing output times before comparing solutions at t_end.

    Allow round-off at either boundary relative to the larger absolute
    endpoint. The default relative tolerance grows with the number of
    steps to allow accumulated round-off from repeated addition:
    four times the number of samples times machine epsilon. An explicit
    rtol replaces this default. The initial condition may be omitted.
    """
    if not (math.isfinite(t0) and math.isfinite(t_end) and t0 < t_end):
        raise ValueError("expected finite endpoints with t0 < t_end")
    times = np.asarray(t, dtype=float)
    if times.ndim != 1 or not times.size:
        return Result(FAIL, "expected a nonempty one-dimensional time grid")
    if rtol is None:
        rtol = 4 * times.size * np.finfo(float).eps
    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and non-negative")
    tol = rtol * max(abs(t0), abs(t_end))
    for i, time in enumerate(times):
        if not math.isfinite(time):
            return Result(FAIL, f"t[{i}] is not finite: {time}")
        if t0 - time > tol:
            return Result(FAIL, f"t[{i}] precedes t0 by {t0 - time:.6g}")
        if time - t_end > tol:
            return Result(FAIL, f"t[{i}] overshoots t_end by {time - t_end:.6g}")
        if i and time <= times[i - 1]:
            return Result(FAIL, f"times do not increase at t[{i}]: step {time - times[i - 1]:.6g}")
    gap = t_end - times[-1]
    if gap > tol:
        return Result(FAIL, f"last time falls short of t_end by {gap:.6g}")
    return Result(PASS, f"times increase within bounds and reach t_end within {tol:.6g}")


class BrownianPaths(NamedTuple):
    """Coarse and fine Brownian increments for one step count in a strong-order study."""

    coarse: np.ndarray
    fine: np.ndarray


def brownian_paths(
    ns: Sequence[int],
    t_end: float = 1.0,
    paths: int = 1000,
    ref_factor: int = 16,
    *,
    dim: int | None = None,
    rng: np.random.Generator | int | np.random.SeedSequence | None = None,
) -> list[BrownianPaths]:
    """Draw independent Brownian paths for each step count in `ns` on a fine grid and sum onto the coarse grid.

    Returns one ``BrownianPaths(coarse, fine)`` tuple per ``n`` in ``ns``:
    - ``coarse`` has shape ``(paths, n)`` (or ``(paths, n, dim)`` when ``dim`` is set), with step variance ``t_end / n``.
    - ``fine`` has shape ``(paths, n * ref_factor)`` (or ``(paths, n * ref_factor, dim)``), with step variance
      ``t_end / (n * ref_factor)``, and sums blockwise onto ``coarse`` so scheme and reference share the same path.

    Each entry in ``ns`` draws fresh increments from ``rng`` (a NumPy ``Generator``, integer seed, or ``None``),
    satisfying ``check_order_mc``'s independence assumption across step sizes.
    """
    t_end_f = float(t_end)
    if not (math.isfinite(t_end_f) and t_end_f > 0.0):
        raise ValueError(f"t_end must be positive and finite, got {t_end!r}")
    if isinstance(paths, bool) or not isinstance(paths, (int, np.integer)) or int(paths) < 1:
        raise ValueError(f"paths must be a positive integer, got {paths!r}")
    if isinstance(ref_factor, bool) or not isinstance(ref_factor, (int, np.integer)) or int(ref_factor) < 1:
        raise ValueError(f"ref_factor must be a positive integer, got {ref_factor!r}")
    if dim is not None and (isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or int(dim) < 1):
        raise ValueError(f"dim must be a positive integer or None, got {dim!r}")

    n_paths = int(paths)
    factor = int(ref_factor)
    n_dim = None if dim is None else int(dim)
    gen = np.random.default_rng(rng)

    result: list[BrownianPaths] = []
    for n in ns:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
            raise ValueError(f"each step count n must be a positive integer, got {n!r}")
        n_steps = int(n)
        n_fine = n_steps * factor
        h_fine = t_end_f / n_fine
        fine_shape = (n_paths, n_fine) if n_dim is None else (n_paths, n_fine, n_dim)
        dw_fine = gen.standard_normal(fine_shape) * math.sqrt(h_fine)
        coarse_shape = (n_paths, n_steps, factor) if n_dim is None else (n_paths, n_steps, factor, n_dim)
        dw_coarse = dw_fine.reshape(coarse_shape).sum(axis=2)
        result.append(BrownianPaths(coarse=dw_coarse, fine=dw_fine))
    return result


def pairwise_orders(hs, errors) -> np.ndarray:
    """p_i = log(e_i / e_{i+1}) / log(h_i / h_{i+1}) for consecutive resolutions."""
    hs = np.asarray(hs, dtype=float)
    errs = np.asarray(errors, dtype=float)
    return np.log(errs[:-1] / errs[1:]) / np.log(hs[:-1] / hs[1:])


def fit_order(hs, errors) -> float:
    """Least-squares slope of log(error) against log(h)."""
    return float(np.polyfit(np.log(hs), np.log(errors), 1)[0])


def fit_order_error(hs, errors) -> tuple[float, float]:
    """(order, standard error): the least-squares slope of log(error) against log(h) and its standard error
    from the scatter about the line (needs at least three points; two give an error of nan). A fitted 3.9 with
    standard error 0.05 supports order 4; 3.9 with 0.6 supports nothing yet."""
    x, y = np.log(np.asarray(hs, float)), np.log(np.asarray(errors, float))
    if x.size < 3:
        return fit_order(hs, errors), float("nan")
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    se = float(np.sqrt(np.sum(resid ** 2) / (x.size - 2) / np.sum((x - x.mean()) ** 2)))
    return float(slope), se


def gci(f_fine: float, f_medium: float, f_coarse: float, r: float, *, safety: float = 1.25) -> dict:
    """Grid convergence index of three solutions on grids refined by the constant ratio r (Roache 1994;
    Celik et al., J. Fluids Eng. 130, 078001, 2008): the observed order p = ln(e32/e21) / ln r, the Richardson
    extrapolate, and GCI_fine = safety |e21 / f_fine| / (r^p - 1), a relative error band on the fine solution.
    Oscillatory convergence (e21 and e32 of opposite sign) is reported, and then p is nan. So is the case where
    the change between grids does not shrink on refinement (`not_converging`): the formula would give p <= 0 and
    a negative or huge error band, which means nothing."""
    e21, e32 = f_medium - f_fine, f_coarse - f_medium
    if e21 == 0 or e32 == 0 or e21 * e32 < 0:
        return {"order": float("nan"), "extrapolated": float("nan"), "gci_fine": float("nan"),
                "oscillatory": e21 * e32 < 0, "converged": e21 == 0, "not_converging": False}
    ratio = abs(e32 / e21)
    if ratio <= 1 or np.isclose(ratio, 1.0):
        return {"order": float("nan"), "extrapolated": float("nan"), "gci_fine": float("nan"),
                "oscillatory": False, "converged": False, "not_converging": True}
    p = np.log(ratio) / np.log(r)
    ext = f_fine + (f_fine - f_medium) / (r ** p - 1)
    g = safety * abs(e21 / f_fine) / (r ** p - 1) if f_fine != 0 else float("nan")
    return {"order": float(p), "extrapolated": float(ext), "gci_fine": float(g), "oscillatory": False, "converged": False,
            "not_converging": False}


def effective_floor(floor: float, scale: float, rel: float = 1e-13) -> float:
    """Round-off grows with the size of the solution, so the noise floor does too.

    For a solution smaller than 1 the floor shrinks in proportion. Otherwise it
    is the larger of the absolute `floor` (right for solutions of size up to about 10) and `rel` times the solution's size (about 500 machine
    epsilons, room for round-off accumulated over a few hundred steps). A
    non-finite scale (a diverged run) leaves the floor unchanged so that the
    non-finite error is still reported.
    """
    scale = abs(float(scale))
    if not np.isfinite(scale) or scale == 0:
        return floor
    if scale < 1:
        # round-off is relative: a solution of size 1e-21 has round-off near 1e-37, not 1e-12, so an absolute
        # floor would call any error on it EXACT (seen with an energy in SI units)
        return floor * scale
    return max(floor, rel * scale)


def _check_band(tol_low, tol_high) -> None:
    """A NaN band edge made every comparison with it False, so an order-1 fit passed a claim of 4. Infinity is
    allowed: it removes that side of the band on purpose."""
    for name, v in (("tol_low", tol_low), ("tol_high", tol_high)):
        if not float(v) >= 0:
            raise ValueError(f"{name} must be a number, not negative and not NaN, not {v}")


def _error_sizes(errors) -> np.ndarray:
    """|error| as floats. Complex errors keep their magnitude: casting to float dropped the imaginary part (with
    only a ComplexWarning), so errors 1j, 2j became 0, 0 and were called EXACT."""
    e = np.asarray(errors)
    if np.iscomplexobj(e):
        return np.abs(e).astype(float)
    return np.abs(np.asarray(e, dtype=float))


def _order_inputs(hs, errors, expected: float) -> tuple[np.ndarray, np.ndarray] | OrderResult:
    """Validate paired measurements before sorting them from coarse to fine."""
    hs = np.asarray(hs, dtype=float)
    errs = _error_sizes(errors)
    if hs.ndim != 1 or errs.ndim != 1:
        return OrderResult(INCONCLUSIVE, "step sizes and errors must be one-dimensional", expected=expected)
    if hs.shape != errs.shape:
        return OrderResult(INCONCLUSIVE, f"{hs.size} step sizes but {errs.size} errors; they must match",
                           expected=expected, hs=tuple(hs), errors=tuple(errs))
    if hs.size == 0:
        return OrderResult(INCONCLUSIVE, "no step sizes or errors were measured", expected=expected)
    order = np.argsort(-hs)
    return hs[order], errs[order]


def check_exact(hs, errors, *, floor: float = 1e-12, scale: float = 1.0) -> OrderResult:
    """Require the error to be at round-off level at every resolution.

    For a manufactured solution that lies inside the scheme's discrete solution
    space (a "patch test": for example, polynomials a finite-difference stencil
    differentiates exactly), a correct code reproduces it to round-off whatever
    the step sizes. Order of convergence cannot see an error that is as small
    as the scheme's own truncation error and shrinks at the same rate; this
    can, because the expected error is zero rather than small.

    EXACT  every error is at most `floor` in size
    FAIL   some error is larger, or non-finite
    INCONCLUSIVE  no paired measurements are available

    `scale` is the size of the solution; see `effective_floor`.
    """
    measurements = _order_inputs(hs, errors, float("inf"))
    if isinstance(measurements, OrderResult):
        return measurements
    hs, errs = measurements
    floor = effective_floor(floor, scale)
    base: dict[str, Any] = dict(expected=float("inf"), hs=tuple(hs), errors=tuple(errs),
                acceptance=f"every error at most {floor:.2g} (round-off)")
    if not np.all(np.isfinite(errs)):
        return OrderResult(FAIL, "non-finite error: the solution diverged or produced NaN", **base)
    worst = float(errs.max())
    if worst <= floor:
        return OrderResult(EXACT, f"reproduced to round-off (largest error {worst:.2g}), as designed", **base)
    msg = f"expected an exact solution to round-off, but the error reaches {worst:.3g}"
    measurable = errs > floor
    fitted = float("nan")
    if measurable.sum() >= 3 and len(np.unique(hs[measurable])) >= 2:
        fitted = fit_order(hs[measurable], errs[measurable])
        msg += f" and shrinks at about order {fitted:.2f}"
    return OrderResult(FAIL, msg, fitted=fitted, **base)


def _growth_hint(h, e) -> str:
    """A note when the error grows steadily as the step shrinks, as error ~ h^-q.

    Seen twice in the 2026-12 SciML round: a Laplacian evaluated in float32 (round-off amplified by 1/h^2, the
    test's fault) and an FC-Legendre derivative with a fixed slope mismatch at the boundary (error ~ 1/h, a real
    limit of the method)."""
    rising = np.diff(e) > 0
    k = len(rising)
    while k and rising[k - 1]:
        k -= 1
    h, e = np.asarray(h)[k:], np.asarray(e)[k:]  # the trailing run over which the error rises
    if len(e) < 3:
        return ""
    q = -fit_order_error(h, e)[0]
    if q < 0.3:
        return ""
    return (f"; over the finest {len(e)} resolutions the error grows as the step shrinks, roughly like h^-{q:.1f}: round-off amplified by the step (single"
            " precision, or a difference quotient of noisy data) grows like h^-k for a k-th derivative, while a fixed"
            " defect such as a kink, a jump or a boundary value that does not converge gives about h^-1")


def check_order(
    hs,
    errors,
    expected: float,
    *,
    tol_low: float = 0.3,
    tol_high: float = 1.0,
    floor: float = 1e-12,
    fit_points: int = 4,
    scale: float = 1.0,
    tol: float | None = None,
    atol: float | None = None,
) -> OrderResult:
    """Compare the observed order of convergence with the order the code claims.

    PASS      fitted order lies in [expected - tol_low, expected + tol_high]
    EXACT     every error is below `floor`, so the order cannot be measured
    FAIL      order too low or too high, error plateau, or non-finite error
    INCONCLUSIVE  fewer than two distinct step sizes are available for the fit

    Errors may be signed (computed minus exact): their sizes are used, so a large negative error is not
    taken for round-off.

    `floor` is the error level below which round-off dominates, for a solution
    of size about 1. Pass `scale` (the size of the solution, for example the
    largest absolute value of the exact answer) and the floor grows with it.

    `tol` sets tol_low and tol_high to the same value (a common way to write it; without the alias an
    adapter that wrote `tol=` failed with a TypeError after its whole run).

    `atol` adds an accuracy requirement on the finest resolution. It is reported separately: when the order
    is as claimed and only `atol` is missed, the message says so, because that is a question of how fine the
    grid must be, not a convergence bug (batch 7 had an adapter whose absolute tolerance failed while the
    observed order was exactly as claimed).
    """
    if tol is not None:
        tol_low = tol_high = float(tol)
    # a NaN expected order passed and a NaN floor gave EXACT, since every comparison with NaN is False (issue #119)
    if not (math.isfinite(float(expected)) and float(expected) > 0):
        raise ValueError(f"expected must be a positive, finite order, not {expected}")
    if not (math.isfinite(float(floor)) and float(floor) >= 0):
        raise ValueError(f"floor must be finite and not negative, not {floor}")
    _check_band(tol_low, tol_high)
    measurements = _order_inputs(hs, errors, float(expected))
    if isinstance(measurements, OrderResult):
        return measurements
    hs, errs = measurements
    floor = effective_floor(floor, scale)
    base: dict[str, Any] = dict(expected=float(expected), hs=tuple(hs), errors=tuple(errs),
                acceptance=f"fitted order within [{expected - tol_low:g}, {expected + tol_high:g}] on errors above {floor:.2g}")

    if not np.all(np.isfinite(hs) & (hs > 0)):
        return OrderResult(INCONCLUSIVE, "step sizes must be positive and finite; check how h is computed", **base)
    if len(np.unique(hs)) < 2:
        return OrderResult(INCONCLUSIVE, "all step sizes are the same, so no order can be measured; use at least two"
                           " different resolutions", **base)

    if not np.all(np.isfinite(errs)):
        return OrderResult(FAIL, "non-finite error: the solution diverged or produced NaN", **base)

    measurable = errs > floor
    if not measurable.any():
        if atol is not None:
            base["acceptance"] += f", and finest error at most {atol:g}"
            if errs[-1] > atol:
                # the floor decides whether a slope can be measured; atol is the caller's accuracy requirement
                return OrderResult(FAIL, f"error below the noise floor {floor:g} at every resolution, but the finest"
                                         f" error {errs[-1]:.3g} is above the absolute tolerance {atol:g}", **base)
        return OrderResult(EXACT, f"error below {floor:g} at every resolution; order not measurable (if the reference"
                                  " values were computed by the code under test, this shows nothing)", **base)

    h_m, e_m = hs[measurable], errs[measurable]
    if len(e_m) < 2:
        return OrderResult(INCONCLUSIVE, f"fewer than 2 resolutions above the noise floor ({floor:.2g}); the errors are"
                           f" near round-off already (largest {errs.max():.2g}), so use coarser resolutions", **base)

    # "No decrease" is a drop below 1.2 for halved steps (a local order of log2 1.2 = 0.26). With a smaller
    # refinement ratio even a correct code drops less, so the same local order sets the limit there. For a claimed
    # order below 0.52 the limit is half the claim: exact h^0.25 errors drop by 1.19 and were called a plateau.
    if e_m[-2] / e_m[-1] < min(1.2, (h_m[-2] / h_m[-1]) ** min(np.log2(1.2), expected / 2)):
        msg = f"error does not decrease with resolution (about {e_m[-1]:.3g} at the finest level)"
        if e_m[0] < 1e3 * floor:
            msg += ("; even the coarsest error is within a factor 1000 of the noise floor, so round-off may already"
                    " dominate: use coarser resolutions")
        if len(e_m) >= 3 and e_m.max() / e_m.min() < 1.1:
            # seen in a real MD code: one pair crossing an unshifted cutoff adds V(rc) to the energy, whatever dt is
            msg += ("; the error is the same at every resolution, which points to something independent of the step"
                    " (a jump in the model such as a potential cutoff crossing, a wrong constant, a missing term in"
                    " the equations (for example a gyroscopic or a source term), or a reference for a different"
                    " problem) rather than to the integrator")
        growth = _growth_hint(h_m, e_m)
        if growth:
            msg += growth
        msg += (". If the reference is approximate, its error may be the plateau;"
                " compare successive resolutions instead (the difference between the runs with N and 2N steps)")
        return OrderResult(FAIL, msg, fitted=0.0, **base)

    # errors within a factor 100 of the floor are partly round-off and pull the fitted order down; leave them out
    # of the fit when at least two cleaner points remain
    clean = e_m > 100 * floor
    near_floor = int(np.count_nonzero(~clean))
    if near_floor and np.count_nonzero(clean) >= 2:
        h_m, e_m = h_m[clean], e_m[clean]
    else:
        near_floor = 0
    h_f, e_f = h_m[-fit_points:], e_m[-fit_points:]
    distinct = len(np.unique(h_f))
    if distinct < 2:
        return OrderResult(INCONCLUSIVE, "the fit needs at least two distinct step sizes above the noise floor;"
                           " use different resolutions or increase fit_points", **base)
    p, se = fit_order_error(h_f, e_f)
    if p < expected - tol_low:
        msg = f"observed order {p:.2f} is below the expected {expected:g}"
        pairs = pairwise_orders(h_f, e_f)
        if len(pairs) >= 2 and np.all(np.diff(pairs) > 0) and pairs[-1] >= expected - tol_low:
            msg += (f"; the pairwise orders ({', '.join(f'{q:.2f}' for q in pairs)}) are still rising and the last one"
                    " reaches it, so the steps may be too coarse (pre-asymptotic): repeat with finer steps before"
                    " calling this a bug")
        status = FAIL
        if expected >= 3 and abs(p - 1) < 0.3:
            # neuraloperator FourierDiff (2026-12): a spectral derivative sampled on linspace(0, L, n), endpoint
            # included, while the code assumes x_j = j L / n, converged at exactly first order. Not for claims
            # below 3, where order 1 is the usual sign of a code bug and the note would only add length.
            msg += ("; order near 1 for a high-order method comes from a code bug or from the test setup: check that"
                    " the grid matches the code's convention (endpoint included or not, x_j = j*L/n, L = n*dx) and that"
                    " no boundary or initial value is only first order")
        if np.any(np.diff(e_f) >= 0):
            msg += ("; the errors are not monotone over the fitted resolutions, which happens when the leading error"
                    " term changes sign or round-off is reached: try another test problem before calling this a bug")
    elif p > expected + tol_high:
        msg = f"observed order {p:.2f} is above the expected {expected:g}; check the expected order"
        status = FAIL
    else:
        msg = f"observed order {p:.2f} (expected {expected:g})"
        status = PASS
        # a PASS is only as strong as the data behind it: say when it is thin
        if distinct < len(h_f):
            msg += (f"; the fit used {len(h_f)} points but only {distinct} distinct step sizes (repeated step sizes"
                    " are not independent evidence)")
        if distinct <= 2:
            msg += ("; with two step sizes the line passes through both points, so nothing checks that the error"
                    " follows a power law: add a third resolution")
        elif np.isfinite(se) and se > min(tol_low, tol_high):
            msg += (f"; the standard error of the fitted order ({se:.2f}) is larger than the tolerance, so the data"
                    " barely constrain it: add resolutions")
    if near_floor:
        msg += (f"; {near_floor} finest resolution(s) within a factor 100 of the noise floor ({floor:.2g}) were left"
                " out of the fit as round-off")
    if atol is not None:
        base["acceptance"] += f", and finest error at most {atol:g}"
        finest = float(errs[-1])
        if finest > atol:
            if status == PASS:
                msg = (f"observed order {p:.2f} is as claimed ({expected:g}), but the finest error {finest:.3g} is above"
                       f" the absolute tolerance {atol:g}: only the accuracy requirement fails, not the convergence")
                if atol > 0 and p > 0:
                    msg += f"; at this order it needs about {(finest / atol) ** (1 / p):.2g} times smaller steps"
            else:
                msg += f"; the finest error {finest:.3g} is also above the absolute tolerance {atol:g}"
            status = FAIL
    return OrderResult(status, msg, fitted=p, fitted_se=se, **base)


def check_order_mc(hs, errors, stderr, expected: float, *, tol_low: float = 0.3, tol_high: float = 1.0,
                   tol: float | None = None, level: float = 0.99) -> OrderResult:
    """The order verdict for errors estimated by Monte Carlo, each with a standard error (strong order of an
    SDE scheme, a sampled error norm).

    Fits log(error) against log(h) by weighted least squares, with the standard error of each log(error) from
    the delta method, se/error. The slope's standard error is the larger of the one the supplied standard errors
    give and the one the scatter about the line gives (so errors that do not lie on a line are not hidden by
    small error bars). With the two-sided `level` confidence interval of the slope:

    PASS          the interval lies inside [expected - tol_low, expected + tol_high]
    FAIL          the interval lies wholly outside it
    INCONCLUSIVE  the interval overlaps the edge of the band: the error bars are too wide to tell, or the
                  input is unusable (fewer than three step sizes, non-positive errors or standard errors)

    Measured on synthetic data (2026-11-27; tests/test_order_mc.py repeats smaller runs), 20000 runs each, step
    sizes halving, Gaussian noise of 10% on each error with that standard error supplied, claim 1, default band:
    true order 1, 4 step sizes: no FAIL (1662 INCONCLUSIVE); true order 0.7, on the band's edge: 48 FAIL (0.24%,
    below the 0.5% the 99% interval allows); true order 0.5, 4 step sizes: 58% FAIL, the rest INCONCLUSIVE,
    no PASS; the same with 6 step sizes: 99.3% FAIL. These rates hold for this noise model, not in general.

    The errors at different step sizes are taken as independent, so draw new Brownian paths for every step size;
    within one path the scheme and the exact solution share the increments (issue #120). Measured on geometric
    Brownian motion with that design (scripts/order_mc_rates.py, 1000 seeds, mu = 0.5, sigma = 0.8, T = 1,
    N = 8 to 256 steps, 4000 paths each): Euler-Maruyama claimed 0.5 and Milstein claimed 1.0 gave PASS in 1000 of
    1000 runs, no FAIL and no INCONCLUSIVE, and the 99% interval missed the slope of a 2 000 000-path run in 6 and 8
    runs (10 expected). Reusing one set of fine paths for every step size makes the errors correlated, which this
    fit does not model: on this problem the interval still covered (5 and 0 misses), but in a constructed model
    from an outside review it missed the true slope in 1484 of 5000 runs (34 of 5000 with independent paths), so
    that design is not supported."""
    if tol is not None:
        tol_low = tol_high = tol
    if not 0.5 < level < 1:
        raise ValueError(f"level must be between 0.5 and 1, not {level}")
    _check_band(tol_low, tol_high)
    h = np.asarray(hs, dtype=float).ravel()
    e = np.asarray(errors, dtype=float).ravel()
    s = np.asarray(stderr, dtype=float).ravel()
    base: dict[str, Any] = dict(expected=expected, hs=tuple(h.tolist()), errors=tuple(e.tolist()))
    band = f"[{expected - tol_low:g}, {expected + tol_high:g}]"
    accept = f"the {level:.0%} confidence interval of the fitted order within {band}"
    if not (h.size == e.size == s.size):
        return OrderResult(INCONCLUSIVE, f"{h.size} step sizes, {e.size} errors and {s.size} standard errors: these"
                                         " must pair up", acceptance=accept, **base)
    if not (np.all(np.isfinite(h)) and np.all(np.isfinite(e)) and np.all(np.isfinite(s))):
        return OrderResult(FAIL, "a step size, error or standard error is NaN or inf", acceptance=accept, **base)
    if np.any(h <= 0) or np.any(e <= 0) or np.any(s <= 0):
        return OrderResult(INCONCLUSIVE, "step sizes, errors and standard errors must all be positive",
                           acceptance=accept, **base)
    if np.unique(h).size < 3:
        return OrderResult(INCONCLUSIVE, "fewer than three distinct step sizes: a slope and its uncertainty cannot"
                                         " both be estimated", acceptance=accept, **base)
    x, y, w = np.log(h), np.log(e), (e / s) ** 2  # weight 1 / var(log e)
    xm = float((w * x).sum() / w.sum())
    sxx = float((w * (x - xm) ** 2).sum())
    p = float((w * (x - xm) * (y - (w * y).sum() / w.sum())).sum() / sxx)
    resid = y - ((w * y).sum() / w.sum() + p * (x - xm))
    chi2_dof = float((w * resid**2).sum() / (x.size - 2))
    se = float(np.sqrt(max(1.0, chi2_dof) / sxx))
    z = NormalDist().inv_cdf(0.5 + level / 2)
    lo, hi = p - z * se, p + z * se
    a, b = expected - tol_low, expected + tol_high
    scatter = f"; the scatter about the line is {np.sqrt(chi2_dof):.2g} times the error bars" if chi2_dof > 1 else ""
    msg = f"fitted order {p:.3g} +- {se:.2g}, {level:.0%} interval [{lo:.3g}, {hi:.3g}] (expected {expected:g}, band {band}){scatter}"
    if a <= lo and hi <= b:
        status = PASS
    elif hi < a or lo > b:
        status = FAIL
    else:
        status = INCONCLUSIVE
        msg += "; the interval overlaps the edge of the band, so more samples or more step sizes are needed"
    return OrderResult(status, msg, fitted=p, fitted_se=se, acceptance=accept, **base)
