"""Checks that need no exact solution: round trips, derivatives, sibling agreement and identities.

These are the checks that found most of the bugs in the batch-8 corpus study (popular libraries):
two functions that should agree but do not (an air-absorption term with the opposite sign in one
of two reverberation formulas), an operation that should be undone by its inverse but is not
(a zero-time rotation that shifts an image by half a pixel), an analytic derivative compared with
finite differences, and textbook identities (Poisson's equation, unitarity, conservation).

Each function returns a `Result` (PASS or FAIL with the worst case in the message); wrap it in a
`Check("limit", label, lambda: ...)` to run it with the others. Values may be real or complex scalars
or arrays. The reference side must come from the physics, not from the code under test: a round trip
or a sibling comparison can pass when both sides share the same mistake.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable

import numpy as np

from .checks import FAIL, INCONCLUSIVE, PASS, SKIP, Result, as_numbers, exact_comparison


def _worst(got, ref, rtol: float, atol: float):
    """Largest violation of |got - ref| <= atol + rtol |ref|, as (excess, abs error, where, got there, ref there).

    `where` indexes the broadcast shape, so the values there are returned too: indexing the original
    `got` with it fails when a scalar was compared with an array.
    """
    g = as_numbers(got)  # integers as float: uint8 0 against 255 wrapped to a difference of 1 (issue #118)
    r = as_numbers(ref)
    if g.shape != r.shape:
        try:
            g, r = np.broadcast_arrays(g, r)
        except ValueError:
            raise ValueError(f"shapes differ: got {np.shape(got)}, reference {np.shape(ref)}") from None
    err = np.abs(g - r)
    tol = atol + rtol * np.abs(r)
    excess = err - tol
    exact = exact_comparison(got, ref, rtol, atol)
    if exact is not None:  # integers involved: subtract and compare exactly (2**53 + 1 against 2**53 differ by 1)
        gap, allowed = exact
        err = gap.astype(float)
        within = np.vectorize(lambda d, t: d <= t, otypes=[bool])(gap, allowed)
        excess = np.where(within, np.minimum(err - tol, 0.0), np.maximum(err - tol, np.finfo(float).tiny))
    if excess.size == 0:
        return -np.inf, 0.0, (), got, ref
    if not np.all(np.isfinite(err)):
        i = np.unravel_index(int(np.argmax(~np.isfinite(err))), err.shape)
        return np.inf, np.inf, i, (g[i] if i else got), (r[i] if i else ref)
    i = np.unravel_index(int(np.argmax(excess)), excess.shape)
    return float(excess[i]), float(err[i]), i, (g[i] if i else got), (r[i] if i else ref)


def _verdict(what: str, cases, rtol: float, atol: float) -> Result:
    """cases: iterable of (label, got, ref). PASS when every case is within tolerance."""
    worst = None
    n = compared = 0
    for label, got, ref in cases:
        n += 1
        compared += int(np.broadcast(np.asarray(got), np.asarray(ref)).size)
        excess, err, where, g, r = _worst(got, ref, rtol, atol)
        if worst is None or excess > worst[0]:
            worst = (excess, err, label, where, g, r)
    if worst is None:
        raise ValueError(f"{what}: no inputs given")
    if not compared:  # every case was an empty array: nothing was compared (issue #118)
        return Result(INCONCLUSIVE, f"{what}: {'the case holds' if n == 1 else f'the {n} cases hold'} no values, so nothing was tested")
    excess, err, label, where, g, r = worst
    at = f" at index {tuple(int(k) for k in where)}" if where else ""
    detail = f"worst case {label}{at}: |difference| = {err:.3g} (rtol {rtol:g}, atol {atol:g})"
    if excess <= 0:
        return Result(PASS, f"{what}: {n} case{'s' if n != 1 else ''} within tolerance; {detail}")
    return Result(FAIL, f"{what}: {detail}; got {g!r}, expected {r!r}")


def check_roundtrip(forward: Callable, inverse: Callable, inputs: Iterable, *, rtol: float = 1e-9, atol: float = 0.0) -> Result:
    """inverse(forward(x)) == x for every x in `inputs`.

    Catches conversions that disagree with their own inverse: a reference pixel off by half a pixel,
    a dewpoint formula that does not invert the saturation formula, a unit conversion with the wrong
    constant on one side. Both functions come from the code under test, so a PASS says only that
    they are consistent, not that either is right.
    """
    cases = []
    for x in inputs:
        # forward gets a copy: a function that changes its input in place made the reference change with it
        cases.append((repr(x) if np.ndim(x) == 0 else f"input of shape {np.shape(x)}",
                      copy.deepcopy(inverse(forward(copy.deepcopy(x)))), x))
    return _verdict("round trip inverse(forward(x)) = x", cases, rtol, atol)


def check_agree(a: Callable, b: Callable, inputs: Iterable, *, rtol: float = 1e-9, atol: float = 0.0,
                names: tuple[str, str] = ("a", "b")) -> Result:
    """Two implementations that must give the same answer do: a(*x) == b(*x) for each x in `inputs`.

    Use it for sibling code paths (a 2D and a 3D version, a fast path and a slow path, the `min` and
    `max` variants, two formulas that coincide in a limit). Each element of `inputs` is a tuple of
    arguments, or a single argument.
    """
    cases = []
    for x in inputs:
        args = x if isinstance(x, tuple) else (x,)
        # each gets its own copy, so one that changes its input in place cannot change what the other sees
        # results copied at once: two functions that return the same buffer would otherwise compare b with itself
        got_a = copy.deepcopy(a(*copy.deepcopy(args)))
        cases.append((repr(x), got_a, copy.deepcopy(b(*copy.deepcopy(args)))))
    return _verdict(f"{names[0]} agrees with {names[1]}", cases, rtol, atol)


def _default_fd_step(x: float, order: int) -> float:
    scale = max(1.0, abs(x))
    if order == 1:
        return float(np.cbrt(np.finfo(float).eps) * scale)
    if order == 2:
        return float(np.finfo(float).eps ** 0.25 * scale)
    raise ValueError("order must be 1 or 2")


def fd_derivative(f: Callable, x, *, h: float | None = None, order: int = 1):
    """Central finite-difference derivative of f at x (scalar x), with one Richardson step.

    `order` is 1 or 2 (first or second derivative). The default step is cbrt(machine epsilon) times
    max(1, |x|) for the first derivative and its square root for the second; the Richardson step
    combines h and h/2 to cancel the leading error term.
    """
    x = float(x)
    step = float(h) if h else _default_fd_step(x, order)
    if order == 1:
        d = lambda s: (np.asarray(f(x + s)) - np.asarray(f(x - s))) / (2 * s)  # noqa: E731
    elif order == 2:
        d = lambda s: (np.asarray(f(x + s)) - 2 * np.asarray(f(x)) + np.asarray(f(x - s))) / (s * s)  # noqa: E731
    else:
        raise ValueError("order must be 1 or 2")
    return (4 * d(step / 2) - d(step)) / 3


def _fd_roundoff_floor(f: Callable, x_val: float, step: float, order: int) -> float:
    """Estimated floating-point roundoff floor of `fd_derivative(f, x_val, h=step, order=order)`."""
    s = step / 2.0
    samples = [as_numbers(f(x_val + s)), as_numbers(f(x_val - s))]
    if order == 2:
        samples.append(as_numbers(f(x_val)))
    max_abs = max((float(np.max(np.abs(arr))) for arr in samples if arr.size > 0), default=0.0)
    if not np.isfinite(max_abs):
        return float(np.inf)
    eps = float(np.finfo(float).eps)
    if order == 2:
        return 4.0 * eps * max_abs / (s * s)
    return 2.0 * eps * max_abs / s


def _diagnose_derivative_mismatch(
    f: Callable, x, got, ref0, *, order: int, h: float | None, rtol: float, atol: float
) -> tuple[str, str]:
    """Repeat the finite-difference comparison at smaller steps to tell a wrong derivative from
    finite-difference limits (noise, roundoff, or a non-smooth function near `x`).

    Returns `(status, detail)` where `status` is FAIL for a steady disagreement (or non-finite
    analytic derivative) and INCONCLUSIVE when the difference varies strongly with step size, is
    dominated by floating-point roundoff, or cannot be classified cleanly.
    """
    got_arr = as_numbers(got)
    if not np.all(np.isfinite(got_arr)):
        return FAIL, "analytic derivative is non-finite"

    x_val = float(x)
    h0 = float(h) if h else _default_fd_step(x_val, order)
    steps = (h0, h0 / 2, h0 / 4, h0 / 8)
    refs = [ref0] + [fd_derivative(f, x_val, h=s, order=order) for s in steps[1:]]
    probes = [_worst(got, r, rtol, atol) for r in refs]
    excesses = [p[0] for p in probes]
    errs = [p[1] for p in probes]

    step_str = ", ".join(f"{s:.2g}" for s in steps)
    err_str = ", ".join(f"{e:.3g}" for e in errs)
    if not all(np.isfinite(e) for e in errs):
        return (
            INCONCLUSIVE,
            f"step-size check at h = [{step_str}] gave |difference| = [{err_str}]; "
            "cannot tell whether the derivative is wrong or limited by the finite difference",
        )

    min_err, max_err = min(errs), max(errs)
    if any(ex <= 0 for ex in excesses):
        return (
            INCONCLUSIVE,
            f"step-size check at h = [{step_str}] gave |difference| = [{err_str}] "
            "(agrees at smaller h); disagreement at the initial step looks limited by the finite "
            "difference (non-smooth function or step too large) rather than a wrong derivative",
        )
    if min_err > 0 and max_err >= 2.0 * min_err:
        trend = "grows" if errs[-1] > errs[0] * 1.5 else "changes"
        return (
            INCONCLUSIVE,
            f"step-size check at h = [{step_str}] gave |difference| = [{err_str}] "
            f"(difference {trend} as h shrinks); disagreement looks limited by the finite "
            "difference (noisy or non-smooth function) rather than a wrong derivative",
        )
    if min_err > 0 and max_err <= 1.25 * min_err:
        roundoff_floor = _fd_roundoff_floor(f, x_val, h0, order)
        if not np.isfinite(roundoff_floor) or max_err <= 10.0 * roundoff_floor:
            return (
                INCONCLUSIVE,
                f"step-size check at h = [{step_str}] gave |difference| = [{err_str}], "
                "but the stencil is dominated by floating-point roundoff (estimated floor "
                f"~{roundoff_floor:.2g}); try a larger h to resolve f",
            )
        return (
            FAIL,
            f"step-size check at h = [{step_str}] gave |difference| = [{err_str}] "
            "(stays steady as h shrinks); points to a wrong derivative",
        )
    return (
        INCONCLUSIVE,
        f"step-size check at h = [{step_str}] gave |difference| = [{err_str}]; "
        "cannot tell whether the derivative is wrong or limited by the finite difference",
    )


def check_derivative(f: Callable, df: Callable, points: Iterable, *, order: int = 1, h: float | None = None,
                     rtol: float = 1e-6, atol: float = 1e-10) -> Result:
    """An analytic derivative `df` agrees with a finite-difference derivative of `f` at each point.

    This is how a thermodynamic-consistency claim is settled cheaply: a reader's derivation said an
    activity-coefficient derivative dropped a term, and comparing it with finite differences of the
    activity coefficients themselves showed agreement to 1e-10, so the claim was wrong. The default
    tolerance allows for the finite-difference error; tighten it only with a well-scaled `h`.

    When the first comparison fails, every failing point is re-checked at smaller step sizes to tell
    a wrong derivative (disagreement stays steady as `h` shrinks and is resolved above roundoff, FAIL)
    from a disagreement limited by the finite difference (noisy, roundoff-limited, or non-smooth `f`,
    INCONCLUSIVE). Returns FAIL if any failing point points to a wrong derivative; only returns
    INCONCLUSIVE when none do. No extra evaluations of `f` run when the initial comparison passes.
    """
    pts = list(points)
    what = f"{'first' if order == 1 else 'second'} derivative agrees with finite differences"
    evaluated = [(p, df(p), fd_derivative(f, p, h=h, order=order)) for p in pts]
    cases = [(f"x = {p!r}", got, ref) for p, got, ref in evaluated]
    result = _verdict(what, cases, rtol, atol)
    if result.status != FAIL:
        return result

    failing = []
    for p, got, ref in evaluated:
        worst = _worst(got, ref, rtol, atol)
        if worst[0] > 0:
            failing.append((worst, p, got, ref))
    failing.sort(key=lambda item: item[0][0], reverse=True)

    first_inconclusive: tuple[str, str] | None = None
    for worst, p, got, ref in failing:
        status, note = _diagnose_derivative_mismatch(
            f, p, got, ref, order=order, h=h, rtol=rtol, atol=atol
        )
        if status == FAIL:
            _excess, err, where, g, r = worst
            at = f" at index {tuple(int(k) for k in where)}" if where else ""
            detail = (
                f"{what}: worst failing case x = {p!r}{at}: "
                f"|difference| = {err:.3g} (rtol {rtol:g}, atol {atol:g}); "
                f"got {g!r}, expected {r!r}"
            )
            return Result(FAIL, f"{detail}; {note}")
        if first_inconclusive is None:
            first_inconclusive = (f"x = {p!r}", note)

    note = first_inconclusive[1] if first_inconclusive is not None else ""
    return Result(INCONCLUSIVE, f"{result.message}; {note}")


def check_identity(cases: Iterable, *, rtol: float = 1e-9, atol: float = 0.0, what: str = "identity") -> Result:
    """Each (label, lhs, rhs) in `cases` satisfies lhs == rhs.

    For identities written from the physics: Poisson's equation (Laplacian of the potential equals
    4 pi G rho), unitarity of a lossless scattering matrix (S^H S = I), E^2 = p^2 + m^2, a limit that
    must reproduce a simpler formula. Compute the right-hand side yourself, not with the code under test.
    """
    return _verdict(what, list(cases), rtol, atol)


def laplacian_fd(f: Callable, point, *, h: float = 1e-3):
    """Cartesian Laplacian of a scalar field f(x) (x a 1D array) by second-order central differences."""
    x = np.asarray(point, dtype=float)
    f0 = f(x)
    total = 0.0
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = h
        total = total + (f(x + e) - 2 * f0 + f(x - e)) / (h * h)
    return total


def check_unitary(matrix, *, atol: float = 1e-10) -> Result:
    """A matrix (or a stack of matrices, last two axes) is unitary: M^H M = I.

    A lossless network's scattering matrix, a time-evolution operator, a rotation.
    """
    m = np.asarray(matrix)
    if m.ndim < 2 or m.shape[-1] != m.shape[-2]:  # a 2x1 matrix gave M^H M = [[1]] and passed (issue #118)
        return Result(FAIL, f"unitarity M^H M = I: the matrix has shape {m.shape}, which is not square, so it is not unitary")
    if m.dtype.kind in "biu":  # int8 [[127]] overflowed to M^H M = [[1]] and passed (Codex review 2026-11-30)
        m = m.astype(float)
    eye = np.eye(m.shape[-1])
    prod = np.einsum("...ji,...jk->...ik", m.conj(), m)
    return _verdict("unitarity M^H M = I", [("matrix", prod, np.broadcast_to(eye, prod.shape))], 0.0, atol)


def _passes(outcome, rtol: float, atol: float) -> tuple[bool | None, str]:
    """A test outcome as (passed, detail): a Result, a bool, or a (got, ref) pair compared within tolerance.
    passed is None when nothing was tested: an INCONCLUSIVE or SKIP Result, or a pair with no values."""
    if isinstance(outcome, Result):
        return (None if outcome.status in (INCONCLUSIVE, SKIP) else outcome.ok), outcome.message
    if isinstance(outcome, tuple) and len(outcome) == 2:
        if int(np.broadcast(np.asarray(outcome[0]), np.asarray(outcome[1])).size) == 0:
            return None, "no values to compare"
        excess, err, _where, _g, _r = _worst(outcome[0], outcome[1], rtol, atol)
        return excess <= 0, f"|difference| = {err:.3g}"
    return bool(outcome), ""


def vary_one(test: Callable, defaults: dict, changes: dict, *, rtol: float = 1e-9, atol: float = 0.0) -> Result:
    """Re-run a test that passes at the default parameters with one parameter changed at a time.

    `test(**params)` returns a Result, a bool, or a (got, ref) pair with the reference from the physics.
    `defaults` are the usual values (often symmetric ones: Lx = Ly, nx = ny, zero boundary data, s polarisation,
    vacuum); `changes` maps a parameter to a value, or a list of values, to try instead while the others keep
    their defaults. FAIL names each change that breaks the test.

    In the 2026-10 corpus sessions 7 of the confirmed bugs passed every check at the example values and
    appeared only when one parameter left them: a y-derivative scaled with Lx (only when Lx != Ly), a
    Neumann row that dropped the boundary value (only when g != 0), the p-polarisation path of a grating
    solver, an inertia formula right for rectangles only, a factor that cancels for low-loss media.
    """
    ok, detail = _passes(test(**defaults), rtol, atol)
    if ok is None:  # ([], []) passed "with each of 1 one-parameter changes" without comparing anything
        return Result(INCONCLUSIVE, f"nothing was tested at the defaults {defaults}" + (f": {detail}" if detail else ""))
    if not ok:
        return Result(FAIL, f"fails already at the defaults {defaults}" + (f": {detail}" if detail else ""))
    broken, untested, tried = [], [], 0
    for name, values in changes.items():
        if name not in defaults:
            raise ValueError(f"{name} is not one of the default parameters")
        for v in values if isinstance(values, (list, tuple)) else [values]:
            tried += 1
            try:
                ok, detail = _passes(test(**{**defaults, name: v}), rtol, atol)
            except Exception as exc:  # noqa: BLE001 - an exception fails that change, not the helper
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            if ok is None:
                untested.append(f"{name} = {v!r}")
            elif not ok:
                broken.append(f"{name} = {v!r}" + (f" ({detail})" if detail else ""))
    if broken:
        return Result(FAIL, f"passes at the defaults but fails when one parameter changes: {'; '.join(broken)}")
    if untested:
        return Result(INCONCLUSIVE, f"passes at the defaults, but nothing was tested with {'; '.join(untested)}")
    return Result(PASS, f"passes at the defaults and with each of {tried} one-parameter changes ({', '.join(changes)})")


_FACTORS = {"2": 2.0, "1/2": 0.5, "pi": np.pi, "1/pi": 1 / np.pi, "2 pi": 2 * np.pi, "1/(2 pi)": 1 / (2 * np.pi),
            "sqrt(2)": np.sqrt(2), "1/sqrt(2)": 1 / np.sqrt(2), "4 pi": 4 * np.pi, "1/(4 pi)": 1 / (4 * np.pi),
            "-1": -1.0, "4": 4.0, "1/4": 0.25, "3": 3.0, "1/3": 1 / 3}


def check_scale(got, ref, *, rtol: float = 1e-6, min_correlation: float = 0.999) -> Result:
    """The output has the right size, not only the right shape: got = k * ref with k = 1.

    Fits the single factor k (least squares) and the correlation of got with ref. A correlation near 1
    with k != 1 is a scale or units error (a missing 1/(2 dx), a missing time step, a factor 1/2); the
    message names a nearby simple factor (2, pi, sqrt 2, ...) or gives k to match against a grid spacing
    or a sampling rate. In the 2026-10 corpus sessions the ratio alone pointed to the bug in four
    repositories. A low correlation means the shape itself is wrong, and a plain comparison says more.
    """
    g = np.ravel(np.asarray(got, dtype=complex))
    r = np.ravel(np.asarray(ref, dtype=complex))
    if g.shape != r.shape:
        raise ValueError(f"shapes differ: got {np.shape(got)}, reference {np.shape(ref)}")
    rr = np.vdot(r, r).real
    if rr == 0:
        raise ValueError("the reference is zero everywhere, so no scale can be fitted")
    k = np.vdot(r, g) / rr
    gg = np.vdot(g, g).real
    corr = abs(np.vdot(r, g)) / np.sqrt(rr * gg) if gg > 0 else 0.0
    kshow = f"{k.real:.6g}" if abs(k.imag) <= 1e-12 * abs(k) else f"{k:.6g}"
    if corr < min_correlation:
        return Result(FAIL, f"output and reference differ in shape, not only in scale (correlation {corr:.4f},"
                            f" best factor {kshow}); compare them directly")
    if abs(k - 1) <= rtol:
        return Result(PASS, f"output = {kshow} x reference (correlation {corr:.6f})")
    near = [n for n, v in _FACTORS.items() if abs(k - v) <= 1e-3 * abs(v)]
    hint = f", which is {near[0]}" if near else ""
    return Result(FAIL, f"output = {kshow} x reference{hint} (correlation {corr:.6f}): the shape is right but the scale"
                        " is not; look for a missing factor (grid spacing, time step, sampling rate, 2, pi) or a units slip")


def check_vec_convention(superop, f: Callable, x, *, expected: str | None = None, atol: float = 1e-10) -> Result:
    """Which vectorisation a superoperator follows: superop @ vec(X) == vec(f(X)), with vec in C (row-major)
    or F (column-major) order.

    Kronecker constructions of Liouvillians and other superoperators depend on the convention
    (vec(A X B) = (B^T kron A) vec(X) holds for column stacking); code that builds S for one and reshapes
    with the other gives a wrong but well-formed answer (corpus repo L204). With `expected` ('C' or 'F'),
    FAIL unless S follows it; without, PASS when S follows either, and say which.
    """
    S = np.asarray(superop)
    X = np.asarray(x)
    want = np.asarray(f(X))
    match = [o for o in ("C", "F") if np.allclose(S @ X.ravel(order=o), want.ravel(order=o), atol=atol, rtol=0)]
    if not match:
        return Result(FAIL, "the superoperator matches f(X) in neither C (row-major) nor F (column-major) vectorisation")
    which = " and ".join(match)
    if expected is not None and expected.upper() not in match:
        return Result(FAIL, f"the superoperator follows {which}-order vectorisation, not the expected {expected.upper()}")
    return Result(PASS, f"the superoperator follows {which}-order vectorisation (row-major is C, column-major is F)")
