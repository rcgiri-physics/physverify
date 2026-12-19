"""Claims about equilibria and iterations: is a stated fixed point one, is its stated stability right, and does a
root-finder converge at its claimed order.

Rules from any dynamics or numerical-analysis text (e.g. Strogatz, Nonlinear Dynamics and Chaos, ch. 6; Atkinson,
An Introduction to Numerical Analysis, sec. 2.2): x* is an equilibrium of x' = f(x) when f(x*) = 0, it is
asymptotically stable when every eigenvalue of the Jacobian at x* has a negative real part and unstable when one has
a positive real part; an iteration of order q has e_{k+1} ~ C e_k^q, so the computational order
ln(e_{k+1}/e_k) / ln(e_k/e_{k-1}) tends to q (Weerakoon and Fernando 2000, Appl. Math. Lett. 13, 87).
"""

from __future__ import annotations

import numpy as np

from .checks import FAIL, INCONCLUSIVE, PASS, Result


def jacobian_fd(f, x, *, rel_step: float = 1e-6):
    """Jacobian of f at x by central differences."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    f0 = np.atleast_1d(np.asarray(f(x), dtype=float))
    J = np.empty((len(f0), len(x)))
    for j in range(len(x)):
        d = rel_step * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += d
        xm[j] -= d
        J[:, j] = (np.atleast_1d(f(xp)) - np.atleast_1d(f(xm))) / (2 * d)
    return J


STABLE, UNSTABLE = "stable", "unstable"


def check_equilibrium(f, x, *, stable: str | bool | None = None, scale=None, rtol: float = 1e-8,
                      margin: float = 1e-6, label: str = "") -> Result:
    """PASS when f(x) = 0 within `rtol` times `scale`, and, if `stable` is given, the Jacobian eigenvalues agree.

    `f(x)` is the right-hand side of x' = f(x) with the parameters fixed. `scale` is the size of the terms that should
    cancel (default: the largest |f| at x perturbed by 1% of each component, which is the size of the rates near x).
    `stable=True` or "stable" claims asymptotic stability, `False` or "unstable" claims instability. An eigenvalue
    with |Re| below `margin` times the largest |eigenvalue| makes the linear test INCONCLUSIVE (a centre, for example).
    """
    name = f"{label}: " if label else ""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    fx = np.atleast_1d(np.asarray(f(x), dtype=float))
    if not np.all(np.isfinite(fx)):
        return Result(FAIL, f"{name}f(x*) is not finite: {fx}")
    J = jacobian_fd(f, x)
    if scale is None:
        scale = max(float(np.max(np.abs(J))) * max(1.0, float(np.max(np.abs(x)))), 1e-300)
    res = float(np.max(np.abs(fx)))
    if res > rtol * scale:
        k = int(np.argmax(np.abs(fx)))
        return Result(FAIL, f"{name}not an equilibrium: f(x*) component {k} is {fx[k]:.6g} "
                            f"(rates near x* are of size {scale:.3g}); x* = {x}")
    msg = f"{name}f(x*) = 0 to {res:.2g} (rates of size {scale:.3g})"
    if stable is None:
        return Result(PASS, msg)
    claim = STABLE if stable in (True, STABLE) else UNSTABLE
    ev = np.linalg.eigvals(J)
    top = float(np.max(ev.real))
    big = float(np.max(np.abs(ev))) or 1.0
    evs = ", ".join(f"{e.real:.4g}{e.imag:+.4g}i" if abs(e.imag) > 1e-12 * big else f"{e.real:.4g}" for e in ev)
    if abs(top) <= margin * big:
        return Result(INCONCLUSIVE, f"{msg}; largest real part of the Jacobian eigenvalues ({evs}) is 0 within "
                                    f"round-off, so linearisation cannot decide stability (claimed {claim})")
    got = STABLE if top < 0 else UNSTABLE
    status = PASS if got == claim else FAIL
    return Result(status, f"{msg}; Jacobian eigenvalues {evs}: {got} (claimed {claim})")


def computational_order(iterates, root=None) -> list:
    """Computational order of convergence ln(e_{k+1}/e_k)/ln(e_k/e_{k-1}) for each k it can be formed.

    With `root` the errors are |x_k - root|; without it they are |x_{k+1} - x_k| (approximated order, ACOC).
    Iterates are scalars or vectors (max norm).
    """
    x = np.asarray(iterates, dtype=float)
    x = x.reshape(len(x), -1)
    if root is None:
        e = np.max(np.abs(np.diff(x, axis=0)), axis=1)
    else:
        e = np.max(np.abs(x - np.asarray(root, dtype=float).reshape(1, -1)), axis=1)
    out = []
    for k in range(1, len(e) - 1):
        if e[k + 1] > 0 and e[k] > 0 and e[k - 1] > 0 and e[k] != e[k - 1]:
            out.append(float(np.log(e[k + 1] / e[k]) / np.log(e[k] / e[k - 1])))
    return out


def check_root_order(iterates, *, expected: float, root=None, tol: float = 0.25, floor: float = 1e-13,
                     label: str = "") -> Result:
    """PASS when the computational order of the iterates reaches `expected` (within `tol`) before round-off.

    Iterates whose error is below `floor` times the size of the root are dropped, since round-off sets the last
    ratios. Give at least four iterates in the convergent range; `root=None` uses differences of iterates.
    """
    name = f"{label}: " if label else ""
    x = np.asarray(iterates, dtype=float)
    x = x.reshape(len(x), -1)
    size = max(1.0, float(np.max(np.abs(x[-1]))))
    if root is None:
        e = np.r_[np.max(np.abs(np.diff(x, axis=0)), axis=1), 0.0]
    else:
        e = np.max(np.abs(x - np.asarray(root, dtype=float).reshape(1, -1)), axis=1)
    keep = x[e > floor * size]
    qs = computational_order(keep, root)
    if not qs:
        return Result(INCONCLUSIVE, f"{name}too few iterates above round-off ({len(keep)}) to measure the order")
    q = qs[-1]
    detail = ", ".join(f"{v:.3g}" for v in qs[-5:])
    if q >= expected - tol:
        return Result(PASS, f"{name}computational order of the last iterates {q:.3g} (sequence {detail}), "
                            f"expected {expected}")
    return Result(FAIL, f"{name}computational order {q:.3g} (sequence {detail}), expected {expected}: the "
                        f"iteration does not converge at the claimed order (a wrong derivative or coefficient "
                        f"lowers it, often to 1)")
