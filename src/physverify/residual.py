"""Residual audit: a PDE, boundary or initial condition evaluated at a known exact solution must vanish.

A PINN library, a weak-form code or a hand-written PDE class stores the equation as a residual function. Evaluated
at an exact solution of the problem, every residual (PDE, forcing, boundary and initial conditions) must be zero up
to round-off. One call checks the equation, the forcing term, the boundary data and the derivative operators
(autograd or hand-written) together; when it fails, the message names which condition. In the 2026-12 SciML round
this was done by hand for the five PINA problems that ship a solution and for twelve deepxde examples (all clean).

The check is backend-neutral: the residual is any callable of the points that returns an array, a list of arrays,
or a tensor (PyTorch, JAX, TensorFlow; converted with `.detach()` / `numpy()` when present). Compose the exact
solution inside it, so autograd can differentiate it: `lambda x: eq.residual(x, exact(x))`.

Caution: the exact solution must come from the physics (a paper, a textbook, a hand derivation), not from the
code under test, or a wrong equation and a matching wrong "solution" pass together.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from .checks import FAIL, INCONCLUSIVE, PASS, Result, no_evidence

TINY_TERMS = 1e-12  # terms this small are taken for zero: no scale can be read from them


def _to_numpy(value) -> np.ndarray:
    """An array from a NumPy array, a scalar, a tensor (torch, JAX, TF) or a list of these, flattened and joined."""
    if isinstance(value, (list, tuple)):
        parts = [_to_numpy(v) for v in value]
        return np.concatenate(parts) if parts else np.zeros(0)
    for name in ("tensor",):  # PINA's LabelTensor wraps a torch tensor
        inner = getattr(value, name, None)
        if inner is not None and not callable(inner):
            value = inner
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        value = value.numpy()
    arr = np.asarray(value)
    return arr.ravel()


def _low_precision(arr: np.ndarray) -> bool:
    return arr.dtype in (np.float32, np.float16, np.complex64)


def check_residual(residual: Callable, points, *, scale=None, rtol: float | None = None, atol: float = 0.0,
                   control: Callable | None = None, label: str = "") -> Result:
    """PASS when residual(points), the residual at an exact solution, is zero to round-off relative to `scale`.

    `scale` is the size of the terms of the equation: a number, or a callable of the points that returns the
    terms (one array or a list), whose largest absolute value is used. Without it the comparison is absolute and
    the message says so: a residual of 1e-10 is round-off for terms of size 1e4 and a real error for terms of 1e-8.
    `rtol` defaults to 1e-8 for float64 results and 1e-4 for float32 (PyTorch's default precision; the message
    suggests float64). `control`, a callable of the points giving the residual at a slightly wrong solution,
    must NOT vanish: if it does, the residual does not depend on the solution and the PASS would mean nothing.
    Change the solution's shape for the control (add 0.01 x^2), not its size: a multiple of a solution of a linear
    homogeneous equation is still a solution. Terms of at most 1e-12 give no scale (INCONCLUSIVE): on a u = 0
    boundary pass scale as a number.
    """
    prefix = f"{label}: " if label else ""
    r = _to_numpy(residual(points))
    bad = no_evidence(prefix + "residual", r)
    if bad:
        return bad
    if np.iscomplexobj(r):
        mag = np.abs(r)
    else:
        mag = np.abs(r.astype(float))
    low = _low_precision(r)
    tol_r = rtol if rtol is not None else (1e-4 if low else 1e-8)
    notes = []
    if scale is None:
        size = 1.0
        notes.append("absolute comparison (no scale given; pass scale= or a callable giving the terms)")
    elif callable(scale):
        terms = _to_numpy(scale(points))
        bad = no_evidence(prefix + "terms", terms)
        if bad:
            return bad
        size = float(np.max(np.abs(terms)))
        if size <= TINY_TERMS:
            # PINA retest (2026-12): the solution's values on a u = 0 boundary, used as the scale, were 1e-16,
            # so the tolerance became 1e-24 and round-off failed
            return Result(INCONCLUSIVE, prefix + f"the terms are at most {size:.3g} at these points (a homogeneous"
                                                 " condition such as u = 0 on the boundary?), so they give no scale; pass"
                                                 " scale as a number, the size of the solution or of the equation's terms")
    else:
        size = float(scale)
        if not (np.isfinite(size) and size > 0):
            raise ValueError(f"scale must be positive and finite, not {scale}")
    tol = tol_r * size + atol
    worst = float(np.max(mag))
    if low and rtol is None:
        notes.append("float32 result, tolerance 1e-4 relative; run in float64 for a sharper test")
    if worst > tol:
        k = int(np.argmax(mag))
        msg = (f"max |residual| at the exact solution is {worst:.3g}, above {tol:.3g} (relative {worst / size:.2g} of the"
               f" terms' size {size:.3g}; worst at sample {k} of {mag.size}). The equation, its forcing, a boundary or"
               " initial value, a derivative operator, or the exact solution itself disagree: check the reference first")
        return Result(FAIL, prefix + "; ".join([msg] + notes))
    if control is not None:
        c = _to_numpy(control(points))
        bad = no_evidence(prefix + "control residual", c)
        if bad:
            return bad
        cworst = float(np.max(np.abs(c)))
        if cworst <= tol:
            # PINA retest (2026-12): 1.01 * u is still a solution of a linear homogeneous PDE (advection, waves)
            return Result(FAIL, prefix + f"the residual is also below {tol:.3g} for the control (max {cworst:.3g}), so"
                                         " its zero value at the exact solution shows nothing yet. Either the control is"
                                         " still a solution (a multiple of the solution is one for a linear homogeneous"
                                         " equation: change its shape instead, for example add 0.01 x^2), or the residual"
                                         " does not use the solution it is given")
        notes.append(f"the perturbed solution gives {cworst:.3g}, so the residual responds")
    return Result(PASS, prefix + "; ".join([f"max |residual| at the exact solution is {worst:.3g}, within {tol:.3g}"
                                            f" ({mag.size} values)"] + notes))


def residual_audit(conditions: Mapping[str, Any], *, rtol: float | None = None, atol: float = 0.0,
                   label: str = "") -> Result:
    """Check several conditions of one problem at its exact solution; PASS only when every one passes.

    `conditions` maps a name ("pde", "left boundary", "t = 0") to a dict with the keys `residual` and `points`,
    and optionally `scale` and `control` (as in `check_residual`). The message lists each condition's result, so a
    failure names the boundary or term that is off.
    """
    prefix = f"{label}: " if label else ""
    if not conditions:
        return Result(INCONCLUSIVE, prefix + "no conditions given, so nothing was tested")
    results = {}
    for name, spec in conditions.items():
        if not isinstance(spec, Mapping) or "residual" not in spec or "points" not in spec:
            raise ValueError(f"condition {name!r} needs a dict with 'residual' and 'points'")
        results[name] = check_residual(spec["residual"], spec["points"], scale=spec.get("scale"), rtol=rtol,
                                       atol=atol, control=spec.get("control"))
    order = {FAIL: 0, INCONCLUSIVE: 1, PASS: 2}
    status = min((r.status for r in results.values()), key=lambda s: order.get(s, 0))
    lines = [f"{name}: {r.status} - {r.message}" for name, r in results.items()]
    head = {PASS: f"all {len(results)} conditions vanish at the exact solution",
            FAIL: f"{sum(r.status == FAIL for r in results.values())} of {len(results)} conditions do not vanish at the"
                  " exact solution",
            INCONCLUSIVE: "some conditions could not be tested"}.get(status, status)
    return Result(status, prefix + head + "\n  " + "\n  ".join(lines))


_STENCIL = {  # fourth-order central differences (Fornberg 1988, Math. Comp. 51, 699, table 1): offsets, weights
    1: ((-2, -1, 1, 2), (1 / 12, -2 / 3, 2 / 3, -1 / 12)),
    2: ((-2, -1, 0, 1, 2), (-1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12)),
    3: ((-3, -2, -1, 1, 2, 3), (1 / 8, -1, 13 / 8, -13 / 8, 1, -1 / 8)),
    4: ((-3, -2, -1, 0, 1, 2, 3), (-1 / 6, 2, -13 / 2, 28 / 3, -13 / 2, 2, -1 / 6)),
}


class Partials:
    """Lazy finite-difference partial derivatives of u(*point) at one point: d["u"], d["u_x"], d["u_xxt"], ...

    `names` are the variable names in the order u takes them (default x, t). Steps scale with each derivative's
    order so that round-off and truncation stay near 1e-8 relative for smooth u of size 1 on scale 1.
    """

    def __init__(self, u, point, names=("x", "t"), h=None):
        self.u, self.p, self.names = u, np.asarray(point, dtype=float), tuple(names)
        self.h = h
        self.cache: dict = {}

    def _d(self, counts, p):
        for i, k in enumerate(counts):
            if k:
                offs, w = _STENCIL[k]
                h = self.h or {1: 1e-3, 2: 1e-2 / 2, 3: 2e-2, 4: 4e-2}[k] * max(1.0, abs(p[i]))
                rest = list(counts)
                rest[i] = 0
                total = 0.0
                for o, wi in zip(offs, w):
                    q = p.copy()
                    q[i] += o * h
                    total = total + wi * self._d(rest, q)
                return total / h**k
        return complex(self.u(*p)) if np.iscomplexobj(self.u(*p)) else float(self.u(*p))

    def __getitem__(self, key: str):
        if key not in self.cache:
            if key == "u":
                self.cache[key] = self._d([0] * len(self.names), self.p)
            else:
                head, _, sub = key.partition("_")
                if head != "u" or not sub or any(c not in self.names for c in sub):
                    raise KeyError(f"{key!r}: use u, u_x, u_xx, u_xt ... with variables {self.names}")
                counts = [sub.count(n) for n in self.names]
                if max(counts) > 4:
                    raise KeyError(f"{key!r}: at most four derivatives in one variable")
                self.cache[key] = self._d(counts, self.p)
        return self.cache[key]


def check_solves(u, equation, points, *, names=("x", "t"), rtol: float = 1e-5, h=None, label: str = "") -> Result:
    """PASS when the claimed exact solution u(*point) satisfies the equation at every point, by finite differences.

    `equation(d)` returns the list of the equation's terms, whose sum must vanish, using d["u"], d["u_t"],
    d["u_xx"] ...; for Burgers, `lambda d: [d["u_t"], d["u"] * d["u_x"], -nu * d["u_xx"]]`. The residual is compared
    with the largest term, so a FAIL means the "exact" solution does not solve the equation (in the 2026-12 round of
    published papers, seven printed exact or series solutions failed this way). Written from the paper's own
    equation, not from code. `rtol` allows for the finite-difference error (about 1e-8 for smooth u of size 1).
    """
    prefix = f"{label}: " if label else ""
    size = 0.0
    rel = []
    pts = [np.atleast_1d(np.asarray(p, dtype=float)) for p in points]
    for p in pts:
        terms = np.asarray(equation(Partials(u, p, names, h)), dtype=complex)
        if not np.all(np.isfinite(terms)):
            return Result(FAIL, prefix + f"a term is not finite at point {p}")
        s = float(np.max(np.abs(terms)))
        r = abs(complex(terms.sum()))
        rel.append(r / s if s > 0 else 0.0)
        size = max(size, s)
    if size <= TINY_TERMS:
        return Result(INCONCLUSIVE, prefix + f"every term is at most {size:.3g} at these points, so they give no scale")
    m = max(rel)
    if m > rtol:
        j = int(np.argmax(rel))
        return Result(FAIL, prefix + f"the claimed solution does not solve the equation: at point {pts[j]} the residual "
                                     f"is {m:.3g} of the largest term (allowed {rtol:g} for finite differences); "
                                     f"{sum(r > rtol for r in rel)} of {len(rel)} points fail")
    return Result(PASS, prefix + f"residual at most {m:.2g} of the largest term at {len(rel)} points "
                                 f"(finite differences, allowed {rtol:g})")
