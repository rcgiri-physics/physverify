"""Order of splitting and composition methods from their coefficients.

A splitting method for y' = (A + B) y advances by exp(b_s h B) exp(a_s h A) ... exp(b_1 h B) exp(a_1 h A); it has
order p when this product differs from exp(h (A + B)) by O(h^(p+1)) for all A, B (Blanes, Casas and Murua 2024,
Acta Numerica, sec. 2-3; McLachlan and Quispel 2002, Acta Numerica). Taking A and B as random non-commuting
matrices makes every commutator of a given length appear, so the local error measured on them shows the order
without deriving the order conditions. Complex coefficients are allowed.

A composition of a basic symmetric second-order method S_h (Strang) with steps gamma_i h is the splitting with
a = (gamma_1/2, (gamma_1 + gamma_2)/2, ..., gamma_s/2) and b = (gamma_1, ..., gamma_s, 0) (Hairer, Lubich and
Wanner, Geometric Numerical Integration, sec. II.4 and III.5); see `composition_to_splitting`.
"""

from __future__ import annotations

import numpy as np

from .checks import FAIL, PASS, Result


def _expm(m):
    """Matrix exponential by scaling and squaring with a Taylor series (small, well-scaled matrices only)."""
    m = np.asarray(m, dtype=complex)
    norm = np.linalg.norm(m, 1)
    k = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0 else 0
    x = m / 2.0**k
    out = np.eye(len(m), dtype=complex)
    term = np.eye(len(m), dtype=complex)
    for n in range(1, 30):
        term = term @ x / n
        out = out + term
    for _ in range(k):
        out = out @ out
    return out


def composition_to_splitting(gammas):
    """Coefficients (a, b) of the composition S_{g_s h} ... S_{g_1 h} of Strang steps S_h = e^{hA/2} e^{hB} e^{hA/2}."""
    g = np.asarray(gammas, dtype=complex)
    a = np.empty(len(g) + 1, dtype=complex)
    a[0] = g[0] / 2
    a[1:-1] = (g[:-1] + g[1:]) / 2
    a[-1] = g[-1] / 2
    b = np.concatenate([g, [0]])
    return a, b


def splitting_order(a, b, *, max_order: int = 10, dim: int = 4, seed: int = 0) -> tuple[int, list]:
    """Measured order of the splitting (a, b), and the (h, local error) pairs used.

    `a` and `b` have the same length; the step is e^{b_s h B} e^{a_s h A} ... e^{b_1 h B} e^{a_1 h A} (pad with a
    zero to start or end with B). The local error goes as h^(p+1); p is the slope minus one, rounded.
    """
    a = np.asarray(a, dtype=complex).ravel()
    b = np.asarray(b, dtype=complex).ravel()
    if len(a) != len(b):
        raise ValueError(f"a has {len(a)} entries and b has {len(b)}; pad the shorter one with 0")
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim)) / np.sqrt(dim)
    B = rng.standard_normal((dim, dim)) / np.sqrt(dim)
    pts = []
    h = 0.5
    while h > 1e-4:
        step = np.eye(dim, dtype=complex)
        for ai, bi in zip(a, b):
            step = _expm(bi * h * B) @ _expm(ai * h * A) @ step
        err = float(np.linalg.norm(step - _expm(h * (A + B)), 2))
        if err < 1e-11 * max(1.0, h):  # round-off from here on
            break
        pts.append((h, err))
        h /= 2
    if len(pts) < 3:
        return max_order, pts  # exact to round-off already at large h: at least as high as we can measure
    use = pts[-3:]
    slope = np.polyfit(np.log([p[0] for p in use]), np.log([p[1] for p in use]), 1)[0]
    return int(round(min(slope - 1, max_order))), pts


def check_splitting(a=None, b=None, *, claimed: int, gammas=None, label: str = "", seed: int = 0) -> Result:
    """PASS when the splitting (a, b), or the composition with steps `gammas`, has at least the claimed order.

    Consistency (sum a = sum b = 1) is tested exactly first, so a misprint in one coefficient is reported as such.
    """
    name = f"{label}: " if label else ""
    if gammas is not None:
        a, b = composition_to_splitting(gammas)
    a = np.asarray(a, dtype=complex).ravel()
    b = np.asarray(b, dtype=complex).ravel()
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return Result(FAIL, f"{name}coefficients contain NaN or inf")
    sa, sb = complex(a.sum()), complex(b.sum())
    if abs(sa - 1) > 1e-10 or abs(sb - 1) > 1e-10:
        return Result(FAIL, f"{name}not consistent: sum of a = {sa:.6g}, sum of b = {sb:.6g}, both must be 1 "
                            f"(order 0, claimed {claimed})")
    p, pts = splitting_order(a, b, max_order=max(claimed + 2, 10), seed=seed)
    what = (f"{name}local error against exp(h(A+B)) on random non-commuting {4}x{4} matrices, "
            f"h from {pts[0][0]:g} to {pts[-1][0]:g}" if pts else f"{name}local error at round-off for every h")
    if p >= claimed:
        return Result(PASS, f"{what}: order {p}, claimed {claimed}")
    return Result(FAIL, f"{what}: order {p}, claimed {claimed}; check the coefficients against the source")
