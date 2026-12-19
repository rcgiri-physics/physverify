"""Order of linear multistep formulas and of the rows of block methods, from their coefficients.

A formula sum_j alpha_j y(x + s_j h) = h sum_j beta_j y'(x + s_j h) has order p when it is exact for polynomials of
degree p, i.e. sum alpha_j s_j^q = q sum beta_j s_j^(q-1) for q = 0..p; the error constant is
C_(p+1) = (sum alpha_j s_j^(p+1) - (p+1) sum beta_j s_j^p) / (p+1)! (Hairer, Norsett and Wanner, Solving ODEs I,
sec. III.2; Lambert, Numerical Methods for ODE Systems, sec. 3.5). The nodes s_j may be fractions, so each row of a
block or hybrid method is checked the same way. Integers and Fractions are used exactly.
"""

from __future__ import annotations

from fractions import Fraction
from math import factorial

from .checks import FAIL, PASS, Result


def _exact(v):
    if isinstance(v, (int, Fraction)):
        return Fraction(v)
    return float(v)


def multistep_residuals(nodes, alpha, beta, max_order: int = 12) -> list:
    """Residual of the order condition for q = 0..max_order (q = 0 is sum alpha = 0)."""
    s = [_exact(v) for v in nodes]
    a = [_exact(v) for v in alpha]
    b = [_exact(v) for v in beta]
    if not (len(s) == len(a) == len(b)):
        raise ValueError("nodes, alpha and beta must have the same length (use 0 for a missing coefficient)")
    out = []
    for q in range(max_order + 1):
        lhs = sum(ai * si**q for ai, si in zip(a, s))
        rhs = q * sum(bi * si ** (q - 1) for bi, si in zip(b, s)) if q else 0  # 0**0 = 1
        out.append(lhs - rhs)
    return out


def multistep_order(nodes, alpha, beta, *, max_order: int = 12, tol: float = 1e-10):
    """(order, error constant C_(p+1)) of the formula."""
    res = multistep_residuals(nodes, alpha, beta, max_order + 1)
    scale = max(1.0, max(abs(float(v)) for v in list(alpha) + list(beta)))
    p = -1
    for q, r in enumerate(res):
        if abs(r) > tol * scale * max(1.0, max(abs(float(v)) for v in nodes)) ** q:
            break
        p = q
    if p < 0:
        return -1, None
    if p + 1 >= len(res):
        return p, None
    return p, res[p + 1] / factorial(p + 1)


def check_multistep(nodes, alpha, beta, *, claimed: int, error_constant=None, rtol: float = 1e-8,
                    label: str = "") -> Result:
    """PASS when the formula has the claimed order and, if given, the printed error constant (sign included)."""
    name = f"{label}: " if label else ""
    p, C = multistep_order(nodes, alpha, beta)
    if p < 1:
        why = ("sum alpha is not 0" if p < 0 else "sum alpha s differs from sum beta")
        return Result(FAIL, f"{name}not consistent ({why}): order {max(p, 0)}, claimed {claimed}")
    if p < claimed:
        return Result(FAIL, f"{name}order {p}, claimed {claimed} (order conditions sum alpha s^q = q sum beta s^(q-1))")
    msg = f"{name}order {p}" + (f" (claimed {claimed})" if p != claimed else "")
    if error_constant is not None:
        if p != claimed:
            return Result(FAIL, f"{msg}: a printed error constant belongs to order {claimed}, but the formula has order {p}")
        got, want = float(C), float(error_constant)
        if abs(got - want) > rtol * max(abs(got), abs(want)):
            return Result(FAIL, f"{msg}; error constant {C} ({got:.6g}), printed {error_constant} ({want:.6g})"
                                + ("; the sign differs" if abs(got + want) <= rtol * abs(got) else ""))
        msg += f", error constant {C} as printed"
    return Result(PASS, msg)
