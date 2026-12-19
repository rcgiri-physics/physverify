"""Stated inequalities: an error bound, an a-priori estimate, or a maximum principle must hold at every sample.

A bound in a theorem is tested by sampling cases where everything is known (an exact solution, a measured error)
and comparing; one sample above it refutes the theorem as stated. A transport or diffusion equation without
sources cannot create a new maximum or minimum (Evans, Partial Differential Equations, sec. 2.3 and 7.1;
for surface quasi-geostrophic flow, Constantin, Majda and Tabak 1994), so a reported growth of max|theta| is a
defect of the scheme or of the report.
"""

from __future__ import annotations

import numpy as np

from .checks import FAIL, PASS, Result, as_numbers


def check_bound(values, bound, *, upper: bool = True, rtol: float = 1e-12, label: str = "") -> Result:
    """PASS when every value is at most (upper=True) or at least (upper=False) its bound, allowing rtol."""
    name = f"{label}: " if label else ""
    v = np.ravel(as_numbers(values)).astype(float)
    b = np.broadcast_to(np.ravel(as_numbers(bound)).astype(float), v.shape) if np.size(bound) > 1 else np.full(v.shape, float(bound))
    if v.size == 0 or not np.all(np.isfinite(v)) or not np.all(np.isfinite(b)):
        return Result(FAIL, f"{name}no finite values to compare")
    slack = rtol * np.maximum(np.abs(b), np.abs(v))
    bad = v > b + slack if upper else v < b - slack
    word = "above the upper" if upper else "below the lower"
    if bad.any():
        k = int(np.argmax(np.where(bad, np.abs(v - b) / np.maximum(np.abs(b), 1e-300), -1)))
        return Result(FAIL, f"{name}{int(bad.sum())} of {v.size} values {word} bound; worst sample {k}: "
                            f"{v[k]:.6g} against {b[k]:.6g} (ratio {v[k] / b[k]:.4g})")
    return Result(PASS, f"{name}all {v.size} values within the {'upper' if upper else 'lower'} bound "
                        f"(closest ratio {float(np.max(v / b)) if upper else float(np.min(v / b)):.4g})")


def check_max_principle(snapshots, *, rtol: float = 1e-10, label: str = "") -> Result:
    """PASS when max and min over space of successive snapshots never move outward beyond rtol of the range.

    `snapshots` is a sequence of fields (any shape) in time order, from an equation with no source that obeys a
    maximum principle (pure transport, heat with no forcing and boundary values inside the initial range).
    """
    name = f"{label}: " if label else ""
    s = [np.asarray(as_numbers(f), dtype=float) for f in snapshots]
    hi = np.array([f.max() for f in s])
    lo = np.array([f.min() for f in s])
    span = max(float(hi[0] - lo[0]), float(np.max(np.abs(s[0]))), 1e-300)
    up = np.max(hi - hi[0]) / span
    down = np.max(lo[0] - lo) / span
    if up > rtol or down > rtol:
        k = int(np.argmax(hi - hi[0])) if up >= down else int(np.argmax(lo[0] - lo))
        return Result(FAIL, f"{name}a new extreme appears: max goes from {hi[0]:.6g} to {hi.max():.6g}, min from "
                            f"{lo[0]:.6g} to {lo.min():.6g} (worst at snapshot {k}); with no source the range "
                            f"cannot grow")
    return Result(PASS, f"{name}max and min stay within the initial range [{lo[0]:.6g}, {hi[0]:.6g}] over {len(s)} snapshots")
