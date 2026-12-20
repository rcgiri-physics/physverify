"""Exact properties of iterated Ito integrals, for codes that generate them for Milstein or order 1.5 schemes.

From Ito calculus (Kloeden and Platen, Numerical Solution of SDEs, ch. 5), on a step h with W = W(h):
I_ii = (W_i^2 - h)/2; I_ij + I_ji = W_i W_j for i != j; I_iii = (W_i^3 - 3 h W_i)/6; and by the Ito isometry
E[I_ij^2] = h^2/2, E[I_ijk^2] = h^3/6 for every index choice. For any a, b, c, the sum of I_(a,b,c) over the six
orderings equals W_a W_b W_c - h (d_ab W_c + d_ac W_b + d_bc W_a) (the Ito product rule twice).

Optional time integrals (index 0 is dt; Kloeden and Platen, ch. 5, eqs. 2.21-2.22; suggested by RadostW, #222):
I_(0,j) + I_(j,0) = h W_j; h I_(j,j) = I_(j,j,0) + I_(j,0,j) + I_(0,j,j); W_j I_(0,j) = 2 I_(0,j,j) + I_(j,0,j) + h^2/2;
W_j I_(j,0) = I_(j,0,j) + 2 I_(j,j,0) + h^2/2; E[I_(0,j)^2] = E[I_(j,0)^2] = h^3/3, E[W_j I_(j,0)] = h^2/2; and the
k-fold I_(j,...,j) = h^(k/2) He_k(W_j / sqrt h) / k! (probabilists' Hermite polynomial; 2.21 lists k <= 7).

Generators with several noises use a truncated series, so an identity may hold only as the series grows: a truncation
error falls with the series length and a wrong formula does not. In the corpus session of 2026-11-06 one generator had
an I_111 residual of 0.079 and 0.081 RMS at series lengths 10 and 20, and E[I_ijk^2] from 0.116 to 0.206 instead of 1/6.
False alarms on correct integrals are measured in tests/test_ito.py and stated in docs/checks/numerical-controls.md.
"""

from __future__ import annotations

from itertools import combinations_with_replacement, permutations, product
from math import factorial

import numpy as np
from numpy.polynomial.hermite_e import hermeval

from ..checks import FAIL, INCONCLUSIVE, PASS, Result


def _rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


EXTRA_KEYS = ("I0j", "Ij0", "Ijj0", "Ij0j", "I0jj", "Ij4", "Ij5", "Ij6", "Ij7")


def _residuals(w, i2, i3, h, extra=None):
    """Name -> (RMS residual, weight) of each identity that may hold only up to truncation. The weight counts a
    Wiener index as 1 and a time index as 2, so the residual scales as h^(weight/2)."""
    m = w.shape[1]
    out = {}
    if i2 is not None:
        for a in range(m):
            out[f"I_{a}{a} = (W_{a}^2 - h)/2"] = (_rms(i2[:, a, a] - (w[:, a] ** 2 - h) / 2), 2)
            for b in range(a + 1, m):
                out[f"I_{a}{b} + I_{b}{a} = W_{a} W_{b}"] = (_rms(i2[:, a, b] + i2[:, b, a] - w[:, a] * w[:, b]), 2)
    if i3 is not None:
        for a in range(m):
            out[f"I_{a}{a}{a} = (W_{a}^3 - 3 h W_{a})/6"] = (_rms(i3[:, a, a, a] - (w[:, a] ** 3 - 3 * h * w[:, a]) / 6), 3)
        for a, b, c in combinations_with_replacement(range(m), 3):
            if a == b == c:
                continue  # the line above
            total = sum(i3[:, x, y, z] for x, y, z in permutations((a, b, c)))
            exact = w[:, a] * w[:, b] * w[:, c] - h * ((a == b) * w[:, c] + (a == c) * w[:, b] + (b == c) * w[:, a])
            out[f"sum of I_({a},{b},{c}) over its 6 orderings = W_{a} W_{b} W_{c} - h (delta terms)"] = (_rms(total - exact), 3)
    for key in (extra or {}):
        if key not in EXTRA_KEYS:
            raise ValueError(f"unknown time-integral key {key!r}; known: {', '.join(EXTRA_KEYS)}")
    x = {k: np.asarray(v, dtype=float) for k, v in (extra or {}).items()}
    for j in range(m if x else 0):
        W = w[:, j]
        g = {k: v[:, j] for k, v in x.items()}
        q = j + 1  # in these names noise j is written j + 1 and 0 is time, as in Kloeden and Platen
        if "I0j" in g and "Ij0" in g:
            out[f"I_(0,{q}) + I_({q},0) = h W_{q}"] = (_rms(g["I0j"] + g["Ij0"] - h * W), 3)
        if i2 is not None and {"Ijj0", "Ij0j", "I0jj"} <= g.keys():
            out[f"h I_({q},{q}) = I_({q},{q},0) + I_({q},0,{q}) + I_(0,{q},{q})"] = (
                _rms(h * i2[:, j, j] - g["Ijj0"] - g["Ij0j"] - g["I0jj"]), 4)
        if {"I0j", "I0jj", "Ij0j"} <= g.keys():
            out[f"W_{q} I_(0,{q}) = 2 I_(0,{q},{q}) + I_({q},0,{q}) + h^2/2"] = (
                _rms(W * g["I0j"] - 2 * g["I0jj"] - g["Ij0j"] - h * h / 2), 4)
        if {"Ij0", "Ij0j", "Ijj0"} <= g.keys():
            out[f"W_{q} I_({q},0) = I_({q},0,{q}) + 2 I_({q},{q},0) + h^2/2"] = (
                _rms(W * g["Ij0"] - g["Ij0j"] - 2 * g["Ijj0"] - h * h / 2), 4)
        for k in range(4, 8):
            if f"Ij{k}" in g:
                exact = h ** (k / 2) * hermeval(W / np.sqrt(h), [0] * k + [1]) / factorial(k)
                out[f"I_({q} x{k}) = h^({k}/2) He_{k}(W_{q}/sqrt h)/{k}!"] = (_rms(g[f"Ij{k}"] - exact), k)
    return out


def _time_moments(w, extra, h, margin, z):
    """E[I_(0,j)^2] = E[I_(j,0)^2] = h^3/3 and E[W_j I_(j,0)] = h^2/2 (Kloeden and Platen, sec. 5.8)."""
    bad = []
    n = w.shape[0]
    for key, ref, f in (("I0j", h ** 3 / 3, lambda a, W: a ** 2), ("Ij0", h ** 3 / 3, lambda a, W: a ** 2),
                        ("Ij0", h ** 2 / 2, lambda a, W: a * W)):
        if key not in extra:
            continue
        arr = np.asarray(extra[key], dtype=float)
        for j in range(w.shape[1]):
            s = f(arr[:, j], w[:, j])
            got = float(s.mean())
            if abs(got - ref) > margin * ref + z * float(s.std()) / np.sqrt(n):
                name = f"I_(0,{j + 1})" if key == "I0j" else f"I_({j + 1},0)"
                what = f"E[{name}^2]" if ref == h ** 3 / 3 else f"E[W_{j + 1} {name}]"
                bad.append(f"{what} = {got:.4g}, wants {ref:.4g}")
    return bad


def _isometry(arr, ref, name, m, order, margin, z):
    bad = []
    n = arr.shape[0]
    for idx in product(range(m), repeat=order):
        if len(set(idx)) == 1:
            # I_ii and I_iii are fixed pathwise by the identities above; their squares go as W^4 and W^6, so the
            # z-test on the mean false-alarmed on exact samples (2% at n = 1000, 1% at n = 2000)
            continue
        s = arr[(slice(None), *idx)] ** 2
        got = float(s.mean())
        if abs(got - ref) > margin * ref + z * float(s.std()) / np.sqrt(n):
            bad.append(f"{name}{''.join(map(str, idx))}: {got:.4g}")
    return bad


def check_ito_integrals(generate, ps=(None,), *, h: float = 1.0, rtol: float = 0.02, margin: float = 0.05, z: float = 5.0) -> Result:
    """`generate(p)` returns (W, I2, I3): samples of shape (n, m), (n, m, m), (n, m, m, m); I2 or I3 may be None.
    It may return a fourth item, a dict of time integrals, each of shape (n, m) (entry j for noise j), with any of the
    keys "I0j" = I_(0,j), "Ij0", "Ijj0", "Ij0j", "I0jj" and "Ij4" ... "Ij7" (the k-fold I_(j,...,j)); every identity
    whose integrals are all given is checked. Messages about them count noise terms from 1, with 0 for time.

    `ps` are series lengths in increasing order. With one entry, every identity must hold within `rtol` h^k RMS. With
    two or more, an identity above `rtol` at the longest series must have fallen by at least 25% from the shortest
    (the error of a truncated Levy-area series goes as 1/sqrt(p) or faster, so use lengths a factor of 4 or more apart).
    The isometry at the longest series allows `margin` relative plus `z` standard errors.
    """
    results = []
    for p in ps:
        out = generate(p)
        w, i2, i3 = out[:3]
        extra = out[3] if len(out) > 3 and out[3] is not None else {}
        w = np.asarray(w, dtype=float)
        i2 = None if i2 is None else np.asarray(i2, dtype=float)
        i3 = None if i3 is None else np.asarray(i3, dtype=float)
        if w.ndim != 2 or w.shape[0] == 0:  # 0 samples gave PASS (issue #118)
            return Result(INCONCLUSIVE, f"the generator returned {w.shape[0] if w.ndim else 0} samples of W at p={p}, so"
                                        " nothing was tested")
        if w.shape[1] == 0:  # samples of zero noise terms: no identity or isometry is evaluated
            return Result(INCONCLUSIVE, f"the generator returned W with 0 noise terms at p={p}, so nothing was tested")
        if i2 is None and i3 is None and not extra:  # with neither, no identity was evaluated (issue #118)
            return Result(INCONCLUSIVE, f"the generator returned neither I2 nor I3 at p={p}, so no identity was tested")
        for name, samples in (("W", w), ("I2", i2), ("I3", i3), *extra.items()):
            if samples is not None and not np.all(np.isfinite(np.asarray(samples, dtype=float))):
                return Result(FAIL, f"Ito integral generator returned non-finite {name} samples at p={p}")
        results.append(_residuals(w, i2, i3, h, extra))
    m = w.shape[1]
    last, first = results[-1], results[0]
    bad = []
    for name, (r, order) in last.items():
        tol = rtol * h ** (order / 2)
        if r > tol and (len(ps) == 1 or r > 0.75 * first[name][0]):
            trend = "" if len(ps) == 1 else f" (was {first[name][0]:.3g} at p={ps[0]}, so not a truncation error)"
            bad.append(f"{name}: RMS residual {r:.3g} at p={ps[-1]}{trend}")
    bad_m = []
    if i2 is not None:
        bad_m += _isometry(i2, h ** 2 / 2, "E[I^2] ", m, 2, margin, z)
    if i3 is not None:
        bad_m += _isometry(i3, h ** 3 / 6, "E[I^2] ", m, 3, margin, z)
    bad_m += _time_moments(w, extra, h, margin, z)
    if bad_m:
        bad.append(f"Ito isometry wants E[I_ij^2] = {h**2/2:.4g}, E[I_ijk^2] = {h**3/6:.4g}"
                   " (time integrals: E[I_(0,j)^2] = E[I_(j,0)^2] = h^3/3, E[W_j I_(j,0)] = h^2/2); " + ", ".join(bad_m))
    if bad:
        return Result(FAIL, "the iterated integrals break exact Ito identities: " + "; ".join(bad))
    worst = max((r for r, _ in last.values()), default=0.0)
    return Result(PASS, f"the iterated integrals satisfy {len(last)} exact Ito identities and the isometry for {m} noise"
                        f" term(s), {w.shape[0]} samples (largest RMS residual {worst:.3g} at the longest series)")
