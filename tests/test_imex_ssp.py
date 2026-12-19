"""SSP coefficients and IMEX pairs whose parts have different nodes (round-17 paper checks, 2026-12)."""
import math

import numpy as np

from physverify import check_order
from physverify.butcher import check_additive, check_ssp, ssp_coefficient

HEUN = ([[0, 0], [1, 0]], [0.5, 0.5])
SHU_OSHER = ([[0, 0, 0], [1, 0, 0], [0.25, 0.25, 0]], [1 / 6, 1 / 6, 2 / 3])
SSP32 = ([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]], [1 / 3] * 3)
SSP43 = ([[0, 0, 0, 0], [0.5, 0, 0, 0], [0.5, 0.5, 0, 0], [1 / 6, 1 / 6, 1 / 6, 0]], [1 / 6, 1 / 6, 1 / 6, 1 / 2])
RK4 = ([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 0]], [1 / 6, 1 / 3, 1 / 3, 1 / 6])


def test_ssp_coefficient_published_values():
    # Gottlieb, Ketcheson & Shu, Strong Stability Preserving Runge-Kutta and Multistep Time Discretizations
    # (2011): forward Euler 1, SSPRK(2,2) 1, SSPRK(3,3) 1, SSPRK(3,2) 2, SSPRK(4,3) 2, classical RK4 0;
    # implicit midpoint and trapezoidal rule 2, implicit Euler unbounded (Ferracina & Spijker 2005).
    cases = [(([[0]], [1]), 1), (HEUN, 1), (SHU_OSHER, 1), (SSP32, 2), (SSP43, 2), (RK4, 0),
             (([[0.5]], [1]), 2), (([[0, 0], [0.5, 0.5]], [0.5, 0.5]), 2)]
    for (A, b), C in cases:
        assert math.isclose(ssp_coefficient(A, b), C, abs_tol=1e-9), (A, C)
    assert ssp_coefficient([[1]], [1]) == float("inf")
    # families with larger values (same book, ch. 6 and 7): SSPRK(s,2) has C = s - 1; the optimal s-stage
    # second-order implicit SSP method (a_ii = 1/(2s), a_ij = 1/s below the diagonal, b = 1/s) has C = 2s
    for s in (3, 5, 8):
        A = np.tril(np.full((s, s), 1 / (s - 1)), -1)
        assert math.isclose(ssp_coefficient(A, np.full(s, 1 / s)), s - 1, rel_tol=1e-9)
        A = np.tril(np.full((s, s), 1 / s), -1) + np.eye(s) / (2 * s)
        assert math.isclose(ssp_coefficient(A, np.full(s, 1 / s)), 2 * s, rel_tol=1e-9)


def test_check_ssp_messages():
    assert check_ssp(*SSP32, claimed=2).status == "PASS"
    r = check_ssp(*RK4, claimed=1, label="rk4")
    assert r.status == "FAIL" and "SSP coefficient" in r.message and "rk4" in r.message
    # one sign typo in Shu-Osher (a32 = -1/4) makes the coefficient 0
    assert check_ssp([[0, 0, 0], [1, 0, 0], [0.25, -0.25, 0]], SHU_OSHER[1], claimed=1).status == "FAIL"
    assert check_ssp(*HEUN, claimed=0).status == "FAIL"  # invalid claim, nothing checked
    assert check_ssp([[0, 0], [float("nan"), 0]], [0.5, 0.5], claimed=1).status == "FAIL"


def _pareschi_russo_433():
    # IMEX-SSP3(4,3,3), Pareschi & Russo 2005 (J. Sci. Comput. 25), Table 6; arXiv:1009.2757 p. 8
    al, be, et = 0.24169426078821, 0.06042356519705, 0.12915286960590
    AE = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 0.25, 0.25, 0]])
    AI = np.array([[al, 0, 0, 0], [-al, al, 0, 0], [0, 1 - al, al, 0], [be, et, 0.5 - be - et - al, al]])
    b = np.array([0, 1 / 6, 1 / 6, 2 / 3])
    return AE, AI, b


def _imex_error(AE, AI, b, n, T=2.0):
    """One run on y' = y cos t + (-2 y + sin t), each part at its own node time; error vs a fine RK4 run."""
    cE, cI = AE.sum(1), AI.sum(1)
    h, y = T / n, 1.0
    for j in range(n):
        t, KE, KI = j * h, np.zeros(len(b)), np.zeros(len(b))
        for i in range(len(b)):
            base = y + h * (AE[i, :i] @ KE[:i] + AI[i, :i] @ KI[:i])
            Y = (base + h * AI[i, i] * math.sin(t + cI[i] * h)) / (1 + 2 * h * AI[i, i])
            KE[i], KI[i] = Y * math.cos(t + cE[i] * h), -2 * Y + math.sin(t + cI[i] * h)
        y += h * (b @ KE + b @ KI)
    f = lambda t, y: y * math.cos(t) - 2 * y + math.sin(t)
    m, yr = 20000, 1.0
    hr = T / m
    for j in range(m):
        t = j * hr
        k1 = f(t, yr); k2 = f(t + hr / 2, yr + hr / 2 * k1); k3 = f(t + hr / 2, yr + hr / 2 * k2)
        yr += hr / 6 * (k1 + 2 * k2 + 2 * k3 + f(t + hr, yr + hr * k3))
    return abs(y - yr)


def test_different_nodes_cover_time_dependent_f():
    AE, AI, b = _pareschi_russo_433()
    r = check_additive([AE, AI], [b, b], [AE.sum(1), AI.sum(1)], claimed=3)
    assert r.status == "PASS" and "also cover f that depends on t" in r.message, r.message
    assert check_ssp(AE, b, claimed=1).status == "PASS"
    # independent evidence: a convergence study on a t-dependent problem shows order 3
    ns = [40, 80, 160, 320]
    errs = [_imex_error(AE, AI, b, n) for n in ns]
    assert check_order([2.0 / n for n in ns], errs, expected=3).status == "PASS"
    # mutation: a wrong explicit weight b3 (1/6 -> 1/5, as one misread digit) drops the pair below order 3
    bad = b.copy(); bad[2] = 0.2
    assert check_additive([AE, AI], [bad, b], claimed=3).status == "FAIL"
