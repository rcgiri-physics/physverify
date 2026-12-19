"""Checks for claims printed in method papers. Each test has a correct case from a textbook and the kind of misprint
found when testing published papers in 2026-12 (coefficients rewritten here from the papers' printed equations)."""

from fractions import Fraction as F

import numpy as np
import pytest

from physverify.bounds import check_bound, check_max_principle
from physverify.equilibria import (
    check_equilibrium,
    check_root_order,
    computational_order,
)
from physverify.multistep import check_multistep, multistep_order
from physverify.references import caputo_power, schrodinger_levels
from physverify.residual import check_solves
from physverify.splitting import check_splitting, composition_to_splitting

S3 = np.sqrt(3)


# --- splitting and composition -----------------------------------------------------------------------------------

@pytest.mark.parametrize("a,b,p", [([1, 0], [1, 0], 1), ([0.5, 0.5], [1, 0], 2)])
def test_lie_and_strang(a, b, p):
    assert check_splitting(a, b, claimed=p).ok
    assert not check_splitting(a, b, claimed=p + 1).ok


def test_triple_jump_needs_cube_root():
    # Yoshida 1990: gamma = 1/(2 - 2^(1/3)) gives order 4; an exponent 1/5 (1/(l+1) for l = 4) gives order 2
    good = 1 / (2 - 2 ** (1 / 3))
    bad = 1 / (2 - 2 ** (1 / 5))
    assert check_splitting(gammas=[good, 1 - 2 * good, good], claimed=4).ok
    r = check_splitting(gammas=[bad, 1 - 2 * bad, bad], claimed=4)
    assert not r.ok and "order 2" in r.message


def test_yoshida_six():
    w1, w2, w3 = -1.17767998417887, 0.235573213359357, 0.784513610477560
    w0 = 1 - 2 * (w1 + w2 + w3)
    assert check_splitting(gammas=[w3, w2, w1, w0, w1, w2, w3], claimed=6).ok


def test_complex_order_three_scheme():
    # Blanes, Casas, Murua (2024) (7.10): b1 = 1/2 + i sqrt3/6 gives order 3; printed sqrt3/2 gives order 1
    a1 = 0.25 + 1j * S3 / 12
    for den, ok in ((6, True), (2, False)):
        b1 = 0.5 + 1j * S3 / den
        assert check_splitting([np.conj(a1), 0.5, a1], [np.conj(b1), b1, 0], claimed=3).ok is ok


def test_inconsistent_coefficients_named():
    r = check_splitting([0.5, 0.6], [1, 0], claimed=2)
    assert not r.ok and "not consistent" in r.message


def test_composition_to_splitting_sums():
    a, b = composition_to_splitting([0.3, 0.4, 0.3])
    assert abs(a.sum() - 1) < 1e-15 and abs(b.sum() - 1) < 1e-15 and b[-1] == 0


# --- equilibria and root-finders ---------------------------------------------------------------------------------

def lotka_volterra(a=1.0, b=0.5, g=0.7, d=0.3, E=0.1):
    return lambda z: np.array([z[0] * (a - E - b * z[1]), z[1] * (-g - E + d * z[0])])


def test_equilibrium_true_and_false():
    f = lotka_volterra()
    assert check_equilibrium(f, [0.8 / 0.3, 0.9 / 0.5]).ok
    # a point listed as critical that is not one (the kind found in prey-predator papers)
    r = check_equilibrium(f, [0.8 / 0.3, 0.0])
    assert not r.ok and "not an equilibrium" in r.message


def test_equilibrium_stability_claims():
    f = lotka_volterra()
    assert check_equilibrium(f, [0, 0], stable=False).ok
    assert not check_equilibrium(f, [0, 0], stable=True).ok
    assert check_equilibrium(f, [0.8 / 0.3, 0.9 / 0.5], stable=True).status == "INCONCLUSIVE"  # a centre


def test_logistic_stable():
    assert check_equilibrium(lambda x: 2 * x * (1 - x / 5), [5.0], stable=True).ok


def iterate(step, x, n):
    xs = [x]
    for _ in range(n):
        x = step(x)
        xs.append(x)
    return xs


def test_newton_and_wrong_derivative():
    f, df, r = (lambda x: x**3 - 2), (lambda x: 3 * x**2), 2 ** (1 / 3)
    assert check_root_order(iterate(lambda x: x - f(x) / df(x), 1.0, 8), expected=2, root=r).ok
    assert check_root_order(iterate(lambda x: x - f(x) / df(x), 1.0, 8), expected=2).ok  # without the root
    # a derivative counted twice (2 df) leaves a linearly convergent iteration
    r2 = check_root_order(iterate(lambda x: x - f(x) / (2 * df(x)), 1.0, 30), expected=2, root=r)
    assert not r2.ok and "1" in r2.message


def test_secant_golden_ratio():
    f, r = (lambda x: x**3 - 2), 2 ** (1 / 3)
    xs = [1.0, 1.5]
    while abs(xs[-1] - xs[-2]) > 1e-15 and len(xs) < 20:
        x0, x1 = xs[-2], xs[-1]
        xs.append(x1 - f(x1) * (x1 - x0) / (f(x1) - f(x0)))
    assert check_root_order(xs, expected=1.618, root=r).ok
    assert not check_root_order(xs, expected=2, root=r, tol=0.1).ok


def test_computational_order_of_exact_sequence():
    e = [1e-1, 1e-2, 1e-4, 1e-8]
    assert computational_order(e, root=0) == pytest.approx([2, 2])


# --- multistep and block formulas --------------------------------------------------------------------------------

def test_adams_bashforth_two():
    assert check_multistep([0, 1, 2], [0, -1, 1], [F(-1, 2), F(3, 2), 0], claimed=2, error_constant=F(5, 12)).ok
    r = check_multistep([0, 1, 2], [0, -1, 1], [F(-1, 2), F(3, 2), 0], claimed=2, error_constant=F(-5, 12))
    assert not r.ok and "sign" in r.message


def test_milne_simpson_and_hybrid_nodes():
    assert multistep_order([0, 1, 2], [-1, 0, 1], [F(1, 3), F(4, 3), F(1, 3)]) == (4, F(-1, 90))
    # Simpson's rule as a hybrid formula with an off-grid node: y1 - y0 = h (f0 + 4 f_1/2 + f1)/6
    assert multistep_order([0, F(1, 2), 1], [-1, 0, 1], [F(1, 6), F(2, 3), F(1, 6)])[0] == 4


def test_multistep_misprint_lowers_order():
    r = check_multistep([0, 1, 2], [-1, 0, 1], [F(1, 3), F(4, 3), F(1, 2)], claimed=4)
    assert not r.ok


# --- exact solutions of PDEs -------------------------------------------------------------------------------------

PTS = [(x, t) for x in (-1.0, 0.3, 2.0) for t in (0.2, 1.0)]


def test_solves_burgers_kdv_heat():
    nu = 0.1
    burgers = lambda x, t: 0.5 - 0.5 * np.tanh((x - 0.5 * t) / (4 * nu))  # noqa: E731
    assert check_solves(burgers, lambda d: [d["u_t"], d["u"] * d["u_x"], -nu * d["u_xx"]], PTS).ok
    kdv = lambda x, t: 0.5 / np.cosh(0.5 * (x - t)) ** 2  # noqa: E731
    assert check_solves(kdv, lambda d: [d["u_t"], 6 * d["u"] * d["u_x"], d["u_xxx"]], PTS).ok


def test_solves_catches_wrong_exact_solution():
    heat = lambda d: [d["u_t"], -d["u_xx"]]  # noqa: E731
    assert check_solves(lambda x, t: np.exp(-t) * np.sin(x), heat, PTS).ok
    r = check_solves(lambda x, t: np.exp(-2 * t) * np.sin(x), heat, PTS)
    assert not r.ok and "6 of 6" in r.message


def test_solves_rejects_unknown_variable():
    with pytest.raises(KeyError):
        check_solves(lambda x, t: x, lambda d: [d["u_y"]], PTS)


# --- reference values --------------------------------------------------------------------------------------------

def test_schrodinger_levels_against_closed_forms():
    assert schrodinger_levels(lambda x: 0.5 * x * x, -10, 10, 3) == pytest.approx([0.5, 1.5, 2.5], rel=1e-6)
    assert schrodinger_levels(lambda r: -1 / r, 0, 60, 3, l=0, n=800) == pytest.approx([-1 / 2, -1 / 8, -1 / 18], rel=1e-4)
    assert schrodinger_levels(lambda r: -1 / r, 0, 60, 1, l=1, n=800) == pytest.approx([-1 / 8], rel=1e-4)


def test_schrodinger_hulthen_s_states():
    # Hulthen V = -Z d e^(-d r)/(1 - e^(-d r)), hbar = m = 1: E_n = -(2Z - n^2 d)^2 / (8 n^2) (Flugge, problem 68)
    Z, d = 1.0, 0.1
    V = lambda r: -Z * d * np.exp(-d * r) / (1 - np.exp(-d * r))  # noqa: E731
    want = [-(2 * Z - n * n * d) ** 2 / (8 * n * n) for n in (1, 2)]
    assert schrodinger_levels(V, 0, 80, 2, l=0, n=800) == pytest.approx(want, rel=1e-4)


def test_caputo_power():
    from math import gamma
    assert caputo_power(1, 0.5, 1.0) == pytest.approx(1 / gamma(1.5))
    assert caputo_power(0, 0.5, 2.0) == 0.0
    assert caputo_power(2, 1.0, 3.0) == pytest.approx(6.0)  # alpha = 1 is the ordinary derivative


# --- bounds ------------------------------------------------------------------------------------------------------

def test_bound_refuted_by_one_sample():
    assert check_bound([0.001, 0.0002], [0.0025, 0.000625]).ok
    r = check_bound([0.002924, 0.000735, 0.000184], [0.0025, 0.000625, 0.00015625])
    assert not r.ok and "3 of 3" in r.message
    assert not check_bound([1.0], 2.0, upper=False).ok


def test_max_principle():
    x = np.linspace(0, 1, 50, endpoint=False)
    s = [np.exp(-0.1 * k) * np.sin(2 * np.pi * x) for k in range(5)]
    assert check_max_principle(s).ok
    assert not check_max_principle(s[::-1]).ok
