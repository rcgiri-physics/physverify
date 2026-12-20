"""check_reproduction_number on compartmental models whose R0 is known in closed form.

References: van den Driessche and Watmough 2002 (Math. Biosci. 180, 29), Theorem 2 and section 4 examples; the
closed forms below are derived by hand from F V^-1 for each model. The failing cases are the kinds of mistake found
in a random sample of published fractional epidemic models (round 16 study).
"""
import numpy as np
import pytest

from physverify.checks import FAIL, PASS
from physverify.equilibria import check_equilibrium, check_reproduction_number

# SEIQR with return from quarantine: S' = Pi - b S I - mu S, E' = b S I - (g+mu) E,
# I' = g E - (d+mu) I + (1-p) phi Q, Q' = d I - (p phi + mu) Q, R' = p phi Q - mu R.
Pi, b, mu, g, d, p, phi = 1340.0, 1.0e-4, 0.172, 0.5, 0.15, 0.3, 0.2


def seiqr(x):
    S, E, I, Q, R = x
    return np.array([Pi - b*S*I - mu*S, b*S*I - (g+mu)*E, g*E - (d+mu)*I + (1-p)*phi*Q,
                     d*I - (p*phi+mu)*Q, p*phi*Q - mu*R])


def seiqr_new(x):
    S, E, I, Q, R = x
    return np.array([0.0, b*S*I, 0.0, 0.0, 0.0])


X0 = [Pi/mu, 0, 0, 0, 0]
S0 = Pi/mu
R0_TRUE = b*S0*g*(p*phi+mu) / ((g+mu)*((d+mu)*(p*phi+mu) - d*(1-p)*phi))


def test_correct_r0_passes():
    r = check_reproduction_number(seiqr, seiqr_new, X0, [1, 2, 3], claimed=R0_TRUE)
    assert r.status == PASS, r.message


def test_missing_quarantine_compartment_fails():
    no_q = b*S0*g / ((g+mu)*(d+mu))     # Q -> I return left out
    r = check_reproduction_number(seiqr, seiqr_new, X0, [1, 2, 3], claimed=no_q)
    assert r.status == FAIL and "ratio" in r.message


def test_square_root_is_named():
    no_q = b*S0*g / ((g+mu)*(d+mu))
    # with Q not counted as infected, the model's own (E, I) system gives no_q; its square root is the slip
    r = check_reproduction_number(seiqr, seiqr_new, X0, [1, 2], claimed=np.sqrt(no_q))
    assert r.status == FAIL and "square root" in r.message


def test_dropped_susceptible_population_fails():
    # two strains, no births: S' = -b1 S I1 - b2 S I2 + nu R; R0 = max(b_i S0 / eta_i)
    b1, b2, s1, s2, e1, e2, th, nu, N = 2.7e-8, 9.99e-7, 0.0039, 0.00026, 0.0715, 0.0501, 1.4e-5, 1.1e-6, 1.6e8

    def f(x):
        S, E1, E2, I1, I2, Q, R = x
        return np.array([-b1*S*I1 - b2*S*I2 + nu*R, b1*S*I1 - s1*E1, b2*S*I2 - s2*E2, s1*E1 - e1*I1,
                         s2*E2 - e2*I2, 0.001*I1 + 0.001*I2 - th*Q, th*Q + (e1-0.001)*I1 + (e2-0.001)*I2 - nu*R])

    def new(x):
        S = x[0]
        return np.array([0, b1*S*x[3], b2*S*x[4], 0, 0, 0, 0])

    x0 = [N, 0, 0, 0, 0, 0, 0]
    good = max(b1*N/e1, b2*N/e2)
    assert check_reproduction_number(f, new, x0, [1, 2, 3, 4], claimed=good).status == PASS
    r = check_reproduction_number(f, new, x0, [1, 2, 3, 4], claimed=max(b1/e1, b2/e2))
    assert r.status == FAIL


def test_source_without_infected_has_no_disease_free_state():
    # S' = a - b S I - (mu + psi) S, I' = b S I - (mu + gam) I + delta P, P' = gam I + psi S - (mu + delta) P
    a, bb, m, ps, gm, de = 10.0, 0.01, 0.02, 0.05, 0.1, 0.03

    def f(x):
        S, I, P = x
        return np.array([a - bb*S*I - (m+ps)*S, bb*S*I - (m+gm)*I + de*P, gm*I + ps*S - (m+de)*P])

    def new(x):
        return np.array([0, bb*x[0]*x[1], 0])

    Sd = a/(m+ps)
    r = check_reproduction_number(f, new, [Sd, 0, ps*Sd/(m+de)], [1], claimed=1.0)
    assert r.status == FAIL and "no disease-free equilibrium" in r.message


def test_progression_counted_as_new_infection_is_rejected_by_sign():
    def f(x):
        S, C, I = x
        return np.array([1 - 0.5*S*I - 0.1*S, 0.5*S*I - 0.4*C, 0.3*C - 0.2*I])

    def wrong_new(x):          # puts the -0.3 C progression in with a sign error
        return np.array([0, 0.5*x[0]*x[2], -0.3*x[1]])

    r = check_reproduction_number(f, wrong_new, [10, 0, 0], [1, 2], claimed=1.0)
    assert r.status == FAIL and "negative" in r.message


def test_printed_endemic_point_with_sign_error_fails():
    # SCIRS: S' = L - b S (I + q C) - mu S + rho R, C' = b S (I + q C) - (eta+gam+mu) C,
    # I' = eta C - (sig+mu+del) I, R' = sig I + gam C - (mu+rho) R
    L, bb, q, m, rho, eta, gm, sg, de = 10, 0.002, 0.5, 0.02, 0.05, 0.3, 0.1, 0.2, 0.01
    a1, a2 = eta+gm+m, sg+m+de
    A = bb*eta + bb*q*a2
    R0 = L*A/(m*a1*a2)

    def f(x):
        S, C, I, R = x
        return np.array([L - bb*S*(I+q*C) - m*S + rho*R, bb*S*(I+q*C) - a1*C, eta*C - a2*I,
                         sg*I + gm*C - (m+rho)*R])

    def point(sign):
        B = a1*a2*(m+rho) + sign*(rho*sg*eta + rho*gm*a2)
        I = m*a1*a2*(m+rho)*eta/(A*B)*(R0-1)
        C = a2*I/eta
        return [a1*a2/A, C, I, (sg*I + gm*C)/(m+rho)]

    assert check_equilibrium(f, point(-1)).status == PASS
    assert check_equilibrium(f, point(+1)).status == FAIL
