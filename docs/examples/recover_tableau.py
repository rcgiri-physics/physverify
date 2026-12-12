"""Recover the coefficients a Runge–Kutta stepper actually uses.

At stage i the probe returns unit vector i. Each later stage input then
contains the coefficients applied to earlier derivatives. The final state
contains the weights, and the callback times give the stage nodes.
"""

import numpy as np

from physverify.butcher import check_tableau


def rk4_step(f, t, y, h, *, second_node=0.5):
    k1 = f(t, y)
    k2 = f(t + second_node * h, y + h * k1 / 2)
    k3 = f(t + h / 2, y + h * k2 / 2)
    k4 = f(t + h, y + h * k3)
    return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def recover_tableau(step):
    basis = np.eye(4)
    rows = []
    nodes = []

    def probe(t, state):
        derivative = basis[len(rows)]
        rows.append(state.copy())
        nodes.append(t)
        return derivative

    # Unit step and zero initial state leave the recorded coefficients unscaled.
    weights = step(probe, 0.0, np.zeros(4), 1.0)
    return np.array(rows), weights, np.array(nodes)


for label, node, expected_status in (("RK4", 0.5, "PASS"), ("Wrong second stage time", 0.75, "FAIL")):
    A, b, c = recover_tableau(lambda f, t, y, h: rk4_step(f, t, y, h, second_node=node))
    result = check_tableau(A, b, c, claimed=4)
    assert result.status == expected_status, result.message
    print(f"{label}: {result.status} (second stage node {c[1]:g})")
