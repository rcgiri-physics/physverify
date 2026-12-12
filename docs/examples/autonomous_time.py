"""Check a stepper that only accepts f(y), using time as another state component."""

import math

import numpy as np

from physverify import check_order


def rk4_step(f, y, h, *, last_stage=1.0):
    k1 = f(y)
    k2 = f(y + h * k1 / 2)
    k3 = f(y + h * k2 / 2)
    k4 = f(y + last_stage * h * k3)
    return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def lifted_rhs(state):
    y, time = state
    return np.array([y * math.cos(time), 1.0])


def error_at(n, last_stage):
    h = 1.0 / n
    state = np.array([1.0, 0.0])
    for _ in range(n):
        state = rk4_step(lifted_rhs, state, h, last_stage=last_stage)
    return abs(state[0] - math.exp(math.sin(1.0)))


steps = [8, 16, 32, 64, 128]
for label, last_stage, expected_status in (("RK4", 1.0, "PASS"), ("Half-length last stage", 0.5, "FAIL")):
    result = check_order([1 / n for n in steps], [error_at(n, last_stage) for n in steps], expected=4)
    assert result.status == expected_status, result.message
    print(f"{label}: {result.status} (observed order {result.fitted:.1f}, expected 4)")
