"""Leapfrog on a harmonic oscillator: its velocities are half a step ahead of its positions.

Compared with the exact velocity at the time of the positions, a correct second-order method looks first order.
"""
import numpy as np

from physverify import check_order

OMEGA, T = 2.0, 1.0  # x'' = -omega^2 x, x(0) = 1, x'(0) = 0


def accel(x):
    return -OMEGA**2 * x


def exact_v(t):
    return -OMEGA * np.sin(OMEGA * t)


def leapfrog(n):
    """n steps of size h; returns x at T and the stored velocity, which belongs to T + h/2."""
    h, x = T / n, 1.0
    v_half = 0.5 * h * accel(x)  # half kick from v(0) = 0 to v(h/2)
    for _ in range(n):
        x = x + h * v_half
        v_half = v_half + h * accel(x)
    return x, v_half


hs, wrong_time, half_step_later, synchronised = [], [], [], []
for n in (20, 40, 80, 160):
    h = T / n
    x, v_half = leapfrog(n)
    hs.append(h)
    wrong_time.append(v_half - exact_v(T))  # the mistake: v at T + h/2 against the exact v at T
    half_step_later.append(v_half - exact_v(T + h / 2))
    synchronised.append(v_half - 0.5 * h * accel(x) - exact_v(T))  # half a kick back to T

for label, errors in (("v against exact v(T):      ", wrong_time),
                      ("v against exact v(T + h/2):", half_step_later),
                      ("v - h/2 a(x) against v(T): ", synchronised)):
    r = check_order(hs, errors, expected=2)
    print(label, r.status, "-", r.message)
