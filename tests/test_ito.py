"""Ito integral checks and their false-alarm rate."""

import numpy as np
import pytest

from physverify.checks import FAIL
from physverify.stochastic.ito import check_ito_integrals


def test_ito_integrals_reject_nonfinite_samples():
    w = np.zeros((16, 1))
    i2 = np.full((16, 1, 1), np.nan)
    result = check_ito_integrals(lambda p: (w, i2, None))
    assert result.status == FAIL and "non-finite I2" in result.message


def _aoup_msd(dt, with_dt=True, T=2.0, n=4000, seed=1):
    """x' = p, p' = -p + xi: mean squared displacement at T, with its standard error."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1, 1, n)
    x = np.zeros(n)
    for _ in range(int(round(T / dt))):
        x += p * dt if with_dt else p
        p += -p * dt + np.sqrt(dt) * rng.standard_normal(n)
    return float((x ** 2).mean()), float((x ** 2).std() / np.sqrt(n))


def _moving_wall_error(tol, frozen):
    """u_t = u_xx + x cos t, u(0)=0, u(1)=sin t, exact u = x sin t; RK4 with dt ~ tol^(1/5), as an adaptive RK45 would use."""
    n = 11
    x = np.linspace(0, 1, n)
    h = x[1] - x[0]

    def F(t, y):
        d = np.zeros(n)
        d[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / h ** 2 + x[1:-1] * np.cos(t)
        return d

    steps = int(np.ceil(1 / (0.04 * tol ** 0.2)))  # stable: dt below h^2 / 2
    dt = 1 / steps
    y, t = np.zeros(n), 0.0
    for _ in range(steps):
        K, stages = [], [(0, 0.0), (0.5, 0.5), (0.5, 0.5), (1, 1.0)]
        for s, (a, c) in enumerate(stages):
            Y = y + (dt * a * K[-1] if s else 0)
            if not frozen:
                Y = Y.copy()
                Y[-1] = np.sin(t + c * dt)
            K.append(F(t + c * dt, Y))
        y = y + dt / 6 * (K[0] + 2 * K[1] + 2 * K[2] + K[3])
        t += dt
        y[-1] = np.sin(t)
    return np.abs(y - x * np.sin(t)).max()


def fine_integrals(steps, n=2000, m=2, seed=0):
    """Left-point sums on `steps` substeps of a unit interval: correct integrals whose error falls with `steps`."""
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((n, steps, m)) / np.sqrt(steps)
    W = np.zeros((n, m))
    I2 = np.zeros((n, m, m))
    I3 = np.zeros((n, m, m, m))
    for k in range(steps):
        dw = d[:, k]
        I3 += I2[:, :, :, None] * dw[:, None, None, :]
        I2 += W[:, :, None] * dw[:, None, :]
        W += dw
    return W, I2, I3


def test_ito_correct_integrals():
    res = check_ito_integrals(lambda p: fine_integrals(p), (100, 400))
    assert res.ok, res.message
    rng = np.random.default_rng(1)
    W = rng.standard_normal((20000, 1))
    I2 = ((W ** 2 - 1) / 2)[:, :, None]
    I3 = ((W ** 3 - 3 * W) / 6)[:, :, None, None]
    assert check_ito_integrals(lambda p: (W, I2, I3)).ok


def test_ito_wrong_integrals():
    def wrong(p):  # the pattern found: one index family mixed up, the same size of residual at every series length
        W, I2, I3 = fine_integrals(p)
        I3 = I3.copy()
        I3[:, 0, 1, 0] *= 0.6
        I3[:, 0, 0, 0] += 0.08 * np.random.default_rng(2).standard_normal(len(W))
        return W, I2, I3

    res = check_ito_integrals(wrong, (100, 400))
    assert res.status == "FAIL" and "isometry" in res.message and "not a truncation" in res.message


def test_ito_false_alarm_rate():
    fails = sum(not check_ito_integrals(lambda p: fine_integrals(p, seed=1000 * s + p), (100, 400)).ok for s in range(30))  # noqa: B023 (called in this iteration)
    assert fails == 0


def fine_with_time(steps, n=2000, m=2, seed=0, h=1.0):
    """Left-point sums on `steps` substeps of [0, h], with the time integrals of Kloeden and Platen eqs. 2.21-2.22."""
    rng = np.random.default_rng(seed)
    dt = h / steps
    W, I2, I3 = np.zeros((n, m)), np.zeros((n, m, m)), np.zeros((n, m, m, m))
    x = {k: np.zeros((n, m)) for k in ("I0j", "Ij0", "Ijj0", "Ij0j", "I0jj", "Ij4", "Ij5")}
    jj = np.zeros((n, m))
    for k in range(steps):
        dw = rng.standard_normal((n, m)) * np.sqrt(dt)
        t = k * dt
        x["Ij5"] += x["Ij4"] * dw  # the k-fold integrals: I_(j x k) += I_(j x k-1) dW
        x["Ij4"] += I3[:, range(m), range(m), range(m)] * dw
        x["Ijj0"] += jj * dt
        x["Ij0j"] += x["Ij0"] * dw
        x["I0jj"] += x["I0j"] * dw
        x["Ij0"] += W * dt
        x["I0j"] += t * dw
        I3 += I2[:, :, :, None] * dw[:, None, None, :]
        I2 += W[:, :, None] * dw[:, None, :]
        W += dw
        jj = I2[:, range(m), range(m)]
    return W, I2, I3, x


def test_ito_time_integrals_and_mixed_orderings():
    from physverify.stochastic.ito import check_ito_integrals
    res = check_ito_integrals(lambda p: fine_with_time(p), (100, 400))
    assert res.ok and "identities" in res.message, res.message
    res = check_ito_integrals(lambda p: fine_with_time(p, h=0.25, seed=p), (100, 400), h=0.25)
    assert res.ok, res.message
    # series lengths 16x apart: the k-fold residuals fall as 1/sqrt(p) but are noisy (heavy tails)
    fails = sum(not check_ito_integrals(lambda p: fine_with_time(p, seed=7 * s + p), (50, 800)).ok  # noqa: B023
                for s in range(20))
    assert fails == 0

    def seeded(change):
        def gen(p):
            W, I2, I3, x = fine_with_time(p)
            change(W, I2, I3, x)
            return W, I2, I3, x
        return check_ito_integrals(gen, (100, 400))

    def swap(W, I2, I3, x):  # a sign error in one term of I_abc keeps E[I^2] and the a=a=a identity
        I3[:, 1, 0, 0] *= -1

    r = seeded(swap)
    assert r.status == FAIL and "orderings" in r.message and "isometry" not in r.message, r.message

    def endpoint(W, I2, I3, x):  # I_(j,0) = int W ds approximated by h W(h)
        x["Ij0"][:] = W

    r = seeded(endpoint)
    assert r.status == FAIL and "I_(0,1) + I_(1,0) = h W_1" in r.message and "E[I_(1,0)^2]" in r.message, r.message

    def hermite(W, I2, I3, x):  # a wrong coefficient in 2.21: 6t -> 3t for k = 4
        x["Ij4"] -= 3 * (W ** 2) / 24

    r = seeded(hermite)
    assert r.status == FAIL and "I_(1 x4) = h^(4/2) He_4" in r.message, r.message

    def three(W, I2, I3, x):
        x["Ij0j"] *= 1.3

    r = seeded(three)
    assert r.status == FAIL and "W_1 I_(0,1) = 2 I_(0,1,1) + I_(1,0,1)" in r.message, r.message
    with pytest.raises(ValueError, match="unknown"):
        check_ito_integrals(lambda p: (*fine_with_time(10, n=10)[:3], {"Ixx": np.zeros((10, 2))}))
