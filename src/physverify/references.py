"""Exact reference solutions that testing public codes needed again and again.

Each one was written by hand in several adapters before it moved here (repository IDs as in
results/corpus/SUMMARY.md). All are numpy-only and vectorised where that is natural.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction

import numpy as np

# --- statistical mechanics ---------------------------------------------------------------------------


def ising2d_exact(L: int, T: float, J: float = 1.0, h: float = 0.0) -> dict:
    """Exact thermal averages of the periodic L x L Ising model by enumerating all 2^(L*L) states.

    H = -J sum_<ij> s_i s_j - h sum_i s_i, k_B = 1. Returns per-site <e>, <|m|>, <m^2>, <m^4>, the
    specific heat per site and Z. Practical up to L = 4 (65536 states); used for D04, H06, H55.
    """
    n = L * L
    if n > 20:
        raise ValueError("enumeration is limited to L*L <= 20 sites (L <= 4)")
    states = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    s = states.reshape(-1, L, L)
    bonds = np.sum(s * np.roll(s, 1, axis=1), axis=(1, 2)) + np.sum(s * np.roll(s, 1, axis=2), axis=(1, 2))
    M = s.sum(axis=(1, 2))
    E = -J * bonds - h * M
    w = np.exp(-(E - E.min()) / T)
    Z = w.sum()
    avg = lambda q: float(np.sum(w * q) / Z)  # noqa: E731
    e, e2 = avg(E) / n, avg(E**2) / n**2
    return {"e": e, "m_abs": avg(np.abs(M)) / n, "m2": avg(M**2) / n**2, "m4": avg(M**4) / n**4,
            "c": n * (e2 - e * e) / T**2, "Z": float(Z * np.exp(-E.min() / T))}


def langevin(x):
    """L(x) = coth x - 1/x, with the series near 0."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1e-3
    safe = np.where(small, 1.0, x)
    return np.where(small, x / 3 - x**3 / 45, 1 / np.tanh(safe) - 1 / safe)


def heisenberg_open_chain(N: int, J: float, T: float) -> dict:
    """Classical unit-vector Heisenberg chain with open ends, H = -J sum S_i.S_{i+1}: exact per-site
    energy and specific heat (each bond is independent). Used for H64.

    Per bond, with b = J/T (k_B = 1): U = -J L(b) and C = b^2 L'(b) = 1 - (b / sinh b)^2. b / sinh b is computed as
    2|b| e^-|b| / (1 - e^-2|b|), and 1 - (b / sinh b)^2 by its Taylor series for |b| < 0.1
    (b^2/3 - b^4/15 + 2 b^6/189 - ...), so J = 0 gives C = 0, a small b keeps its digits, and a low temperature gives C -> 1
    instead of ZeroDivisionError and OverflowError (issue #119). T must be positive."""
    if not (math.isfinite(T) and T > 0):
        raise ValueError(f"T must be positive and finite, not {T}")
    b = J / T
    e = -(N - 1) * J * float(langevin(b)) / N
    a = abs(b)
    if a < 0.1:  # 1 - (b/sinh b)^2 by its series: forming 1 - x*x lost the leading b^2/3 (C = 0 at b = 1e-9)
        u = a * a
        c1 = u * (1 / 3 - u * (1 / 15 - u * (2 / 189 - u * (1 / 675 - u * (2 / 10395 - u * 1382 / 58046625)))))
    else:
        x = 2 * a * math.exp(-a) / -math.expm1(-2 * a)  # b / sinh b
        c1 = 1 - x * x
    c = (N - 1) / N * c1
    return {"e": e, "c": c}


def geometric_brownian_motion(t, w, x0: float = 1.0, mu: float = 0.0, sigma: float = 1.0):
    """Pathwise solution of dX = mu X dt + sigma X dW for initial value x0.

    w is W(t), one Brownian value per path, with W(0) = 0.
    See Kloeden and Platen, Numerical Solution of Stochastic Differential Equations (1992).

    x0 * exp(z) is formed with _ldexp_exp, so exp(z) never under- or overflows
    before x0 is applied (issue #168): 1e300 * exp(-800) is 3.67e-48, not 0.
    sigma**2 is formed with NumPy floats, so a huge sigma gives inf instead of
    OverflowError: sigma = 1e160 gives a path of 0 at t = 1, w = 0, not a crash.

    Accurate when each term of the exponent, (mu - sigma**2/2) t and sigma w,
    is an ordinary double.
    """
    w = np.asarray(w, dtype=float)
    t = np.asarray(t, dtype=float)
    sigma_f = np.asarray(sigma, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        s2 = sigma_f * sigma_f
        z = (mu - 0.5 * s2) * t + sigma_f * w
    mx, ex = np.frexp(np.asarray(x0, dtype=float))
    return _ldexp_exp(mx, ex, z)


def ornstein_uhlenbeck_law(x0, theta: float, sigma: float, t):
    """Return (mean, variance) of dX = -theta X dt + sigma dW from deterministic x0.

    W is standard real Brownian motion. At theta = 0 the variance is sigma^2 t.
    For theta > 0 the invariant variance is sigma^2 / (2 theta).
    Euler-Maruyama instead has stationary variance sigma^2 / [theta (2 - theta dt)]
    when 0 < theta dt < 2.
    See Lord, Powell & Shardlow (2014), ch. 8, doi:10.1017/CBO9781139017329.

    A negative t raises ValueError. Intermediate steps do not overflow or underflow:
    the binary exponents of x0, sigma, theta and t are kept apart until the last step.
    """
    t = np.asarray(t, dtype=float)
    if np.any(t < 0):  # the formula would give a negative variance
        raise ValueError("t must be non-negative")
    ms, es = math.frexp(sigma)
    s2, e2 = ms * ms, 2 * es  # sigma^2 = s2 * 2**e2, never formed
    mt, et = np.frexp(t)
    et = (et + e2).astype(np.intc)  # exponent of sigma^2 t; C int, as ldexp takes on every platform
    if theta == 0 and sigma == 0:  # constant path; sigma^2 t would be 0 * inf = nan at t = inf
        return x0 + np.zeros_like(t), np.zeros_like(t)
    if theta == 0:
        with np.errstate(over="ignore", under="ignore"):  # sigma^2 t itself over- or underflows
            return x0 + np.zeros_like(t), np.ldexp(s2 * mt, et)
    with np.errstate(over="ignore", under="ignore"):
        x = theta * t  # may round to 0 or +-inf; each branch below takes those limits
    xe = _product_error(theta, t, x)  # theta t = x + xe: at |x| ~ 700 the rounding of x moves exp(x) by 1e-13
    mx, ex = np.frexp(np.asarray(x0, dtype=float))
    mean = _ldexp_exp(mx, ex, -x, -xe)
    if sigma == 0:
        return mean, np.zeros_like(t)
    mq, eq = math.frexp(theta)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # |x| <= 1: sigma^2 t (1 - exp(-2x)) / (2x), with the ratio 1 where theta t is 0
        psi = np.where(x == 0, 1.0, -np.expm1(-2 * x) / (2 * x))
        near = np.ldexp(s2 * mt * psi, et)
        # x > 1: sigma^2 (1 - exp(-2x)) / (2 theta)
        decay = np.ldexp(s2 * (-0.5 * np.expm1(-2 * x)) / mq, np.intc(e2 - eq))
        # x < -1 (theta < 0): sigma^2 exp(-2x) (1 - exp(2x)) / (2 |theta|)
        growth = _ldexp_exp(s2 * (-0.5 * np.expm1(2 * x)) / abs(mq), e2 - eq, -2 * x, -2 * xe)
    return mean, np.where(np.abs(x) <= 1, near, np.where(x > 0, decay, growth))


_LN2_HI = 6.93147180369123816490e-01  # fdlibm split of log 2: k * _LN2_HI is exact for |k| < 2**20
_LN2_LO = 1.90821492927058770002e-10


def _product_error(a: float, b, p):
    """a b - p for p = fl(a b), exact unless a b is subnormal (Dekker's product on the mantissas).

    The mantissas lie in [0.5, 1), so the split cannot overflow. Zero where p is 0 or not finite.
    """
    ma, ea = math.frexp(a)
    mb, eb = np.frexp(b)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):  # b = inf gives nan here, masked below
        hi = ma * mb
        c = 134217729.0 * ma  # 2**27 + 1
        ah = c - (c - ma)
        cb = 134217729.0 * mb
        bh = cb - (cb - mb)
        lo = ((ah * bh - hi) + ah * (mb - bh) + (ma - ah) * bh) + (ma - ah) * (mb - bh)
        err = np.ldexp(lo, (eb + ea).astype(np.intc))
    return np.where(np.isfinite(p) & (p != 0), err, 0.0)


def _ldexp_exp(m, e, z, z_lo=0.0):
    """m * 2**e * exp(z + z_lo) for m, e from frexp, with exp reduced into the binary exponent.

    z_lo is a small correction to z (the rounding error of a product), added after the reduction.

    The clip at |k| = 4400 only acts where the exact result over- or underflows anyway.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        k = np.clip(np.nan_to_num(np.round(z / _LN2_HI)), -4400, 4400)
        r = ((z - k * _LN2_HI) - k * _LN2_LO) + np.where(np.isfinite(z), z_lo, 0.0)
        scaled = np.ldexp(m + m * np.expm1(r), (e + k).astype(np.intc))  # one rounding of m exp(r), not two
    return np.where(m == 0, 0.0, scaled)


# --- diffusion and transport -------------------------------------------------------------------------


def heat_sine_mode(x, t, L: float = 1.0, kappa: float = 1.0, mode: int = 1):
    """u_t = kappa u_xx on [0, L], u = 0 at both ends, u(x, 0) = sin(mode pi x / L)."""
    k = mode * np.pi / L
    return np.exp(-kappa * k * k * t) * np.sin(k * np.asarray(x, dtype=float))


def periodic_heat_mode_law(n: int, L: float, kappa: float, sigma: float, t, a0=0):
    """Return (mean, variance) of one real mode of u_t = kappa u_xx + sigma xi on [0, L).

    For unit space-time white noise xi, each L2-orthonormal coordinate has Brownian
    amplitude sigma: 1/sqrt(L) at n = 0 and sqrt(2/L) times cos or sin(2 pi n x/L)
    at n >= 1. Its decay rate is theta = kappa (2 pi n/L)^2, and its invariant
    variance is sigma^2 / (2 theta) for theta > 0. The mean mode has mean a0
    and variance sigma^2 t. A positive theta outside the normal double range
    (above 1.8e308 or below 2.2e-308) raises ValueError, even where the moments
    themselves would be representable.

    On a uniform grid the unpropagated Brownian kick scales as sigma sqrt(dt/dx).
    On an even grid the Nyquist mode is real only, with basis (-1)^j / sqrt(L).
    See Da Prato & Zabczyk (2014), ch. 5, doi:10.1017/CBO9781107295513 and
    Lord, Powell & Shardlow (2014), chs. 8 and 10, doi:10.1017/CBO9781139017329.
    """
    if not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a non-negative integer Fourier index")
    if not (math.isfinite(L) and L > 0 and math.isfinite(kappa) and kappa >= 0):
        raise ValueError("L must be positive and kappa non-negative, both finite")
    if n == 0 or kappa == 0:
        theta = 0.0  # exact, so a huge n / L cannot turn 0 * inf into nan
    else:
        # kappa (2 pi n / L)^2 exactly, rounded once: 2 pi n or k^2 can overflow while the decay rate
        # is finite (kappa subnormal), and an int n above 1.8e308 cannot become a float
        # float() first: Fraction of a NumPy integer gave ZeroDivisionError or OverflowError
        exact = Fraction(float(kappa)) * (Fraction(2 * math.pi) * Fraction(int(n)) / Fraction(float(L))) ** 2
        try:
            theta = float(exact)
        except OverflowError:
            theta = math.inf
        if theta < sys.float_info.min:  # subnormal or 0: too few digits, and 0 drops the stationary limit
            raise ValueError("the decay rate kappa (2 pi n / L)^2 is positive but below the smallest normal double")
    if not math.isfinite(theta):
        raise ValueError("the decay rate kappa (2 pi n / L)^2 overflows")
    return ornstein_uhlenbeck_law(a0, theta, sigma, t)


def advection_diffusion_gaussian(x, t, x0: float, sigma0: float, v: float = 0.0, D: float = 0.0):
    """Gaussian of peak 1 and width sigma0 at x0, carried at speed v and spread by D on the whole line:
    sigma^2 = sigma0^2 + 2 D t, peak sigma0/sigma. Used for H25."""
    s = math.sqrt(sigma0**2 + 2 * D * t)
    return sigma0 / s * np.exp(-((np.asarray(x, dtype=float) - x0 - v * t) ** 2) / (2 * s * s))


def semi_infinite_step(x, t, alpha: float, T0: float, Ts: float):
    """Semi-infinite solid at T0, surface held at Ts from t = 0: T = Ts + (T0 - Ts) erf(x / 2 sqrt(alpha t))."""
    x = np.asarray(x, dtype=float)
    return Ts + (T0 - Ts) * np.vectorize(math.erf)(x / (2 * math.sqrt(alpha * t)))


def burgers_travelling_front(x, t, c: float, a: float, nu: float, x0: float = 0.0):
    """Exact travelling front of u_t + u u_x = nu u_xx on the whole line:

        u(x, t) = c - a tanh(a (x - c t - x0) / (2 nu)),  a > 0, nu > 0.

    The front moves at speed c without changing shape, from c + a far to the left to c - a far to the
    right, because the viscous term balances the steepening of u u_x. Source: Whitham, Linear and
    Nonlinear Waves, ch. 4. Used for issue #185.
    """
    for name, value in (("c", c), ("a", a), ("nu", nu), ("x0", x0)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, not {value}")
    if nu <= 0:
        raise ValueError(f"viscosity nu must be positive and finite, not {nu}")
    if a <= 0:
        raise ValueError(f"front amplitude a must be positive and finite, not {a}")
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    return c - a * np.tanh(a * (x - c * t - x0) / (2 * nu))


def kdv_single_soliton(x, t, c: float, x0: float = 0.0):
    """Single-soliton solution of the Korteweg-de Vries equation on the whole line:

    u(x, t) = (c / 2) sech^2((sqrt(c) / 2) (x - c t - x0)),  c > 0, solves
    u_t + 6 u u_x + u_xxx = 0. The wave has height c / 2, is centred at
    x0 + c t, and moves at speed c without changing shape. Source: Drazin and
    Johnson, Solitons: An Introduction, ch. 2. Used for issue #186.
    """
    if not (math.isfinite(c) and c > 0):
        raise ValueError(f"c must be positive and finite, not {c}")
    if not math.isfinite(x0):
        raise ValueError(f"x0 must be finite, not {x0}")
    z = (math.sqrt(c) / 2.0) * (
        np.asarray(x, dtype=float) - c * np.asarray(t, dtype=float) - x0
    )
    # sech(z) from exp(-|z|): cosh(z)**2 overflows for |z| > 355, far from the crest
    e = np.exp(-np.abs(z))
    sech = 2.0 * e / (1.0 + e * e)
    return (c / 2.0) * sech * sech


# --- wave equation -----------------------------------------------------------------------------------


def wave_standing_mode(x, t, L: float = 1.0, c: float = 1.0, mode: int = 1):
    """Standing mode of u_tt = c^2 u_xx on [0, L] with fixed ends u(0, t) = u(L, t) = 0:

        u(x, t) = sin(mode pi x / L) cos(mode pi c t / L),  u(x, 0) = sin(mode pi x / L),  u_t(x, 0) = 0.

    Source: Strauss, Partial Differential Equations, ch. 2.
    """
    if not (math.isfinite(L) and L > 0):
        raise ValueError(f"domain length L must be positive and finite, not {L}")
    if not (math.isfinite(c) and c > 0):
        raise ValueError(f"wave speed c must be positive and finite, not {c}")
    if not isinstance(mode, int) or isinstance(mode, bool) or mode < 1:
        raise ValueError(f"mode must be a positive integer, not {mode}")
    k = mode * np.pi / L
    return np.sin(k * np.asarray(x, dtype=float)) * np.cos(k * c * np.asarray(t, dtype=float))


def wave_dalembert(x, t, f, g=None, c: float = 1.0, nodes: int = 32):
    """d'Alembert's solution of u_tt = c^2 u_xx on the whole line for u(x, 0) = f(x), u_t(x, 0) = g(x):

        u(x, t) = (f(x - c t) + f(x + c t)) / 2 + (1 / (2 c)) integral_{x - c t}^{x + c t} g(s) ds.

    Both ``f`` and ``g`` are called with NumPy arrays (so vectorized functions such as ``np.cos`` avoid
    overhead), with a ``np.vectorize`` fallback if a scalar-only callable such as ``math.cos`` raises
    ``TypeError``. The velocity integral is evaluated with ``nodes``-point Gauss-Legendre quadrature
    (exact for polynomials ``g`` up to degree ``2 * nodes - 1``) and cross-checked against ``2 * nodes``;
    a ``ValueError`` is raised if the two disagree, prompting the caller to increase ``nodes``. The
    tolerance is relative to the integral of ``|g|``, so a correct result that cancels to near zero does
    not raise. The check is a heuristic: if ``g`` is much narrower than the interval ``2 c t`` divided by
    ``nodes`` (a short pulse moving far), both rules can step over it and agree on a wrong value; raise
    ``nodes`` for such ``g``.
    Source: Strauss, Partial Differential Equations, ch. 2.
    """
    if not (math.isfinite(c) and c > 0):
        raise ValueError(f"wave speed c must be positive and finite, not {c}")
    if not isinstance(nodes, int) or isinstance(nodes, bool) or nodes < 1:
        raise ValueError(f"nodes must be a positive integer, not {nodes}")
    def _eval(fn, arr: np.ndarray) -> np.ndarray:
        try:
            vals = fn(arr)
        except TypeError:
            vals = np.vectorize(fn, otypes=[float])(arr)
        return np.broadcast_to(np.asarray(vals, dtype=float), arr.shape)

    x_arr, t_arr = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(t, dtype=float))
    scalar = np.ndim(x) == 0 and np.ndim(t) == 0
    xm = x_arr - c * t_arr
    xp = x_arr + c * t_arr
    u = 0.5 * (_eval(f, xm) + _eval(f, xp))
    if g is not None:
        half = c * t_arr

        def _vel_integral(n: int) -> tuple[np.ndarray, np.ndarray]:
            xi, w = np.polynomial.legendre.leggauss(n)
            s = x_arr[..., None] + half[..., None] * xi
            gs = _eval(g, s)
            scale = np.abs(half) * np.tensordot(np.abs(gs), w, axes=([-1], [0])) / (2.0 * c)
            return half * np.tensordot(gs, w, axes=([-1], [0])) / (2.0 * c), scale

        vel_n, _ = _vel_integral(nodes)
        vel_2n, scale = _vel_integral(2 * nodes)
        # Tolerance relative to the integral of |g|, so cancellation to near zero is not a false alarm.
        if not np.all(np.abs(vel_n - vel_2n) <= 1e-10 * np.abs(vel_2n) + 1e-12 * scale):
            raise ValueError(
                f"Gauss-Legendre quadrature with nodes={nodes} did not converge against 2*nodes={2 * nodes}; "
                "increase nodes for oscillatory or wide-interval g"
            )
        u = u + vel_2n
    if scalar:
        return float(u)
    return u


# --- mechanics ---------------------------------------------------------------------------------------


def double_pendulum_acc(th1, w1, th2, w2, m1, m2, l1, l2, g=9.81):
    """Angular accelerations of a double pendulum (point masses, massless rods, angles from the downward
    vertical), from the Lagrangian mass matrix. Used for D01, E01, H03, H27."""
    d = th1 - th2
    M = np.array([[(m1 + m2) * l1**2, m2 * l1 * l2 * np.cos(d)], [m2 * l1 * l2 * np.cos(d), m2 * l2**2]])
    r = np.array([-m2 * l1 * l2 * w2**2 * np.sin(d) - (m1 + m2) * g * l1 * np.sin(th1),
                  m2 * l1 * l2 * w1**2 * np.sin(d) - m2 * g * l2 * np.sin(th2)])
    return np.linalg.solve(M, r)


def double_pendulum_energy(th1, w1, th2, w2, m1, m2, l1, l2, g=9.81):
    v1sq = (l1 * w1) ** 2
    v2sq = v1sq + (l2 * w2) ** 2 + 2 * l1 * l2 * w1 * w2 * np.cos(th1 - th2)
    return 0.5 * m1 * v1sq + 0.5 * m2 * v2sq - (m1 + m2) * g * l1 * np.cos(th1) - m2 * g * l2 * np.cos(th2)


def cantilever_tip(P: float, L: float, E: float, I: float) -> tuple[float, float]:
    """Euler-Bernoulli cantilever with an end load: tip deflection P L^3/(3EI) and rotation P L^2/(2EI)."""
    return P * L**3 / (3 * E * I), P * L**2 / (2 * E * I)


def _phi1_complex(w):
    """(exp(w) - 1) / w for complex arrays without cancellation near w = 0."""
    w = np.asarray(w, dtype=np.complex128)
    small = np.abs(w) < 1e-4
    safe = np.where(small, 1.0 + 0.0j, w)
    a, b = safe.real, safe.imag
    ea = np.exp(a)
    s_half = np.sin(0.5 * b)
    num = (np.expm1(a) - 2.0 * ea * s_half * s_half) + 1j * (ea * np.sin(b))
    direct = num / safe
    # Taylor series 1 + w/2 + w^2/6 + w^3/24 + w^4/120 + w^5/720 is accurate past float64 for |w| < 1e-4.
    series = 1.0 + w * (0.5 + w * (1.0 / 6.0 + w * (1.0 / 24.0 + w * (1.0 / 120.0 + w / 720.0))))
    return np.where(small, series, direct)


def driven_damped_oscillator(
    t,
    omega0: float,
    zeta: float,
    F: float,
    Omega: float,
    x0: float = 0.0,
    v0: float = 0.0,
):
    """Exact solution (x(t), x'(t)) of the underdamped driven harmonic oscillator

        x'' + 2 zeta omega0 x' + omega0^2 x = F cos(Omega t),  x(0) = x0, x'(0) = v0

    for 0 <= zeta < 1 and omega0 > 0, including both transient and steady state (and exact or
    near-resonant driving with zero or tiny damping without catastrophic cancellation).
    Source: Taylor, Classical Mechanics, ch. 5.
    """
    if not (math.isfinite(omega0) and omega0 > 0):
        raise ValueError(f"omega0 must be positive and finite, not {omega0}")
    if not (math.isfinite(zeta) and 0.0 <= zeta < 1.0):
        raise ValueError(f"underdamped oscillator requires 0 <= zeta < 1, not {zeta}")

    # Work in dimensionless time tau = omega0 * t and frequency ratio r = |Omega| / omega0 so
    # extreme scales (e.g. omega0 = 1e-90, F = 1e-180, t = 1e90) never underflow or overflow.
    tau = np.asarray(t, dtype=float) * omega0
    r = abs(Omega) / omega0
    f_scaled = (F / omega0) / omega0
    u0 = v0 / omega0
    s = math.sqrt((1.0 - zeta) * (1.0 + zeta))

    # Homogeneous response to initial conditions (x0, u0) in dimensionless time tau.
    decay = np.exp(-zeta * tau)
    c_s = np.cos(s * tau)
    s_s = np.sin(s * tau)
    x_ic = decay * (x0 * c_s + ((u0 + zeta * x0) / s) * s_s)
    u_ic = decay * (u0 * c_s - ((x0 + zeta * u0) / s) * s_s)

    # Zero-IC forced response via the Duhamel integral in complex form:
    #   I_pm(tau) = exp(i r tau) * tau * phi1((lambda_pm - i r) * tau),  lambda_pm = -zeta +/- i s
    #   z(tau)  = (I_+ - I_-) / (2 i s),   z'(tau) = (lambda_+ I_+ - lambda_- I_-) / (2 i s)
    # Using phi1 avoids all cancellation at and arbitrarily close to resonance (zeta -> 0, r -> 1).
    lam_p = complex(-zeta, s)
    lam_m = complex(-zeta, -s)
    e_drive = np.cos(r * tau) + 1j * np.sin(r * tau)
    i_p = e_drive * tau * _phi1_complex((lam_p - 1j * r) * tau)
    i_m = e_drive * tau * _phi1_complex((lam_m - 1j * r) * tau)
    z = (i_p - i_m) / (2j * s)
    u_forced = (lam_p * i_p - lam_m * i_m) / (2j * s)

    x = x_ic + f_scaled * z.real
    v = omega0 * (u_ic + f_scaled * u_forced.real)
    return x, v


def _as_rigid_body(w, I):
    w = np.asarray(w, dtype=float)
    I = np.asarray(I, dtype=float)
    if w.shape != (3,) or I.shape != (3,):
        raise ValueError("w and I must each be length-3 vectors")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(I)):
        raise ValueError("w and I must be finite")
    if np.any(I <= 0):
        raise ValueError(f"moments of inertia must be positive, got {I}")
    return w, I


def rigid_body_rhs(w, I):
    """Right-hand side of Euler's equations for a torque-free rigid body in the body frame.

    For principal moments of inertia I1, I2, I3 and angular velocity w = (w1, w2, w3),
        I1 w1' = (I2 - I3) w2 w3
        I2 w2' = (I3 - I1) w3 w1
        I3 w3' = (I1 - I2) w1 w2
    Source: Landau and Lifshitz, Mechanics, 3rd ed. (1976), section 36.
    """
    w, I = _as_rigid_body(w, I)
    w1, w2, w3 = w
    I1, I2, I3 = I
    return np.array([
        (I2 - I3) * w2 * w3 / I1,
        (I3 - I1) * w3 * w1 / I2,
        (I1 - I2) * w1 * w2 / I3,
    ], dtype=float)


def rigid_body_invariants(w, I):
    """Kinetic energy T and squared angular-momentum magnitude |L|^2 of a torque-free rigid body.

    For principal moments of inertia I1, I2, I3 and angular velocity w = (w1, w2, w3),
        T = (I1 w1^2 + I2 w2^2 + I3 w3^2) / 2
        L2 = (I1 w1)^2 + (I2 w2)^2 + (I3 w3)^2
    Both are constant along solutions of Euler's equations. Source: Landau and Lifshitz,
    Mechanics, 3rd ed. (1976), section 36.
    """
    w, I = _as_rigid_body(w, I)
    w1, w2, w3 = w
    I1, I2, I3 = I
    T = 0.5 * (I1 * w1 * w1 + I2 * w2 * w2 + I3 * w3 * w3)
    L2 = (I1 * w1) ** 2 + (I2 * w2) ** 2 + (I3 * w3) ** 2
    return float(T), float(L2)


def kepler_orbit(t, a: float = 1.0, e: float = 0.0, gm: float = 1.0, t0: float = 0.0):
    """Exact position and velocity (pos, vel) of a bound planar Kepler orbit at time t.

    Starts at periapsis on the +x-axis at t = t0: r(t0) = (a(1 - e), 0),
    v(t0) = (0, sqrt(gm (1 + e) / (a (1 - e)))). Solves Kepler's equation
    M = E - e sin E by Newton's method for eccentricity 0 <= e < 1.
    Returns (pos, vel) with shape (2,) for scalar t or (*t.shape, 2) for array t.
    Source: Murray and Dermott, Solar System Dynamics (1999), ch. 2.
    """
    if not (math.isfinite(a) and a > 0):
        raise ValueError(f"semi-major axis a must be positive and finite, not {a}")
    if not (math.isfinite(e) and 0.0 <= e < 1.0):
        raise ValueError(f"bound Kepler orbit requires 0 <= e < 1, not {e}")
    if not (math.isfinite(gm) and gm > 0):
        raise ValueError(f"gravitational parameter gm must be positive and finite, not {gm}")

    scalar = np.ndim(t) == 0
    t_arr = np.asarray(t, dtype=float)
    if t_arr.size == 0:
        empty = np.empty((*t_arr.shape, 2), dtype=float)
        return empty, empty.copy()

    n = math.sqrt(gm / a**3)
    M_raw = n * (t_arr - t0)
    # Only wrap when |M| > pi so tiny near-periapsis mean anomalies are not lost to M + pi - pi cancellation.
    M = np.where(np.abs(M_raw) > np.pi, (M_raw + np.pi) % (2.0 * np.pi) - np.pi, M_raw)

    if e == 0.0:
        E = M.copy()
    else:
        if e >= 0.8:
            # f(E) = E - e sin E - M is convex on [0, pi] with f(pi) >= 0,
            # so starting at sign(M) * pi guarantees monotone Newton convergence even near periapsis.
            E = np.where(M == 0.0, 0.0, np.where(M > 0.0, np.pi, -np.pi))
        else:
            E = M + e * np.sin(M)
        for _ in range(50):
            # E - sin E by its Taylor series for |E| < 1: computed directly it loses about
            # log10(6 / E^2) digits to cancellation, and that round-off in f/df exceeded the
            # stopping test below (a Newton limit cycle for e >= 0.99 and |M| ~ 1e-6..1e-3).
            # Terms through E^25 keep the truncation below 1e-26 relative at |E| = 1.
            small = np.abs(E) < 1.0
            e2 = E * E
            series = 1.0 - e2 / 420.0 * (1.0 - e2 / 506.0)
            for k in (342.0, 272.0, 210.0, 156.0, 110.0, 72.0, 42.0, 20.0):
                series = 1.0 - e2 / k * series
            e_minus_sin = np.where(small, E * e2 / 6.0 * series, E - np.sin(E))
            f = (1.0 - e) * E + e * e_minus_sin - M
            df = (1.0 - e) + 2.0 * e * np.sin(0.5 * E) ** 2
            dE = f / df
            E = E - dE
            if np.all(np.abs(dE) <= 1e-14 * np.abs(E)):
                break
        else:
            raise ValueError(f"Kepler's equation did not converge within 50 Newton iterations for e={e!r}")

    cos_e = np.cos(E)
    sin_e = np.sin(E)
    beta = math.sqrt(1.0 - e * e)
    r = a * ((1.0 - e) + 2.0 * e * np.sin(0.5 * E) ** 2)
    factor = math.sqrt(gm * a) / r

    x = a * (cos_e - e)
    y = a * beta * sin_e
    vx = -factor * sin_e
    vy = factor * beta * cos_e

    pos = np.stack([x, y], axis=-1)
    vel = np.stack([vx, vy], axis=-1)
    if scalar:
        return pos.reshape(2), vel.reshape(2)
    return pos, vel


def caputo_power(k: float, alpha: float, t):
    """Caputo derivative of order alpha > 0 of t^k (k >= 0): Gamma(k+1)/Gamma(k+1-alpha) t^(k-alpha), and 0 when k is
    an integer below ceil(alpha) (Podlubny, Fractional Differential Equations, 1999, sec. 2.4). Term by term this
    checks fractional power-series solutions (Adomian, homotopy, residual power series). Note 1/Gamma(1-alpha) is not
    0 for 0 < alpha < 1."""
    from math import ceil, gamma
    t = np.asarray(t, dtype=float)
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if float(k).is_integer() and k < ceil(alpha):
        return np.zeros_like(t)
    return gamma(k + 1) / gamma(k + 1 - alpha) * t ** (k - alpha)


# --- quantum mechanics -------------------------------------------------------------------------------


def infinite_well_energy(n, W: float, hbar: float = 1.0, m: float = 1.0):
    """E_n = n^2 pi^2 hbar^2 / (2 m W^2), n = 1, 2, ... Used for H19."""
    n = np.asarray(n, dtype=float)
    return n * n * np.pi**2 * hbar**2 / (2 * m * W * W)


def barrier_transmission(E, V: float, a: float, hbar: float = 1.0, m: float = 1.0):
    """Transmission probability through a square barrier of height V and width a (E != V). Used for H40."""
    E = np.asarray(E, dtype=float)
    k = np.sqrt(2 * m * np.abs(V - E)) / hbar * a
    s2 = np.where(E < V, np.sinh(k) ** 2, np.sin(k) ** 2)
    return 1 / (1 + V * V * s2 / (4 * E * np.abs(V - E)))


def tfim_open_ground_energy(N: int, J: float, h: float) -> float:
    """Ground energy of the open transverse-field Ising chain H = J sum Z_i Z_{i+1} + h sum X_i, from the
    free-fermion (Jordan-Wigner, Bogoliubov-de Gennes) solution; the sign of J does not matter. Used for H22."""
    A = np.zeros((N, N))
    B = np.zeros((N, N))
    np.fill_diagonal(A, 2 * h)
    for i in range(N - 1):
        A[i, i + 1] = A[i + 1, i] = J
        B[i, i + 1], B[i + 1, i] = J, -J
    eps = np.linalg.eigvalsh(np.block([[A, B], [-B, -A]]))
    return float(-0.5 * np.sum(eps[eps > 0]))


def schrodinger_levels(V, a: float, b: float, n_levels: int = 3, *, l=None, hbar: float = 1.0, m: float = 1.0,
                       n: int = 1000):
    """Lowest bound-state energies of -hbar^2/(2m) u'' + V u = E u on (a, b) with u(a) = u(b) = 0, for checking
    printed energy formulas of any potential (Hulthen, Deng-Fan, quantum wells, ...).

    With `l` given the problem is radial: u = r R(r), V gets the centrifugal term hbar^2 l(l+1)/(2 m r^2), and a may
    be 0. Second-order finite differences on n and 2n interior points, Richardson-extrapolated (error O(h^4) for
    smooth V); take b far enough out that the levels no longer change, and compare with a tolerance of about 1e-5
    relative. Independent of any formula: only the equation is used. hydrogen (V = -1/r, l = 0) gives -1/(2 k^2).
    """
    def solve(N):
        x = np.linspace(a, b, N + 2)[1:-1]
        h = (b - a) / (N + 1)
        pot = np.asarray(V(x), dtype=float) * np.ones_like(x)
        if l is not None:
            pot = pot + hbar**2 * l * (l + 1) / (2 * m * x * x)
        k = hbar**2 / (2 * m * h * h)
        H = np.diag(pot + 2 * k) - k * np.eye(N, k=1) - k * np.eye(N, k=-1)
        return np.linalg.eigvalsh(H)[:n_levels]
    e1, e2 = solve(n), solve(2 * n + 1)  # 2n+1 interior points halve h exactly
    return (4 * e2 - e1) / 3


# --- molecules ---------------------------------------------------------------------------------------


def morse_levels(v, omega_e: float, omega_e_x_e: float):
    """Morse vibrational levels above the potential minimum, G(v) = w_e (v + 1/2) - w_e x_e (v + 1/2)^2, exact for the
    potential D (1 - exp(-a (r - r_e)))^2 with D = w_e^2 / (4 w_e x_e). Used for J222, J414."""
    x = np.asarray(v, dtype=float) + 0.5
    return omega_e * x - omega_e_x_e * x * x


def morse_turning_width(E, D: float, a: float):
    """r_max - r_min of the Morse potential D (1 - exp(-a (r - r_e)))^2 at energy E (0 < E < D):
    (1/a) ln((1 + q)/(1 - q)) with q = sqrt(E/D). An RKR inversion reproduces this exactly from G(v) alone. Used for J414."""
    q = np.sqrt(np.asarray(E, dtype=float) / D)
    return np.log((1 + q) / (1 - q)) / a


# --- gravitation -------------------------------------------------------------------------------------


_QNM_FUNDAMENTAL = {  # (spin of the field, l): M omega for the n = 0 mode of a Schwarzschild black hole
    (0, 0): 0.11046 - 0.10490j, (0, 1): 0.29294 - 0.09766j, (0, 2): 0.48364 - 0.09677j,
    (2, 2): 0.37367 - 0.08896j, (2, 3): 0.59944 - 0.09270j,
}


def schwarzschild_qnm(l: int, s: int = 2) -> complex:
    """Fundamental (n = 0) quasinormal frequency M omega of a Schwarzschild black hole for a field of spin s
    (0 scalar, 2 gravitational) and multipole l; 5-digit literature values (Leaver 1985; Berti, Cardoso and
    Starinets 2009). A ringdown that matches s = 0 when the code claims gravitational waves points to the
    potential term (1 - s^2) 2M/r^3. Used for J216."""
    try:
        return _QNM_FUNDAMENTAL[(s, l)]
    except KeyError:
        raise ValueError(f"no tabulated mode for s = {s}, l = {l}; available: {sorted(_QNM_FUNDAMENTAL)}") from None


def kerr_isco(a: float, prograde: bool = True) -> float:
    """Radius of the innermost stable circular orbit of a Kerr black hole (Bardeen, Press and Teukolsky 1972), in
    units of M; a is the dimensionless spin, 0 <= a <= 1. Gives 6 at a = 0, and 1 or 9 at a = 1. Used for J116."""
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = math.sqrt(3 * a * a + z1 * z1)
    root = math.sqrt((3 - z1) * (3 + z1 + 2 * z2))
    return 3 + z2 - root if prograde else 3 + z2 + root


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0 or hi - lo <= 1e-16 * max(1.0, abs(mid)):
            return mid
        if (fm < 0) == (flo < 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def schwarzschild_deflection(b: float, nodes: int = 200) -> float:
    """Exact deflection angle (radians) of light with impact parameter b > 3 sqrt(3) M past a Schwarzschild black hole,
    G = c = M = 1: 2 int_0^{u0} du / sqrt(1/b^2 - u^2 + 2 u^3) - pi, u0 the turning point. The substitution
    u = u0 (1 - s^2) removes the endpoint singularity; Gauss-Legendre on s. Tends to 4/b. Used for J243."""
    if b <= 3 * math.sqrt(3):
        raise ValueError("b must exceed 3 sqrt(3): the photon is captured")
    g = lambda u: 1 / b**2 - u * u + 2 * u**3  # noqa: E731
    u0 = _bisect(g, 1e-15, 1 / 3)
    x, w = np.polynomial.legendre.leggauss(nodes)
    s_ = 0.5 * (x + 1)
    vals = 2 * u0 * s_ / np.sqrt(np.maximum(g(u0 * (1 - s_ * s_)), 1e-300))
    return float(2 * 0.5 * np.dot(w, vals) - math.pi)


# --- reactor physics ---------------------------------------------------------------------------------


def inhour_stable_period(rho: float, Lambda: float, beta_i, lambda_i) -> float:
    """Asymptotic (stable) reactor period in seconds from the inhour equation
    rho = w Lambda + sum_i w beta_i / (w + lambda_i): the largest root, positive for rho > 0 and in (-min lambda_i, 0)
    for rho < 0 (it tends to -1/min lambda_i, about -80 s for U-235, after a large negative step). Used for J192."""
    b = np.asarray(beta_i, dtype=float)
    lam = np.asarray(lambda_i, dtype=float)
    f = lambda w: rho - (w * Lambda + np.sum(w * b / (w + lam)))  # noqa: E731
    if rho == 0:
        return math.inf
    if rho > 0:
        hi = 1.0
        while f(hi) > 0:
            hi *= 10
        return 1 / _bisect(f, 1e-14, hi)
    return 1 / _bisect(f, -lam.min() * (1 - 1e-12), -1e-14)


# --- optics ------------------------------------------------------------------------------------------


def zernike_osa(n: int, m: int, rho, theta):
    """Zernike polynomial Z_n^m in the OSA/ANSI convention (ANSI Z80.28; Thibos et al. 2002): N R_n^|m|(rho)
    times cos(m theta) for m >= 0 and sin(|m| theta) for m < 0, with N = sqrt(2 (n + 1) / (1 + delta_m0)), so
    that the mean of Z^2 over the unit disk is 1. Noll's ordering uses the same normalisation. Two corpus repos
    needed it (L173 right, L208 normalised as sqrt(n + 1) for every m)."""
    am = abs(m)
    if n < 0 or am > n or (n - am) % 2:
        raise ValueError("Zernike indices need n >= |m| and n - |m| even")
    rho = np.asarray(rho, dtype=float)
    radial = sum((-1) ** k * math.factorial(n - k)
                 / (math.factorial(k) * math.factorial((n + am) // 2 - k) * math.factorial((n - am) // 2 - k))
                 * rho ** (n - 2 * k) for k in range((n - am) // 2 + 1))
    norm = math.sqrt(2 * (n + 1) / (1 + (m == 0)))
    return norm * radial * (np.cos(m * theta) if m >= 0 else np.sin(am * theta))


REFERENCES = {
    "ising2d_exact": "2D Ising energy, magnetisation, heat capacity by enumeration (L <= 4)",
    "heisenberg_open_chain": "classical Heisenberg open chain, energy per spin",
    "geometric_brownian_motion": "geometric Brownian motion for a given Brownian value W(t)",
    "ornstein_uhlenbeck_law": "exact Ornstein-Uhlenbeck transition mean and variance",
    "heat_sine_mode": "heat equation sine mode exp(-kappa (n pi / L)^2 t) sin(n pi x / L)",
    "periodic_heat_mode_law": "exact periodic stochastic heat-mode mean and variance",
    "advection_diffusion_gaussian": "moving, spreading Gaussian",
    "semi_infinite_step": "semi-infinite solid with a temperature step (erfc)",
    "burgers_travelling_front": "viscous Burgers travelling front c - a tanh(a (x - c t - x0) / (2 nu))",
    "kdv_single_soliton": "KdV single soliton (c/2) sech^2((sqrt(c)/2)(x - c t - x0))",
    "wave_standing_mode": "1D wave equation standing mode sin(n pi x / L) cos(n pi c t / L) on [0, L]",
    "wave_dalembert": "1D wave equation d'Alembert solution on the whole line for initial displacement f and velocity g",
    "double_pendulum_acc": "double pendulum angular accelerations (th1, w1, th2, w2 order)",
    "double_pendulum_energy": "double pendulum total energy",
    "cantilever_tip": "cantilever tip deflection and slope under an end load",
    "driven_damped_oscillator": "driven, damped harmonic oscillator x(t) and x'(t) (underdamped, 0 <= zeta < 1)",
    "rigid_body_rhs": "torque-free rigid body (Euler's equations) right-hand side in the body frame",
    "rigid_body_invariants": "torque-free rigid body kinetic energy and squared angular momentum",
    "kepler_orbit": "bound planar Kepler orbit position and velocity (0 <= e < 1) via Kepler's equation",
    "infinite_well_energy": "infinite square well levels",
    "barrier_transmission": "square-barrier transmission",
    "caputo_power": "Caputo fractional derivative of t^k, for fractional series solutions",
    "schrodinger_levels": "bound-state energies of any 1D or radial potential (finite differences, extrapolated)",
    "tfim_open_ground_energy": "open transverse-field Ising chain ground energy (free fermions)",
    "morse_levels": "Morse vibrational levels G(v)",
    "morse_turning_width": "Morse classical turning-point width at energy E",
    "schwarzschild_qnm": "Schwarzschild fundamental quasinormal frequencies (s = 0, 2)",
    "kerr_isco": "Kerr innermost stable circular orbit",
    "schwarzschild_deflection": "exact light deflection by a Schwarzschild black hole",
    "inhour_stable_period": "asymptotic reactor period from the inhour equation (either sign of rho)",
    "zernike_osa": "Zernike polynomial, OSA/ANSI normalisation (mean square 1 on the unit disk)",
}
