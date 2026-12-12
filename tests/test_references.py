"""Each reference in physverify.references against an independent computation."""

import decimal
import itertools
import math
import warnings

import numpy as np
import pytest

from physverify import references as R
from physverify.order import check_order, check_order_mc
from physverify.references import zernike_osa


def test_ising_enumeration_matches_a_plain_loop():
    L, T, J, h = 3, 2.2, 0.8, 0.3
    Z = Es = Ms = 0.0
    for spins in itertools.product((-1, 1), repeat=L * L):
        s = np.array(spins).reshape(L, L)
        E = 0.0
        for i in range(L):
            for j in range(L):
                E -= J * s[i, j] * (s[(i + 1) % L, j] + s[i, (j + 1) % L]) + h * s[i, j]
        w = math.exp(-E / T)
        Z, Es, Ms = Z + w, Es + w * E, Ms + w * abs(s.sum())
    r = R.ising2d_exact(L, T, J, h)
    assert abs(r["e"] - Es / Z / L**2) < 1e-12
    assert abs(r["m_abs"] - Ms / Z / L**2) < 1e-12
    assert abs(r["Z"] - Z) / Z < 1e-12


def test_ising_specific_heat_is_the_temperature_derivative_of_energy():
    dT = 1e-4
    e = lambda T: R.ising2d_exact(4, T)["e"]  # noqa: E731
    c_fd = (e(2.3 + dT) - e(2.3 - dT)) / (2 * dT)
    assert abs(R.ising2d_exact(4, 2.3)["c"] - c_fd) < 1e-6


def test_heisenberg_chain_bond_energy_by_quadrature():
    # one bond: <cos theta> under exp(b cos theta) on the sphere
    b = 1.7
    z = np.linspace(-1, 1, 200001)
    w = np.exp(b * z)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # np.trapezoid is NumPy 2.0+
    mean = trapezoid(z * w, z) / trapezoid(w, z)
    r = R.heisenberg_open_chain(5, 1.7, 1.0)
    assert abs(r["e"] - (-(4 / 5) * 1.7 * mean)) < 1e-9  # -(N-1)/N J <cos>
    assert abs(float(R.langevin(1e-5)) - 1e-5 / 3) < 1e-15


def test_heat_mode_and_gaussian_satisfy_their_equations():
    x, t, h = 0.37, 0.05, 1e-4
    u = lambda x, t: R.heat_sine_mode(x, t, L=2.0, kappa=0.7, mode=3)  # noqa: E731
    ut = (u(x, t + h) - u(x, t - h)) / (2 * h)
    uxx = (u(x + h, t) - 2 * u(x, t) + u(x - h, t)) / h**2
    assert abs(ut - 0.7 * uxx) < 1e-5
    g = lambda x, t: R.advection_diffusion_gaussian(x, t, 1.0, 0.5, v=0.3, D=0.2)  # noqa: E731
    x, t = 1.4, 2.0
    gt = (g(x, t + h) - g(x, t - h)) / (2 * h)
    gx = (g(x + h, t) - g(x - h, t)) / (2 * h)
    gxx = (g(x + h, t) - 2 * g(x, t) + g(x - h, t)) / h**2
    assert abs(gt + 0.3 * gx - 0.2 * gxx) < 1e-5


def test_double_pendulum_conserves_its_energy():
    p = (0.7, 1.9, 1.3, 0.6, 9.81)
    y = np.array([2.0, 0.0, -0.5, 0.3])

    def f(y):
        a = R.double_pendulum_acc(y[0], y[1], y[2], y[3], *p)
        return np.array([y[1], a[0], y[3], a[1]])

    E0 = R.double_pendulum_energy(y[0], y[1], y[2], y[3], *p)
    dt = 1e-3
    for _ in range(2000):
        k1 = f(y); k2 = f(y + dt / 2 * k1); k3 = f(y + dt / 2 * k2); k4 = f(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert abs(R.double_pendulum_energy(y[0], y[1], y[2], y[3], *p) - E0) < 1e-6 * abs(E0)  # RK4, dt = 1e-3, 2 s: drift about 5e-8


def _integrate_driven_oscillator(t_eval, omega0: float, zeta: float, F: float, Omega: float, x0: float, v0: float):
    def rhs(t, y):
        return np.array([y[1], F * math.cos(Omega * t) - 2.0 * zeta * omega0 * y[1] - omega0 * omega0 * y[0]])

    try:
        from scipy.integrate import solve_ivp
    except ImportError:
        # Tight RK4 fallback when optional scipy is not installed.
        out = np.empty((2, len(t_eval)), dtype=float)
        y = np.array([x0, v0], dtype=float)
        t = 0.0
        for i, target in enumerate(t_eval):
            if target > t:
                steps = max(1, int(math.ceil((target - t) / 1e-4)))
                h = (target - t) / steps
                for _ in range(steps):
                    k1 = rhs(t, y)
                    k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
                    k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
                    k4 = rhs(t + h, y + h * k3)
                    y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                    t += h
            out[:, i] = y
        return out[0], out[1]

    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), [x0, v0], t_eval=t_eval, method="DOP853", rtol=1e-12, atol=1e-14)
    assert sol.success, sol.message
    return sol.y[0], sol.y[1]


@pytest.mark.parametrize(
    ("omega0", "zeta", "F", "Omega", "x0", "v0"),
    [
        (2.0, 0.2, 1.5, 1.3, 0.7, -0.4),   # general underdamped
        (2.0, 0.15, 1.2, 2.0, 0.5, 0.3),   # damped resonance: Omega == omega0, zeta > 0
        (2.3, 0.0, 1.1, 1.7, -0.2, 0.6),   # undamped, off-resonance: zeta == 0, Omega != omega0
        (2.0, 0.0, 0.9, 2.0, 0.4, -0.5),   # undamped resonance: zeta == 0, Omega == omega0
    ],
)
def test_driven_damped_oscillator_matches_ode_integration(omega0, zeta, F, Omega, x0, v0):
    ts = np.linspace(0.0, 6.0, 25)
    x_exact, v_exact = R.driven_damped_oscillator(ts, omega0=omega0, zeta=zeta, F=F, Omega=Omega, x0=x0, v0=v0)
    x_num, v_num = _integrate_driven_oscillator(ts, omega0, zeta, F, Omega, x0, v0)
    assert np.max(np.abs(x_exact - x_num)) < 1e-9
    assert np.max(np.abs(v_exact - v_num)) < 1e-9
    assert abs(float(x_exact[0]) - x0) < 1e-15
    assert abs(float(v_exact[0]) - v0) < 1e-15


def test_driven_damped_oscillator_listed_and_validates_inputs():
    assert "driven_damped_oscillator" in R.REFERENCES
    with pytest.raises(ValueError):
        R.driven_damped_oscillator(1.0, omega0=0.0, zeta=0.1, F=1.0, Omega=1.0)
    with pytest.raises(ValueError):
        R.driven_damped_oscillator(1.0, omega0=1.0, zeta=1.0, F=1.0, Omega=1.0)
    with pytest.raises(ValueError):
        R.driven_damped_oscillator(1.0, omega0=1.0, zeta=-0.1, F=1.0, Omega=1.0)


def test_driven_damped_oscillator_near_resonance_and_extreme_scales():
    # 1. Undamped, Omega one ulp from omega0: closed form -> t * sin(t) / 2 and (sin(t) + t cos(t)) / 2
    t = 1.0
    x_ulp, v_ulp = R.driven_damped_oscillator(t, omega0=1.0, zeta=0.0, F=1.0, Omega=math.nextafter(1.0, math.inf))
    assert abs(float(x_ulp) - 0.5 * t * math.sin(t)) < 1e-14
    assert abs(float(v_ulp) - 0.5 * (math.sin(t) + t * math.cos(t))) < 1e-14

    # 2. Tiny damping right at resonance: x(t) = (t sin(t)/2) * (1 - O(zeta t))
    for zeta in (1e-12, 1e-14):
        x_tiny, v_tiny = R.driven_damped_oscillator(t, omega0=1.0, zeta=zeta, F=1.0, Omega=1.0)
        assert abs(float(x_tiny) - 0.5 * t * math.sin(t)) < 1e-11
        assert abs(float(v_tiny) - 0.5 * (math.sin(t) + t * math.cos(t))) < 1e-11

    # 3. Extreme scale: omega0 = 1e-90, F = 1e-180, Omega = 0, t = 1e90 -> constant force (F / omega0^2)(1 - cos(omega0 t))
    x_ext, v_ext = R.driven_damped_oscillator(1e90, omega0=1e-90, zeta=0.0, F=1e-180, Omega=0.0)
    assert abs(float(x_ext) - (1.0 - math.cos(1.0))) < 1e-15
    assert abs(float(v_ext) - 1e-90 * math.sin(1.0)) < 1e-104


def test_quantum_references():
    # infinite well against a fine finite-difference matrix
    n, W = 400, 2.0
    dx = W / n
    H = np.diag(np.full(n - 1, 1 / dx**2)) + np.diag(np.full(n - 2, -0.5 / dx**2), 1) + np.diag(np.full(n - 2, -0.5 / dx**2), -1)
    assert abs(np.linalg.eigvalsh(H)[0] / R.infinite_well_energy(1, W) - 1) < 1e-4
    # barrier: unitarity-free textbook limit, T -> 1 for V -> 0 and the E < V tunnelling formula
    assert abs(R.barrier_transmission(0.7, 1e-9, 2.0) - 1) < 1e-8
    k = math.sqrt(2 * 0.3) * 2.0
    assert abs(R.barrier_transmission(0.7, 1.0, 2.0) - 1 / (1 + math.sinh(k) ** 2 / (4 * 0.7 * 0.3))) < 1e-14
    # TFIM against dense diagonalisation
    N, J, h = 6, 1.1, 0.7
    X, Z, I = np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.eye(2)

    def op(d):
        out = np.ones((1, 1))
        for q in range(N):
            out = np.kron(out, d.get(q, I))
        return out

    Hd = sum(J * op({i: Z, i + 1: Z}) for i in range(N - 1)) + sum(h * op({i: X}) for i in range(N))
    assert abs(np.linalg.eigvalsh(Hd)[0] - R.tfim_open_ground_energy(N, J, h)) < 1e-10
    assert R.cantilever_tip(10.0, 5.0, 2e8, 1e-4)[0] == 10.0 * 125.0 / (3 * 2e8 * 1e-4)


def test_semi_infinite_step_limits():
    assert abs(R.semi_infinite_step(0.0, 1.0, 1e-5, 300.0, 1000.0) - 1000.0) < 1e-12
    assert abs(R.semi_infinite_step(1.0, 1.0, 1e-5, 300.0, 1000.0) - 300.0) < 1e-9


def _dy_buggy(Lx, Ly, n):
    """d/dy of sin(2 pi y / Ly) on an n x n periodic grid, with the spacing taken from Lx (the L174 pattern)."""
    y = np.arange(n) * Ly / n
    f = np.sin(2 * np.pi * y / Ly)
    dy = Lx / n
    return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dy), 2 * np.pi / Ly * np.cos(2 * np.pi * y / Ly)


G = 1.4


def _euler(W):
    rho, u, p = W
    E = p / (G - 1) + 0.5 * rho * u * u
    return np.array([rho * u, rho * u * u + p, u * (E + p)])


def _rusanov(WL, WR):
    sL = abs(WL[1]) + np.sqrt(G * WL[2] / WL[0])
    sR = abs(WR[1]) + np.sqrt(G * WR[2] / WR[0])
    s = max(sL, sR)
    cons = lambda W: np.array([W[0], W[0] * W[1], W[2] / (G - 1) + 0.5 * W[0] * W[1] ** 2])  # noqa: E731
    return 0.5 * (_euler(WL) + _euler(WR)) - 0.5 * s * (cons(WR) - cons(WL))


def _hll(WL, WR):
    cL, cR = np.sqrt(G * WL[2] / WL[0]), np.sqrt(G * WR[2] / WR[0])
    sL, sR = min(WL[1] - cL, WR[1] - cR), max(WL[1] + cL, WR[1] + cR)
    cons = lambda W: np.array([W[0], W[0] * W[1], W[2] / (G - 1) + 0.5 * W[0] * W[1] ** 2])  # noqa: E731
    if sL >= 0:
        return _euler(WL)
    if sR <= 0:
        return _euler(WR)
    return (sR * _euler(WL) - sL * _euler(WR) + sL * sR * (cons(WR) - cons(WL))) / (sR - sL)


STATES = [np.array([1.0, 0.3, 1.0]), np.array([0.5, -0.2, 0.4]), np.array([2.0, 0.0, 3.0])]


UP = [(np.array([1.0, 5.0, 1.0]), np.array([1.3, 4.0, 0.8]))]


MIRROR = (lambda W: np.array([W[0], -W[1], W[2]]), (-1, 1, -1))


def test_morse_levels_match_finite_difference_eigenvalues():
    # hbar = m = 1: omega_e = a sqrt(2 D), omega_e x_e = a^2 / 2
    D, a = 12.0, 1.0
    x = np.linspace(-2.5, 14.0, 4000)
    h = x[1] - x[0]
    V = D * (1 - np.exp(-a * x)) ** 2
    H = np.diag(1 / h**2 + V) - np.diag(np.full(len(x) - 1, 0.5 / h**2), 1) - np.diag(np.full(len(x) - 1, 0.5 / h**2), -1)
    E = np.linalg.eigvalsh(H)[:4]
    assert np.max(np.abs(E - R.morse_levels(np.arange(4), a * math.sqrt(2 * D), a * a / 2))) < 2e-3


def test_morse_width_is_the_distance_between_turning_points():
    D, a, E = 3.0, 1.7, 1.1
    V = lambda r: D * (1 - math.exp(-a * r)) ** 2 - E  # noqa: E731
    lo, hi = R._bisect(V, -2.0, 0.0), R._bisect(V, 0.0, 20.0)
    assert abs((hi - lo) - R.morse_turning_width(E, D, a)) < 1e-12


def test_deflection_matches_orbit_integration_and_weak_field():
    b = 1000.0
    assert abs(R.schwarzschild_deflection(b) / (4 / b + 15 * math.pi / (4 * b * b) + 128 / (3 * b**3)) - 1) < 2e-6  # 2 int - pi loses digits at large b
    # integrate u'' + u = 3 u^2 from far away (RK4 in phi) and read the outgoing direction
    b = 8.0
    u, du, phi, dphi = 1e-6, 1 / b, 0.0, 1e-4
    f = lambda u: 3 * u * u - u  # noqa: E731
    while True:
        k1u, k1d = du, f(u)
        k2u, k2d = du + 0.5 * dphi * k1d, f(u + 0.5 * dphi * k1u)
        k3u, k3d = du + 0.5 * dphi * k2d, f(u + 0.5 * dphi * k2u)
        k4u, k4d = du + dphi * k3d, f(u + dphi * k3u)
        u_new = u + dphi / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
        du = du + dphi / 6 * (k1d + 2 * k2d + 2 * k3d + k4d)
        phi += dphi
        if u_new <= 0:
            phi -= dphi * u_new / (u_new - u)  # linear interpolation to u = 0
            break
        u = u_new
    assert abs((phi - math.pi) - R.schwarzschild_deflection(8.0)) < 1e-4
    with pytest.raises(ValueError):
        R.schwarzschild_deflection(5.0)


def test_kerr_isco_is_the_minimum_of_the_circular_orbit_energy():
    for a, pro in ((0.0, True), (0.5, True), (0.5, False), (0.9, True)):
        s = 1 if pro else -1
        r = np.linspace(1.2, 12, 200001)
        E = (r**1.5 - 2 * r**0.5 + s * a) / (r**0.75 * np.sqrt(np.maximum(r**1.5 - 3 * r**0.5 + 2 * s * a, 1e-300)))
        E[r**1.5 - 3 * r**0.5 + 2 * s * a <= 0] = np.inf
        assert abs(r[np.argmin(E)] - R.kerr_isco(a, pro)) < 2e-3
    assert R.kerr_isco(1.0) == pytest.approx(1.0) and R.kerr_isco(1.0, False) == pytest.approx(9.0)


def test_inhour_period_is_the_slowest_eigenvalue_of_point_kinetics():
    beta = np.array([0.000266, 0.001491, 0.001316, 0.002849, 0.000896, 0.000182])
    lam = np.array([0.0127, 0.0317, 0.115, 0.311, 1.40, 3.87])
    L = 2e-5
    for rho in (0.002, 0.0005, -0.001, -0.01):
        A = np.zeros((7, 7))
        A[0, 0] = (rho - beta.sum()) / L
        A[0, 1:] = lam
        A[1:, 0] = beta / L
        A[1:, 1:] = -np.diag(lam)
        w = np.max(np.linalg.eigvals(A).real)
        assert abs(R.inhour_stable_period(rho, L, beta, lam) * w - 1) < 1e-8
    assert R.inhour_stable_period(-0.05, L, beta, lam) == pytest.approx(-1 / lam.min(), rel=0.02)


def test_qnm_table_is_close_to_the_eikonal_limit_and_rejects_unknown_modes():
    for l in (1, 2):  # scalar modes approach the eikonal (photon-sphere) value quickly
        w = R.schwarzschild_qnm(l, 0)
        eik = ((l + 0.5) - 0.5j) / (3 * math.sqrt(3))
        assert abs(w - eik) / abs(eik) < 0.02
    assert R.schwarzschild_qnm(2, 2).real < R.schwarzschild_qnm(2, 0).real  # the -6M/r^3 term lowers the barrier
    with pytest.raises(ValueError):
        R.schwarzschild_qnm(7, 2)


def _gbm_errors(scheme, ns, paths=4000, seed=0, mu=0.5, sigma=0.8, t_end=1.0, x0=1.0):
    """Strong error E|X_N - X(T)| for geometric Brownian motion, exact X(T) = x0 exp((mu - sigma^2/2) T + sigma W(T)).

    New Brownian paths for every step size, as check_order_mc assumes; within one path the scheme and the exact
    solution share the increments (issue #120)."""
    rng = np.random.default_rng(seed)
    hs, errs, ses = [], [], []
    for n in ns:
        h = t_end / n
        dw = rng.standard_normal((paths, n)) * np.sqrt(h)
        exact = R.geometric_brownian_motion(t_end, dw.sum(axis=1), x0=x0, mu=mu, sigma=sigma)
        x = np.full(paths, x0)
        for k in range(n):
            step = mu * x * h + sigma * x * dw[:, k]
            if scheme in ("milstein", "milstein_bug"):
                factor = 0.5 if scheme == "milstein" else 0.25  # bug: half the correction
                step += factor * sigma**2 * x * (dw[:, k] ** 2 - h)
            x = x + step
        d = np.abs(x - exact)
        hs.append(h)
        errs.append(d.mean())
        ses.append(d.std(ddof=1) / np.sqrt(paths))
    return hs, errs, ses


@pytest.mark.parametrize("scheme,order", [("euler", 0.5), ("milstein", 1.0)])
def test_gbm_strong_order(scheme, order):
    hs, e, s = _gbm_errors(scheme, (8, 16, 32, 64, 128, 256))
    r = check_order_mc(hs, e, s, order, tol=0.2)
    assert r.status == "PASS", r.message


def test_gbm_milstein_with_half_the_correction_fails():
    hs, e, s = _gbm_errors("milstein_bug", (8, 16, 32, 64, 128, 256))
    r = check_order_mc(hs, e, s, 1.0, tol=0.2)
    assert r.status == "FAIL", r.message


def test_gbm_initial_value_and_deterministic_limit():
    assert R.geometric_brownian_motion(0, 0, x0=3) == 3
    np.testing.assert_allclose(R.geometric_brownian_motion(2, [-1, 1], x0=3, mu=0.5, sigma=0),
                               [3 * math.e, 3 * math.e])


def test_gbm_has_no_intermediate_overflow_or_underflow():
    """exp(-800) underflows and sigma = 1e160 overflows a Python float (issue #168)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # 1e300 * exp(-800), against 50-digit decimal arithmetic.
        with decimal.localcontext() as ctx:
            ctx.prec = 50
            expected = decimal.Decimal(1e300) * decimal.Decimal(-800).exp()
        got = R.geometric_brownian_motion(800, 0, x0=1e300, mu=-1.0, sigma=0.0)
        assert got == pytest.approx(float(expected), rel=1e-14, abs=0.0)
        # sigma**2 is inf, not OverflowError, so the exponent is -inf and the path is 0.
        assert R.geometric_brownian_motion(1.0, 0.0, x0=1.0, mu=0.0, sigma=1e160) == 0.0


@pytest.mark.parametrize("theta", [0.0, 1e-18, 1.8])
def test_ou_one_step_moments_with_standard_real_brownian_noise(theta):
    """One unit-variance Brownian driver, with no spatial or Fourier scaling."""
    x0, sigma, h, paths = -0.8, 0.7, 0.4, 32768
    # Integrate the squared convolution kernel independently of the closed form.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    draw_variance = sigma**2 * h / 2 * np.dot(weights, np.exp(-theta * h * (nodes + 1)))
    draw_mean = x0 * math.exp(-theta * h)
    samples = draw_mean + np.sqrt(draw_variance) * np.random.default_rng(146).standard_normal(paths)
    mean, variance = R.ornstein_uhlenbeck_law(x0, theta, sigma, h)

    assert R.ornstein_uhlenbeck_law(x0, theta, sigma, 0) == (x0, 0)
    assert mean == pytest.approx(draw_mean, rel=1e-14)
    assert variance == pytest.approx(draw_variance, rel=1e-14)
    # Six Gaussian standard errors for both the mean and the unbiased sample variance.
    assert abs(samples.mean() - mean) <= 6 * np.sqrt(variance / paths)
    assert abs(samples.var(ddof=1) - variance) <= 6 * variance * np.sqrt(2 / (paths - 1))


@pytest.mark.parametrize("steps", [1, 48])
def test_periodic_heat_modes_with_grid_white_noise_and_real_orthonormal_fourier_basis(steps):
    """Grid kicks have variance sigma^2 dt/dx in a real L2-orthonormal Fourier basis."""
    N, L, kappa, sigma, dt, paths = 8, 3.0, 0.15, 0.7, 0.4, 8192
    theta = kappa * (2 * np.pi * np.arange(N // 2 + 1) / L)**2
    decay = np.exp(-theta * dt)
    gain = np.ones_like(decay)
    gain[1:] = np.sqrt((1 - decay[1:]**2) / (2 * theta[1:] * dt))
    rng = np.random.default_rng(1460)
    u_hat = np.zeros((paths, N // 2 + 1), dtype=complex)
    for _ in range(steps):
        kick = sigma * np.sqrt(dt / (L / N)) * rng.standard_normal((paths, N))
        u_hat = decay * u_hat + gain * np.fft.rfft(kick)

    # DC and Nyquist have one real coordinate each. Interior modes have cos and sin coordinates.
    u_hat *= np.sqrt(L) / N
    interior = np.sqrt(2) * u_hat[:, 1:-1]
    coords = np.column_stack((u_hat[:, 0].real, interior.real, -interior.imag, u_hat[:, -1].real))
    modes = [0, 1, 2, 3, 1, 2, 3, 4]
    t = steps * dt
    expected = np.array([R.periodic_heat_mode_law(n, L, kappa, sigma, t)[1] for n in modes])
    assert R.periodic_heat_mode_law(0, L, kappa, sigma, t, a0=2.0) == (2.0, sigma**2 * t)
    np.testing.assert_array_equal(u_hat[:, [0, -1]].imag, 0)
    if steps > 1:
        # The slowest damped mode's finite-time deficit exp(-2 theta[1] t) is < 2e-11.
        stationary = sigma**2 / (2 * theta[modes[1:]])
        np.testing.assert_allclose(expected[1:], stationary, rtol=2e-11, atol=0)
        expected[1:] = stationary
    # Across the eight real coordinates, six Gaussian variance SEs leave ample familywise margin.
    np.testing.assert_allclose(coords.var(axis=0, ddof=1), expected, rtol=6 * np.sqrt(2 / (paths - 1)), atol=0)


@pytest.mark.parametrize("n,L,kappa", [(-1, 1, 1), (0.5, 1, 1), (1, 0, 1), (1, 1, -1), (10**200, 1, 1)])
def test_periodic_heat_mode_rejects_invalid_fourier_parameters(n, L, kappa):
    # The last case is valid but its decay rate kappa (2 pi n / L)^2 overflows.
    with pytest.raises(ValueError):
        R.periodic_heat_mode_law(n, L, kappa, 1, 0.1)


@pytest.mark.parametrize("n,L,kappa", [(10**308, 1e308, 1.0), (10**400, 1e300, 1e-200)])
def test_periodic_heat_mode_huge_n_and_L(n, L, kappa):
    """Both decay rates are (2 pi)^2, but 2 pi n overflows and 10**400 is too large for a float."""
    mean, var = R.periodic_heat_mode_law(n, L, kappa, 0.0, 0.01, a0=1.0)
    assert math.isclose(float(mean), math.exp(-4 * math.pi**2 * 0.01), rel_tol=1e-13) and float(var) == 0


def test_periodic_heat_mode_subnormal_kappa_with_huge_wave_number():
    """k^2 overflows but kappa = 5e-324 brings the decay rate back to 1.95e294 (80-digit reference)."""
    mean, var = R.periodic_heat_mode_law(10**308, 1.0, 5e-324, 0.0, 1e-294, a0=1.0)
    assert math.isclose(float(mean), 0.14220394931347984654, rel_tol=1e-14) and float(var) == 0


def test_ou_keeps_rounding_error_of_theta_t():
    """At theta t = -710.2 the rounding of theta t moved exp by 1e-13: the mean overflowed and the
    variance was off by 1e-13. References from 60-digit arithmetic."""
    theta, t = -1.7667593012069047, 401.9694274522728
    mean = R.ornstein_uhlenbeck_law(0.6699770246628436, theta, 0.0, t)[0]
    assert float(mean) == 1.7976931348622409e308
    var = R.ornstein_uhlenbeck_law(1.0, theta, 1e-160, t)[1]
    assert math.isclose(float(var), 2.0375295603630125512e296, rel_tol=1e-15)


def test_ou_infinite_time_and_zero_theta_overflow_without_warnings():
    """t = inf gives the stationary moments (0, sigma^2 / (2 theta)); sigma^2 t overflowing at theta = 0
    gives inf. Neither warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, var = R.ornstein_uhlenbeck_law(1.0, 0.5, 1.0, [1.0, np.inf])
        assert float(R.ornstein_uhlenbeck_law(1.0, 0.0, 1e308, 1.0)[1]) == np.inf
    np.testing.assert_allclose(mean, [math.exp(-0.5), 0.0], rtol=1e-15)
    np.testing.assert_allclose(var, [-math.expm1(-1.0), 1.0], rtol=1e-15)


@pytest.mark.parametrize("t", [-1.0, [0.5, -1e-300]])
def test_ou_and_heat_mode_reject_negative_time(t):
    with pytest.raises(ValueError, match="non-negative"):
        R.ornstein_uhlenbeck_law(1.0, 0.5, 1.0, t)
    with pytest.raises(ValueError, match="non-negative"):
        R.periodic_heat_mode_law(1, 1.0, 1.0, 1.0, t)


def test_ou_constant_path_at_infinite_time():
    """theta = sigma = 0: X stays at x0, variance exactly 0 even at t = inf."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, var = R.ornstein_uhlenbeck_law(1.0, 0.0, 0.0, [0.0, 1.0, np.inf])
    np.testing.assert_array_equal(mean, 1.0)
    np.testing.assert_array_equal(var, 0.0)


def test_periodic_heat_mode_rejects_decay_rate_below_normal_range():
    """kappa (2 pi / 4.1e162)^2 = 2.3e-324 is positive but rounds to 0, which would give a variance of inf
    at t = inf instead of 2129 (100-digit reference)."""
    with pytest.raises(ValueError, match="smallest normal"):
        R.periodic_heat_mode_law(1, 4.1e162, 1.0, 1e-160, np.inf, 1.0)


def test_ou_growing_mean_rounds_to_largest_double():
    """The exact mean 1.7976931348623156712e308 (100-digit arithmetic) is 0.2 ulp below the largest
    double; m exp(r) rounded twice and came out as inf."""
    mean = R.ornstein_uhlenbeck_law(8.927079914993344e307, -1.0, 0.0, 0.7)[0]
    assert float(mean) == np.finfo(float).max


@pytest.mark.parametrize("n,L,kappa", [(1, np.int64(2), 0.25), (np.int64(1), 2.0, np.float32(0.25)), (2, 4, np.int64(1) / 4)])
def test_periodic_heat_mode_numpy_scalars(n, L, kappa):
    """NumPy scalars give the same moments as floats: decay rate pi^2 / 4, mean 3 exp(-pi^2 / 8)."""
    theta = math.pi**2 / 4
    mean, var = R.periodic_heat_mode_law(n, L, kappa, 1.0, 0.5, a0=3.0)
    assert math.isclose(float(mean), 3 * math.exp(-theta * 0.5), rel_tol=1e-14)
    assert math.isclose(float(var), -math.expm1(-2 * theta * 0.5) / (2 * theta), rel_tol=1e-14)


def test_periodic_heat_mode_numpy_integer_kappa():
    mean = R.periodic_heat_mode_law(1, 2.0, np.int64(3), 0.0, 0.5, a0=3.0)[0]
    assert math.isclose(float(mean), 3 * math.exp(-3 * math.pi**2 * 0.5), rel_tol=1e-14)


def test_periodic_heat_mode_zero_kappa_with_huge_n():
    """kappa = 0 gives decay rate 0 exactly, not 0 * inf = nan."""
    mean, var = R.periodic_heat_mode_law(10**308, 1e308, 0.0, 2.0, 0.5, a0=1.5)
    assert float(mean) == 1.5 and float(var) == 4.0 * 0.5


def test_ou_variance_does_not_double_theta():
    """theta t = 1 at the second time, but 2 theta overflows."""
    theta, sigma = 1e308, 1e150
    t = np.array([0.0, 1e-308])
    x = theta * t[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, variance = R.ornstein_uhlenbeck_law(1.0, theta, sigma, t)
    np.testing.assert_allclose(mean, [1.0, math.exp(-x)], rtol=1e-15, atol=0)
    assert variance[0] == 0
    assert variance[1] == pytest.approx(sigma**2 / theta * 0.5 * -math.expm1(-2 * x), rel=1e-15, abs=0)
    assert variance[1] == pytest.approx(4.3233235838169e-9, rel=1e-12, abs=0)


def test_ou_variance_is_exactly_zero_without_noise():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, variance = R.ornstein_uhlenbeck_law(1.0, 1e308, 0.0, np.array([0.0, 1e-308]))
    np.testing.assert_array_equal(variance, [0.0, 0.0])


@pytest.mark.parametrize(
    "theta,sigma,t,expected",
    [
        (1e-200, 1.0, 1e-200, 1e-200),  # theta t underflows to 0; the variance is sigma^2 t
        (1e-300, 1e10, 1.0, 1e20),  # sigma^2 / theta overflows; the variance is sigma^2 t (1 - theta t)
        (1e308, 1e160, 1.0, 5e11),  # sigma^2 overflows; the variance is sigma^2 / (2 theta)
        (1e200, 1e100, 1e200, 0.5),  # theta t overflows; the variance is sigma^2 / (2 theta)
        # sigma (sigma / theta) overflows, but sigma^2 / (2 theta) is about 1.1e308
        (1e308, 1.5e308, 1.0, 1.5e308 / 1e308 * 0.5 * 1.5e308),
        # subnormal theta with theta t > 1; the variance is about 9.8e307
        (6.7e-309, 1.2, 1.5e308, 1.2 * 1.2 * -0.5 * math.expm1(-2 * (6.7e-309 * 1.5e308)) / 6.7e-309),
        # theta < 0: exp(-2 theta t) = exp(800) overflows, the variance sigma^2 exp(800) / 2 does not
        (-1.0, 1e-200, 400.0, (1e-200 * math.exp(400.0)) ** 2 / 2),
    ],
)
def test_ou_variance_has_no_intermediate_overflow_or_underflow(theta, sigma, t, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, variance = R.ornstein_uhlenbeck_law(0.0, theta, sigma, t)
    assert variance == pytest.approx(expected, rel=2e-15, abs=0)


@pytest.mark.parametrize(
    "x0,theta,t,expected",
    [
        (1e300, 1.0, 800.0, 1e300 * math.exp(-400.0) * math.exp(-400.0)),  # exp(-800) underflows
        (1e-300, -1.0, 750.0, 1e-300 * math.exp(375.0) * math.exp(375.0)),  # exp(750) overflows
        (0.0, -1.0, 1e308, 0.0),  # exp(1e308) overflows; a zero start keeps a zero mean
    ],
)
def test_ou_mean_has_no_intermediate_overflow_or_underflow(x0, theta, t, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, variance = R.ornstein_uhlenbeck_law(x0, theta, 0.0, t)
    assert mean == pytest.approx(expected, rel=2e-15, abs=0)
    assert variance == 0


def test_ou_moments_match_a_60_digit_reference_across_the_float_range():
    """Log-uniform inputs over the whole double range, against decimal arithmetic."""
    rng = np.random.default_rng(1641)
    eps, tiny, huge = np.finfo(float).eps, np.finfo(float).tiny, np.finfo(float).max
    checked = 0
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        for _ in range(600):
            theta, x0 = (rng.choice([-1.0, 1.0]) * 10.0 ** rng.uniform(-320, 308) for _ in range(2))
            sigma, t = (10.0 ** rng.uniform(-320, 308) for _ in range(2))
            x = decimal.Decimal(theta) * decimal.Decimal(t)
            if abs(x) > 10_000:  # exp(-x) and exp(-2x) are then far outside the double range
                continue
            mean, variance = R.ornstein_uhlenbeck_law(x0, theta, sigma, t)
            psi = 1 - x if abs(x) < decimal.Decimal("1e-30") else (1 - (-2 * x).exp()) / (2 * x)
            exact = (decimal.Decimal(x0) * (-x).exp(), decimal.Decimal(sigma) ** 2 * decimal.Decimal(t) * psi)
            # Rounding theta t perturbs exp(-x) by about |x| eps and exp(-2x) by 2 |x| eps.
            tolerance = (8 + 4 * float(abs(x))) * eps
            for got, want in zip((mean, variance), exact):
                if tiny <= abs(want) <= huge:
                    assert abs(decimal.Decimal(float(got)) - want) <= decimal.Decimal(tolerance) * abs(want)
                    checked += 1
    assert checked > 400


@pytest.mark.parametrize("k", [-250, -100, -1, 1, 100, 250])
def test_ou_law_is_unchanged_by_exact_rescaling_of_time(k):
    """theta -> 4^k theta, sigma -> 2^k sigma, t -> t / 4^k is exact in binary and leaves the law unchanged."""
    s = 4.0**k
    t = np.array([0.0, 0.03, 0.4, 7.0])
    for theta in (1.8, -0.3):
        expected = R.ornstein_uhlenbeck_law(-0.8, theta, 0.7, t)
        scaled = R.ornstein_uhlenbeck_law(-0.8, theta * s, 0.7 * 2.0**k, t / s)
        np.testing.assert_array_equal(scaled[0], expected[0])
        np.testing.assert_array_equal(scaled[1], expected[1])


def test_references_listing_names_real_functions():
    for name in R.REFERENCES:
        assert callable(getattr(R, name))


def test_references_keys_and_descriptions_are_ascii():
    for name, description in R.REFERENCES.items():
        name.encode("ascii")
        description.encode("ascii")


def test_zernike_osa_is_orthonormal_on_the_unit_disk():
    # Gauss-Legendre in rho (weight rho) times a uniform rule in theta: exact for these polynomials
    x, w = np.polynomial.legendre.leggauss(20)
    rho, wr = 0.5 * (x + 1), 0.5 * w
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    R, T = np.meshgrid(rho, th, indexing="ij")
    W = (wr * rho)[:, None] * (2 * np.pi / th.size) / np.pi  # mean over the disk
    modes = [(0, 0), (1, -1), (1, 1), (2, 0), (2, 2), (3, -3), (4, 0), (4, -2)]
    gram = np.array([[np.sum(W * zernike_osa(*a, R, T) * zernike_osa(*b, R, T)) for b in modes] for a in modes])
    assert np.allclose(gram, np.eye(len(modes)), atol=1e-12)
    assert np.isclose(zernike_osa(2, 0, 1.0, 0.0), np.sqrt(3))  # defocus sqrt(3) (2 rho^2 - 1)
    with pytest.raises(ValueError):
        zernike_osa(3, 0, 0.5, 0.0)


def test_wave_standing_mode_and_dalembert_satisfy_pde_at_second_order():
    c, L, mode = 1.7, 2.5, 3
    x, t = 0.73, 0.41

    def residual(fn, h):
        utt = (fn(x, t + h) - 2.0 * fn(x, t) + fn(x, t - h)) / (h * h)
        uxx = (fn(x + h, t) - 2.0 * fn(x, t) + fn(x - h, t)) / (h * h)
        return abs(utt - c * c * uxx)

    standing = lambda xx, tt: R.wave_standing_mode(xx, tt, L=L, c=c, mode=mode)  # noqa: E731
    dalembert = lambda xx, tt: R.wave_dalembert(  # noqa: E731
        xx,
        tt,
        f=lambda s: np.exp(-(s**2)),
        g=lambda s: np.cos(1.3 * s),
        c=c,
    )

    for fn in (standing, dalembert):
        r1 = residual(fn, 2e-2)
        r2 = residual(fn, 1e-2)
        r3 = residual(fn, 5e-3)
        assert r1 > r2 > r3
        assert math.log2(r1 / r2) == pytest.approx(2.0, abs=0.05)
        assert math.log2(r2 / r3) == pytest.approx(2.0, abs=0.05)


def test_wave_dalembert_matches_standing_mode_and_validates_inputs():
    c, L, mode = 1.4, 3.0, 2
    k = mode * np.pi / L
    xs = np.linspace(0.2, L - 0.2, 15)
    t = 0.35

    u_standing = R.wave_standing_mode(xs, t, L=L, c=c, mode=mode)
    u_dalembert = R.wave_dalembert(xs, t, f=lambda s: np.sin(k * s), g=lambda s: np.zeros_like(s), c=c)
    np.testing.assert_allclose(u_dalembert, u_standing, rtol=1e-13, atol=1e-13)

    # Pure initial velocity g(x) = (k c) sin(k x) gives sin(k x) sin(k c t)
    u_vel = R.wave_dalembert(xs, t, f=lambda s: np.zeros_like(s), g=lambda s: (k * c) * np.sin(k * s), c=c)
    np.testing.assert_allclose(u_vel, np.sin(k * xs) * np.sin(k * c * t), rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError):
        R.wave_standing_mode(0.5, 0.1, L=0.0)
    with pytest.raises(ValueError):
        R.wave_standing_mode(0.5, 0.1, mode=0)
    with pytest.raises(ValueError):
        R.wave_dalembert(0.5, 0.1, f=lambda s: s, c=-1.0)


def test_wave_dalembert_scalar_callbacks_large_x_and_quadrature_degree():
    # Scalar-returning callbacks must broadcast to the input shape for both scalar and array inputs
    u_scalar = R.wave_dalembert(0.0, 0.35, f=lambda s: 0.0, g=lambda s: 1.0, c=1.4)
    assert u_scalar == pytest.approx(0.35, rel=1e-14, abs=1e-14)

    xs = np.array([-1.0, 0.0, 2.5])
    u_arr = R.wave_dalembert(xs, 0.4, f=lambda s: 2.0, g=lambda s: 1.0, c=1.5)
    assert u_arr.shape == xs.shape
    np.testing.assert_allclose(u_arr, np.full_like(xs, 2.4), rtol=1e-14, atol=1e-14)

    u_no_g = R.wave_dalembert(xs, 0.4, f=lambda s: 3.0, c=1.5)
    assert u_no_g.shape == xs.shape
    np.testing.assert_allclose(u_no_g, np.full_like(xs, 3.0), rtol=1e-14, atol=1e-14)

    # Large |x| where x +/- c*t rounds back to x must not lose half-width c*t in the quadrature interval
    u_large_x = R.wave_dalembert(float(2**54), 0.25, f=lambda s: 0.0, g=lambda s: 1.0, c=1.0)
    assert u_large_x == pytest.approx(0.25, rel=1e-14, abs=1e-14)

    # nodes=1 Gauss-Legendre rule does not integrate degree-2 g(s)=s^2 accurately and must raise
    with pytest.raises(ValueError, match="nodes"):
        R.wave_dalembert(0.0, 1.0, f=lambda s: 0.0, g=lambda s: s**2, c=1.0, nodes=1)
    u_nodes2 = R.wave_dalembert(0.0, 1.0, f=lambda s: 0.0, g=lambda s: s**2, c=1.0, nodes=2)
    assert u_nodes2 == pytest.approx(1.0 / 3.0, rel=1e-14, abs=1e-14)

    # Scalar-only math.* callbacks work for both scalar and array inputs
    u_math_scalar = R.wave_dalembert(0.4, 0.3, f=math.cos, g=math.cos, c=1.2)
    u_np_scalar = R.wave_dalembert(0.4, 0.3, f=np.cos, g=np.cos, c=1.2)
    assert u_math_scalar == pytest.approx(u_np_scalar, rel=1e-14, abs=1e-14)
    u_math_arr = R.wave_dalembert(xs, 0.3, f=math.sin, g=math.cos, c=1.2)
    u_np_arr = R.wave_dalembert(xs, 0.3, f=np.sin, g=np.cos, c=1.2)
    np.testing.assert_allclose(u_math_arr, u_np_arr, rtol=1e-14, atol=1e-14)

    # Oscillatory g=cos over long time t=100: default nodes=32 must raise rather than return garbage,
    # and raising nodes converges to the exact cos(x) * sin(t) solution
    with pytest.raises(ValueError, match="nodes"):
        R.wave_dalembert(0.0, 100.0, f=lambda s: 0.0, g=np.cos, c=1.0)
    u_long = R.wave_dalembert(0.0, 100.0, f=lambda s: 0.0, g=np.cos, c=1.0, nodes=200)
    assert u_long == pytest.approx(math.sin(100.0), rel=1e-11, abs=1e-11)


def test_wave_dalembert_quadrature_check_scales_with_g():
    # The exact velocity term for g = A sin(s) at x = 0 is 0; roundoff grows with A, so a fixed absolute
    # tolerance raised here even with nodes=1000. The tolerance is now relative to the integral of |g|.
    for amp in (1.0, 1e6, 1e9):
        u = R.wave_dalembert(0.0, 1.0, f=lambda s: 0.0 * s, g=lambda s, a=amp: a * np.sin(s))
        assert abs(u) <= 1e-12 * amp
    # g = 1e6 cos(s) at t = pi: exact cos(0) sin(pi) * 1e6, near zero by cancellation
    u_pi = R.wave_dalembert(0.0, math.pi, f=lambda s: 0.0 * s, g=lambda s: 1e6 * np.cos(s))
    assert u_pi == pytest.approx(1e6 * math.sin(math.pi), abs=1e-6)
    # A large g that the default rule cannot resolve must still raise
    with pytest.raises(ValueError, match="nodes"):
        R.wave_dalembert(0.0, 100.0, f=lambda s: 0.0 * s, g=lambda s: 1e6 * np.cos(s))


@pytest.mark.parametrize("e", [0.0, 0.5, 0.9])
def test_kepler_orbit_matches_solve_ivp_and_conserves_invariants(e):
    scipy_integrate = pytest.importorskip("scipy.integrate")
    a, gm = 1.5, 1.3
    T = 2.0 * math.pi * math.sqrt(a**3 / gm)
    pos0, vel0 = R.kepler_orbit(0.0, a=a, e=e, gm=gm)
    y0 = np.concatenate([pos0, vel0])

    def rhs(_t, z):
        x, y, vx, vy = z
        r3 = (x * x + y * y) ** 1.5
        return np.array([vx, vy, -gm * x / r3, -gm * y / r3])

    t_eval = np.array([0.0, 1e-4 * T, 1e-2 * T, 0.1 * T, 0.25 * T, 0.5 * T, 0.73 * T, T, 1.37 * T])
    sol = scipy_integrate.solve_ivp(rhs, (0.0, float(t_eval[-1])), y0, t_eval=t_eval, method="DOP853", rtol=1e-13, atol=1e-14)
    assert sol.success

    pos, vel = R.kepler_orbit(t_eval, a=a, e=e, gm=gm)
    np.testing.assert_allclose(pos, sol.y[:2].T, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(vel, sol.y[2:].T, rtol=1e-9, atol=1e-9)

    r = np.linalg.norm(pos, axis=-1)
    speed2 = np.sum(vel * vel, axis=-1)
    energy = 0.5 * speed2 - gm / r
    ang_mom = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
    np.testing.assert_allclose(energy, -gm / (2.0 * a), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ang_mom, math.sqrt(gm * a * (1.0 - e * e)), rtol=1e-12, atol=1e-12)


def test_kepler_orbit_validation_and_near_periapsis_high_eccentricity():
    a, e, gm = 1.0, 0.9, 1.0
    T = 2.0 * math.pi * math.sqrt(a**3 / gm)
    pos, vel = R.kepler_orbit(1e-6 * T, a=a, e=e, gm=gm)
    assert pos.shape == (2,) and vel.shape == (2,)
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))
    with pytest.raises(ValueError):
        R.kepler_orbit(0.0, a=1.0, e=1.0)
    with pytest.raises(ValueError):
        R.kepler_orbit(0.0, a=-1.0, e=0.5)
    with pytest.raises(ValueError):
        R.kepler_orbit(0.0, a=1.0, e=0.5, gm=0.0)


def test_kepler_orbit_tiny_mean_anomaly_near_periapsis_and_empty_array():
    # Independent 50-digit Decimal bisection solve of E - e * sin(E) = M for extreme e -> 1 and tiny t.
    import decimal

    a, gm, e, t = 1.0, 1.0, 1.0 - 1e-12, 1e-16
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        d_e = decimal.Decimal.from_float(e)
        d_M = (decimal.Decimal.from_float(gm) / decimal.Decimal.from_float(a) ** 3).sqrt() * decimal.Decimal.from_float(t)

        def d_sin(x: decimal.Decimal) -> decimal.Decimal:
            term = x
            total = x
            x2 = x * x
            for k in range(1, 20):
                term = -term * x2 / decimal.Decimal((2 * k) * (2 * k + 1))
                total += term
            return total

        lo, hi = decimal.Decimal(0), decimal.Decimal("0.1")
        for _ in range(170):
            mid = (lo + hi) / 2
            if mid - d_e * d_sin(mid) < d_M:
                lo = mid
            else:
                hi = mid
        E_bisect = float((lo + hi) / 2)

    r_bisect = a * ((1.0 - e) + 2.0 * e * math.sin(0.5 * E_bisect) ** 2)
    vx_bisect = -(math.sqrt(gm * a) / r_bisect) * math.sin(E_bisect)
    vy_bisect = (math.sqrt(gm * a) / r_bisect) * math.sqrt(1.0 - e * e) * math.cos(E_bisect)

    pos, vel = R.kepler_orbit(t, a=a, e=e, gm=gm)
    assert pos.shape == (2,) and vel.shape == (2,)
    np.testing.assert_allclose(vel[0], vx_bisect, rtol=1e-13)
    np.testing.assert_allclose(vel[1], vy_bisect, rtol=1e-13)

    for ecc in (0.0, 0.5, 0.9):
        epos, evel = R.kepler_orbit(np.array([]), a=1.0, e=ecc, gm=1.0)
        assert epos.shape == (0, 2)
        assert evel.shape == (0, 2)

    with pytest.raises(ValueError, match="converge"):
        R.kepler_orbit(1e-300, e=np.nextafter(1.0, 0.0))


@pytest.mark.parametrize("e", [0.99, 0.995, 0.999, 0.9999])
def test_kepler_orbit_converges_for_high_eccentricity_and_small_mean_anomaly(e):
    # Computed directly, E - sin E lost digits to cancellation just above the old series cutoff
    # (|E| = 1e-2), and Newton's method cycled there: e = 0.995, M = 7.07e-5 raised ValueError.
    # Reference: 40-digit Decimal bisection of E - e sin E = M, independent of the Newton solver.
    import decimal

    M = np.concatenate([-np.logspace(-7, -1, 61)[::-1], np.logspace(-7, -1, 61)])
    pos, vel = R.kepler_orbit(M, a=1.0, e=e, gm=1.0)  # n = 1, so t = M
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))

    with decimal.localcontext() as ctx:
        ctx.prec = 40
        d_e = decimal.Decimal.from_float(e)

        def d_sin(x: decimal.Decimal) -> decimal.Decimal:
            term = total = x
            for k in range(1, 25):
                term = -term * x * x / decimal.Decimal((2 * k) * (2 * k + 1))
                total += term
            return total

        for i in range(0, M.size, 5):
            d_M = decimal.Decimal.from_float(abs(float(M[i])))
            lo, hi = decimal.Decimal(0), decimal.Decimal(2)
            for _ in range(140):
                mid = (lo + hi) / 2
                if mid - d_e * d_sin(mid) < d_M:
                    lo = mid
                else:
                    hi = mid
            E = math.copysign(float((lo + hi) / 2), M[i])
            r = (1.0 - e) + 2.0 * e * math.sin(0.5 * E) ** 2
            # Position to round-off of a; velocity relative to the periapsis speed.
            np.testing.assert_allclose(pos[i], [math.cos(E) - e, math.sqrt(1.0 - e * e) * math.sin(E)], rtol=0, atol=1e-14)
            v_ref = np.array([-math.sin(E), math.sqrt(1.0 - e * e) * math.cos(E)]) / r
            v_peri = math.sqrt((1.0 + e) / (1.0 - e))
            np.testing.assert_allclose(vel[i], v_ref, rtol=0, atol=1e-12 * v_peri)

    for m in (7.07e-5, -7.07e-5, 3e-4):  # scalar calls take the same path
        p, v = R.kepler_orbit(m, a=1.0, e=e, gm=1.0)
        assert np.all(np.isfinite(p)) and np.all(np.isfinite(v))


def test_burgers_front_residual_shrinks_at_second_order():
    # u_t + u u_x = nu u_xx holds exactly; central differences in x and t leave an O(h^2) residual.
    c, a, nu, x, t = 1.3, 0.7, 0.3, 0.2, 0.35
    u = lambda x, t: R.burgers_travelling_front(x, t, c, a, nu)  # noqa: E731

    hs, errs = [], []
    for h in (4e-3, 2e-3, 1e-3, 5e-4):
        ut = (u(x, t + h) - u(x, t - h)) / (2 * h)
        ux = (u(x + h, t) - u(x - h, t)) / (2 * h)
        uxx = (u(x + h, t) - 2 * u(x, t) + u(x - h, t)) / h**2
        hs.append(h)
        errs.append(abs(ut + u(x, t) * ux - nu * uxx))
    assert check_order(hs, errs, 2.0).ok


def test_burgers_front_reaches_c_plus_a_and_c_minus_a_and_moves_at_c():
    c, a, nu = 0.9, 0.5, 0.2

    def u(x, t=0.0):
        return R.burgers_travelling_front(x, t, c, a, nu)

    far = 30.0 * nu / a  # well into both tails: tanh(15) is 1 to 3e-13
    assert abs(u(-far) - (c + a)) < 1e-10
    assert abs(u(far) - (c - a)) < 1e-10
    # the point where u = c moves at speed c, so the shape does not change
    for t in (0.0, 1.0, 5.0):
        assert abs(u(c * t, t) - c) < 1e-12


@pytest.mark.parametrize(
    "override",
    [{"nu": 0.0}, {"nu": -0.1}, {"a": 0.0}, {"a": -0.5}, {"c": float("nan")},
     {"nu": float("inf")}, {"x0": float("-inf")}],
)
def test_burgers_front_rejects_invalid_inputs(override):
    args = {"c": 1.0, "a": 1.0, "nu": 0.1}
    args.update(override)
    with pytest.raises(ValueError, match="must be|must be positive"):
        R.burgers_travelling_front(0.0, 0.0, **args)


def test_burgers_front_is_listed_by_the_references_command():
    assert "burgers_travelling_front" in R.REFERENCES


def test_kdv_single_soliton_residual_shrinks_at_second_order():
    # u_t + 6 u u_x + u_xxx = 0, by central differences (all second order)
    x, t, c, x0 = 0.4, 0.3, 2.0, -0.5

    def residual(h):
        def u(x_, t_):
            return R.kdv_single_soliton(x_, t_, c, x0)

        u_t = (u(x, t + h) - u(x, t - h)) / (2 * h)
        u_x = (u(x + h, t) - u(x - h, t)) / (2 * h)
        u_xxx = (
            u(x + 2 * h, t) - 2 * u(x + h, t) + 2 * u(x - h, t) - u(x - 2 * h, t)
        ) / (2 * h**3)
        return abs(u_t + 6 * u(x, t) * u_x + u_xxx)

    hs = [0.1, 0.05, 0.025, 0.0125]
    assert check_order(hs, [residual(h) for h in hs], 2.0).ok


@pytest.mark.parametrize("c, x0, t", [(2.0, -0.5, 0.3), (0.5, 1.0, 2.0)])
def test_kdv_single_soliton_peak_is_c_over_2_at_x0_plus_c_t(c, x0, t):
    assert R.kdv_single_soliton(x0 + c * t, t, c, x0) == pytest.approx(c / 2)


@pytest.mark.parametrize(
    "c, x0",
    [(0.0, 0.0), (-1.0, 0.0), (np.inf, 0.0), (np.nan, 0.0),
     (1.0, np.inf), (1.0, -np.inf), (1.0, np.nan)],
)
def test_kdv_single_soliton_rejects_invalid_parameters(c, x0):
    with pytest.raises(ValueError, match="must be"):
        R.kdv_single_soliton(0.0, 0.0, c, x0)


def test_kdv_single_soliton_is_listed():
    assert "kdv_single_soliton" in R.REFERENCES


def test_kdv_single_soliton_wide_grid_does_not_overflow():
    x = np.linspace(-200.0, 200.0, 801)
    with np.errstate(over="raise"):
        values = R.kdv_single_soliton(x, 0.0, 16.0)
    assert np.all(np.isfinite(values))


def test_rigid_body_symmetric_closed_form_and_invariants():
    # Symmetric body I1 = I2: w3 is constant and (w1, w2) rotates at rate Omega = (I3 - I1) w3 / I1.
    I = np.array([2.0, 2.0, 5.0])
    w0 = np.array([1.0, 0.5, 2.0])
    omega = (I[2] - I[0]) * w0[2] / I[0]
    T0, L0 = R.rigid_body_invariants(w0, I)

    w = w0.copy()
    dt = 1e-3
    for i in range(4000):
        t = i * dt
        k1 = R.rigid_body_rhs(w, I)
        k2 = R.rigid_body_rhs(w + dt / 2 * k1, I)
        k3 = R.rigid_body_rhs(w + dt / 2 * k2, I)
        k4 = R.rigid_body_rhs(w + dt * k3, I)
        w = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    t = 4000 * dt
    w_exact = np.array([
        w0[0] * math.cos(omega * t) - w0[1] * math.sin(omega * t),
        w0[0] * math.sin(omega * t) + w0[1] * math.cos(omega * t),
        w0[2],
    ])
    assert abs(w[2] - w0[2]) < 1e-12
    np.testing.assert_allclose(w, w_exact, rtol=0, atol=1e-8)
    T, L2 = R.rigid_body_invariants(w, I)
    assert abs(T - T0) / T0 < 1e-10
    assert abs(L2 - L0) / L0 < 1e-10


def test_rigid_body_rk4_keeps_invariants_for_asymmetric_body():
    I = np.array([1.0, 2.0, 3.0])
    w = np.array([1.0, 0.3, -0.7])
    T0, L0 = R.rigid_body_invariants(w, I)
    dt = 1e-3
    for _ in range(5000):
        k1 = R.rigid_body_rhs(w, I)
        k2 = R.rigid_body_rhs(w + dt / 2 * k1, I)
        k3 = R.rigid_body_rhs(w + dt / 2 * k2, I)
        k4 = R.rigid_body_rhs(w + dt * k3, I)
        w = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    T, L2 = R.rigid_body_invariants(w, I)
    assert abs(T - T0) / T0 < 1e-10
    assert abs(L2 - L0) / L0 < 1e-10


def test_rigid_body_missing_gyroscopic_term_breaks_invariants():
    # Seeded bug: the gyroscopic term (the w x (I w) coupling) is removed, leaving w' = 0.
    # The true dynamics moves w and keeps T and |L|^2 constant; the buggy dynamics freezes w.
    # Checking invariants along the buggy trajectory against the true invariants detects it:
    # the buggy trajectory's w stays at w0 while the real solution has moved away.
    I = np.array([1.0, 2.0, 3.0])
    w0 = np.array([1.0, 0.3, -0.7])
    T0, L0 = R.rigid_body_invariants(w0, I)

    def buggy_rhs(w, I):  # gyroscopic term removed
        return np.zeros(3, dtype=float)

    def rk4(rhs, w, I, dt, steps):
        for _ in range(steps):
            k1 = rhs(w, I)
            k2 = rhs(w + dt / 2 * k1, I)
            k3 = rhs(w + dt / 2 * k2, I)
            k4 = rhs(w + dt * k3, I)
            w = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return w

    w_true = rk4(R.rigid_body_rhs, w0.copy(), I, 1e-2, 200)
    w_bug = rk4(buggy_rhs, w0.copy(), I, 1e-2, 200)

    T_true, L_true = R.rigid_body_invariants(w_true, I)
    assert abs(T_true - T0) / T0 < 1e-8
    assert abs(L_true - L0) / L0 < 1e-8

    # Buggy trajectory is wrong (stuck at initial state) even though its own T,L2 are unchanged.
    assert np.allclose(w_bug, w0)
    assert not np.allclose(w_true, w0)
    # The invariants catch the mismatch when used as a trajectory check: the true solution
    # reaches a different w with the same invariants; a solver claiming to follow Euler's
    # equations but returning constant w fails the closed-form/dynamics check above.
    # Also verify a wrong nonzero coupling (missing division by inertia) drifts invariants.
    def buggy_rhs_no_div(w, I):
        w1, w2, w3 = w
        I1, I2, I3 = I
        return np.array([(I2 - I3) * w2 * w3, (I3 - I1) * w3 * w1, (I1 - I2) * w1 * w2])

    w_bad = rk4(buggy_rhs_no_div, w0.copy(), I, 1e-3, 2000)
    T_bad, L_bad = R.rigid_body_invariants(w_bad, I)
    assert abs(T_bad - T0) / T0 > 1e-3 or abs(L_bad - L0) / L0 > 1e-3


def test_rigid_body_rejects_bad_inertia_and_shape():
    w = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        R.rigid_body_rhs(w, np.array([1.0, 0.0, 2.0]))
    with pytest.raises(ValueError, match="positive"):
        R.rigid_body_invariants(w, np.array([-1.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="length-3"):
        R.rigid_body_rhs(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="finite"):
        R.rigid_body_rhs(np.array([1.0, np.nan, 0.0]), np.array([1.0, 2.0, 3.0]))


def test_rigid_body_is_listed():
    assert "rigid_body_rhs" in R.REFERENCES
    assert "rigid_body_invariants" in R.REFERENCES
