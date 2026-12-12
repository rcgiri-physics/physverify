# Exact references

**Question:** does the code match a result known in closed form, or computable exactly?

physverify ships a collection of exact results that people kept writing by hand. Each one is tested in physverify's own test suite against an independent computation (finite differences, enumeration, orbit integration).

```bash
physverify references
```

lists them; `help(physverify.references.<name>)` gives the formula and its source.

## Example: a Schroedinger solver against the Morse levels

```python
--8<-- "docs/examples/references_morse.py"
```

Output:

```text
--8<-- "docs/examples/output/references_morse.txt"
```

The differences are small and shrink as the grid is refined, as they should for a second-order finite-difference Hamiltonian.

## What is available

| Area | References |
|---|---|
| Statistical physics | 2D Ising model by exact enumeration (up to 4x4), classical Heisenberg chain, open transverse-field Ising chain ground energy |
| Stochastic differential equations | Pathwise geometric Brownian motion for a given Brownian value W(t), exact Ornstein-Uhlenbeck transition moments |
| Heat and transport | heat-equation sine modes, periodic stochastic heat-mode moments, a moving and spreading Gaussian, the semi-infinite solid with a temperature step, the viscous Burgers travelling front |
| Mechanics | double-pendulum accelerations and energy, cantilever tip deflection and slope, driven damped harmonic oscillator, torque-free rigid body (Euler's equations) |
| Quantum mechanics | infinite square well, square-barrier transmission, Morse levels and turning points |
| Gravitation | Schwarzschild quasinormal frequencies, Kerr innermost stable orbit, exact light deflection |
| Reactor physics | asymptotic period from the inhour equation, for either sign of reactivity |

A real code used the positive-reactivity formula for a negative reactivity and was off by a factor of about 7000; the reference handles both signs.

## Torque-free rigid body (Euler's equations)

`rigid_body_rhs(w, I)` gives the body-frame right-hand side of Euler's equations for a torque-free rigid body with principal moments of inertia `I = (I1, I2, I3)`. `rigid_body_invariants(w, I)` returns the kinetic energy `T` and squared angular-momentum magnitude `|L|^2`, both constant along the exact motion (Landau and Lifshitz, *Mechanics*, 3rd ed., section 36).

## Exact Ornstein-Uhlenbeck and periodic stochastic heat modes

For `dX = -theta X dt + sigma dW` from deterministic `x0`, `ornstein_uhlenbeck_law(x0, theta, sigma, t)`
returns mean `x0 exp(-theta t)` and variance `sigma^2 (1 - exp(-2 theta t)) / (2 theta)`, with the continuous
limit `sigma^2 t` at `theta = 0`. The variance is the integral of the squared exponential noise kernel.

For the periodic heat equation with additive space-time white noise,
`periodic_heat_mode_law(n, L, kappa, sigma, t, a0=0)` gives the same moments for each real
Fourier coordinate with `theta = kappa (2 pi n/L)^2`. The L2-orthonormal basis is
`1/sqrt(L)` for the mean and `sqrt(2/L) cos(2 pi n x/L)` and
`sqrt(2/L) sin(2 pi n x/L)` for positive frequencies. Each coordinate has Brownian
amplitude `sigma`. For `kappa > 0`, the positive modes have invariant variance
`sigma^2 / (2 theta)`, while the mean mode has mean `a0` and variance `sigma^2 t`.
A positive `theta` outside the normal double range (above 1.8e308 or below 2.2e-308) raises
`ValueError`, even where the moments themselves would be representable.

On a grid of spacing `dx`, unpropagated white-noise kicks are independent real
normals scaled by `sigma sqrt(dt/dx)`. Exact OU stepping also filters each mode by its
time-integrated noise kernel. An even grid has only one real Nyquist coordinate,
with basis `(-1)^j/sqrt(L)` at grid index `j`. There is no separate Nyquist sine mode.

Do not use the continuum invariant variance as the finite-step Euler-Maruyama
reference. Its stationary variance is `sigma^2 / [theta (2 - theta dt)]` when
`0 < theta dt < 2`, obtained by dividing the kick variance `sigma^2 dt` by
`1 - (1 - theta dt)^2`.

Sources are [Da Prato & Zabczyk (2014), ch. 5](https://doi.org/10.1017/CBO9781107295513)
and [Lord, Powell & Shardlow (2014), chs. 8 and 10](https://doi.org/10.1017/CBO9781139017329).
