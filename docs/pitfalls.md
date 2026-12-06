# Convergence-study pitfalls

A convergence study can go wrong in ways that make a correct code look broken, or a broken one look fine. These came up again and again when testing public code, both in the codes' own studies and in the studies written to check them.

## Comparing at the wrong time

**`int(t_end / h)` can come out one short.** In floating point, `2*pi / (2*pi/200)` is 199.99999999999997, and `int` makes it 199. The run stops one step before `t_end`, its error is then O(h) instead of O(h^4), and an order-4 method looks first order.

**Comparing arrays index by index**, or taking the maximum over "the last N samples", moves the comparison time with h.

`trajectory_order_study` takes the whole trajectories and compares every run at one fixed time, failing loudly when a run has no sample there:

```python
--8<-- "docs/examples/trajectory_pitfall.py"
```

Output:

```text
--8<-- "docs/examples/output/trajectory_pitfall.txt"
```

## Comparing at a whole number of periods

At a whole period, phase errors of an oscillator can cancel, and a method can look more accurate than it is: a symplectic Euler method showed order 2 there in a real study. The last line above is a note, not a failure: compare at a time that is not a multiple of the period too.

## Loops that test the time instead of counting steps

`while t < t_end: t += h` takes one step too many whenever rounding leaves `t` just below `t_end`, and the right number otherwise. `time_grid_check` runs the code with several step sizes and checks the number of steps and the final time:

```python
--8<-- "docs/examples/time_grid.py"
```

Output:

```text
--8<-- "docs/examples/output/time_grid.txt"
```

The tolerances are bounded by the step size, so a run that starts at a large clock reading (t = 1e9) is
tested as strictly as one that starts at 0. If double precision cannot resolve the step at that clock
reading, the check says INCONCLUSIVE rather than PASS.

The fix is to count: `for k in range(n): t = (k + 1) * h`.

## Leapfrog velocities half a step out of sync

Leapfrog keeps positions at whole steps and velocities at half steps. A stored velocity compared with the exact velocity at the time of the positions has an O(h) error, so a correct second-order method looks first order. Compare it with the exact velocity at t + h/2, or first bring it back to t with half a kick, v - h/2 a(x).

The example below drifts, then kicks, so the stored velocity leads the position, at t + h/2. If the velocity is updated before the position, it trails by h/2: compare with v(t - h/2), or add half a kick, v + h/2 a(x).

```python
--8<-- "docs/examples/leapfrog_half_step.py"
```

Output:

```text
--8<-- "docs/examples/output/leapfrog_half_step.txt"
```

## Errors already at round-off

If the coarsest step already gives an error of 1e-13, the error cannot shrink any more and the study reports INCONCLUSIVE or EXACT, not a failure. Use *coarser* steps. The message says when this happened.

## Absolute tolerances

A check that requires "error below 1e-6 at the finest step" depends on the problem's scale and on how fine the finest step is. The observed order does not. Prefer the order; if an absolute tolerance fails while the observed order is right, the code is most likely fine.

## Start-up transients

When fitting a decay or relaxation rate from a run that starts from equilibrium, skip the start-up transient. In one real code, fitting from t = 0 gave a viscosity 2% off; skipping the transient gave 0.01%.

## Checking the trajectory, reporting something else

An order check certifies the quantity it measured, not the number you report. If the error is measured on the smooth part of a run, before a contact, a switch or a threshold crossing, the check never sees how the code handles that event. Two codes that differ only in where a bounce is applied (at the end of the step, or at the contact time found inside the step) give the same order there. A number taken over the event, such as the highest point after the first bounce, can still depend on where the step boundary fell, and then it does not settle as h shrinks.

Run `check_order` on the number you report, against an exact value or a much finer run, over a range of steps that crosses the events it depends on. If it does not settle, the order of the trajectory says nothing about it.

## A check that passes only at the example values

Symmetric defaults hide bugs: an aspect ratio of 1, equal grid sizes, zero boundary data, one polarisation, a lossless medium. In the October 2026 corpus sessions 7 confirmed bugs passed at the example values and failed as soon as one parameter changed. Rerun a passing check with each such parameter changed on its own (`identities.vary_one`).

## JAX: checks run outside jit, and subtract in float64

physverify checks are host-side NumPy code. Calling one inside a `jax.jit` function raises
`TracerArrayConversionError`, because the values there are tracers, not arrays. Solve under jit, then
pass the results to the check as NumPy arrays:

```python
import jax
import numpy as np
from physverify import check_order

jax.config.update("jax_enable_x64", True)   # before any array is made

solve = jax.jit(my_solver)                  # jit the solver, not the check
hs, errors = [], []
for n in (32, 64, 128, 256):
    u = np.asarray(solve(n), dtype=np.float64)      # leave jit here
    errors.append(np.max(np.abs(u - exact(n))))     # subtract in float64, in NumPy
    hs.append(1.0 / n)
print(check_order(hs, errors, expected=2))
```

Subtract the reference in float64. If the difference is taken in float32, errors below about 1e-7 of the
solution are lost before the check sees them: the measured errors stall at that level and the verdict is
INCONCLUSIVE or a plateau FAIL, although the solver converges. A solver that itself computes in float32
can be checked only down to that level; say so in the test, and stop the resolutions there.

## Importing one module of a package whose `__init__` pulls in everything

Some packages import their whole training stack in `__init__.py` (neuraloperator imports the trainer, data loaders and optional plotting), so testing one numerical module needs many unrelated installs. Installing them is the reliable fix. If you instead stub the parent package to load only the module you test, remember that the skipped `__init__` may also have done set-up the module relies on: in neuraloperator, importing `neuralop.layers` set tensorly's backend to PyTorch, and without it the Fourier-continuation code raised a misleading `TypeError` about tensor types. Repeat that set-up yourself (`tensorly.set_backend("pytorch")`), and run one known-good case first, so a failure from the stub is not taken for a bug in the code.

## Spec mistakes seen in the October 2026 sessions

Each of these made a correct code look wrong until the spec was fixed:

- A reference code can be wrong outside its comfortable range: a digital-filter Hankel transform was several percent off for a source far above the receiver compared with its separation; a direct quadrature of the kernel settled it.
- A perturbative quantity computed to a fixed loop order differs from a higher-order reference at the size of the next term; read the order first.
- "Transit time" in orbit codes is usually conjunction, not the time of minimum sky separation.
- Tabulated saturation data may be the full (Maxwell) solution while a code uses the auxiliary equations, which differ at 1e-5 to 4e-4.
- With an even pixel count the optical axis of a discrete Fourier transform lies between pixels; the brightest pixel is not the centre.
- Libraries that use JAX may compute in float32 internally even with 64-bit mode switched on; set tolerances for float32.
- Angles in degrees, cell-centred against node-centred grids, and absolute against signed deviations: read the docstring before writing the reference.

## Library settings that change observed orders

Real solver libraries carry defaults that trade accuracy or interface convenience for stability, and can mask or mimic convergence failures unless configured explicitly:

- **FiPy 4 default linear-solver criterion.** Starting in FiPy 4, the linear solver's default convergence criterion scales relative to the right-hand side (`1e-5` relative tolerance), so steps whose relative change falls below `1e-5` can stop early and leave the solution frozen ([usnistgov/fipy#1165](https://github.com/usnistgov/fipy/issues/1165)). Pass `criterion="legacy"` or a tighter tolerance to the solver ([FiPy Usage](https://www.ctcms.nist.gov/fipy/documentation/USAGE.html)).
- **FiPy explicit convection without a transient term.** In FiPy, `ConvectionTerm` is an alias for the implicit `PowerLawConvectionTerm`; for explicit upwind advection, use `ExplicitUpwindConvectionTerm` together with a `TransientTerm` ([FiPy Usage](https://www.ctcms.nist.gov/fipy/documentation/USAGE.html)).
- **scikit-fem clamped plates with $C^1$ (`ElementTriArgyris`) elements.** Clamping requires $u = 0$ and $\partial u/\partial n = 0$ along the entire boundary edge, so every degree of freedom on that edge is zero except the second normal derivative ([scikit-fem API](https://scikit-fem.readthedocs.io/en/latest/api.html)). On an edge $y = 0$ (or in edge coordinates on edges not parallel to an axis), zero `u`, `u_x`, `u_y`, `u_xx`, `u_xy`, and the facet normal-derivative DOF `u_n` at the edge midpoint, leaving `u_yy` free. Without constraining `u_n`, modes such as $y\,x^2(1-x)^2$ satisfy every vertex constraint while keeping a nonzero normal slope at the midpoint and degrade the observed convergence order.
- **QuTiP `fsesolve` solver options.** Keyword `options` passed to `fsesolve` configure output handling rather than the ODE integrator tolerances; wrap the Hamiltonian in `qutip.FloquetBasis(H, T, args, options=...)` when tightening numerical integration tolerances ([QuTiP Floquet Formalism](https://qutip.readthedocs.io/en/latest/guide/dynamics/dynamics-floquet.html)).
