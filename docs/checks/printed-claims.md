# Claims printed in a paper or a manual

**Question:** do the formulas, coefficients and theorems on the page say what the text claims?

These checks came from testing published method papers. A misprinted coefficient, a wrong sign in an "exact"
solution or a stability claim with the inequality turned round is copied into codes that follow the paper. Each
check needs only the printed numbers and the equation the paper states. Never take them from the code under test.

| Claim on the page | Check |
|---|---|
| Splitting or composition coefficients of order p (real or complex) | `physverify.splitting.check_splitting(a, b, claimed=p)` or `check_splitting(gammas=..., claimed=p)` |
| Multistep, hybrid or block-method row of order p, with its error constant | `physverify.multistep.check_multistep(nodes, alpha, beta, claimed=p, error_constant=C)` |
| Runge-Kutta table of order p | `physverify.butcher.check_tableau(A, b, c, claimed=p)` ([Runge-Kutta tables](runge-kutta.md)) |
| u(x, t) is an exact solution of a PDE | `physverify.residual.check_solves(u, equation, points)` |
| x* is an equilibrium, stable or unstable | `physverify.equilibria.check_equilibrium(f, x, stable=...)` |
| A printed basic reproduction number R0 | `physverify.equilibria.check_reproduction_number(f, new_infections, x0, infected, claimed=R0)` |
| An iteration converges with order q | `physverify.equilibria.check_root_order(iterates, expected=q, root=...)` |
| Bound-state energies of a potential | `physverify.references.schrodinger_levels(V, a, b, n, l=...)` |
| A fractional (Caputo) series solution | `physverify.references.caputo_power(k, alpha, t)`, term by term |
| An error bound or estimate holds | `physverify.bounds.check_bound(values, bound)` |
| A sourceless transport or diffusion keeps its range | `physverify.bounds.check_max_principle(snapshots)` |

## Splitting coefficients

```python
import numpy as np
from physverify.splitting import check_splitting

g = 1 / (2 - 2 ** (1 / 3))          # Yoshida's triple jump
print(check_splitting(gammas=[g, 1 - 2 * g, g], claimed=4))
g = 1 / (2 - 2 ** (1 / 5))          # the same with a misprinted exponent
print(check_splitting(gammas=[g, 1 - 2 * g, g], claimed=4))   # FAIL: order 2
```

The step `e^{b_s h B} e^{a_s h A} ... e^{b_1 h B} e^{a_1 h A}` is compared with `exp(h(A + B))` for random
non-commuting matrices A and B. All commutators of each length appear, so the slope of the local error gives the order.
The order conditions are never written out. Pad `a` or `b` with a zero to start or end with the other flow.

## Exact solutions

```python
nu = 0.1
u = lambda x, t: 0.5 - 0.5 * np.tanh((x - 0.5 * t) / (4 * nu))
check_solves(u, lambda d: [d["u_t"], d["u"] * d["u_x"], -nu * d["u_xx"]], [(0.3, 0.2), (2.0, 1.0)])
```

`equation` returns the terms whose sum must vanish. `d["u_xxt"]` and similar names give fourth-order finite
differences. The residual is compared with the largest term, so `rtol=1e-5` allows for the finite differences and
nothing more. A series solution can be checked the same way. Truncate it at a level where the remainder is far below
`rtol`, or check it term by term.

## What a PASS means

A PASS covers what was printed and nothing else: one formula, the sampled points, the stated parameters.
To compare a printed table with a recomputation, use `check_agree` or `check_bound` with a tolerance of one unit
in the last printed digit. Tables often fail because a parameter is misprinted, not because the method is wrong, so
recompute with the paper's own parameters before deciding which one is at fault.

## Reproduction numbers and equilibria of compartmental models

`check_reproduction_number` computes R0 = rho(F V^-1) at the disease-free state (van den Driessche and Watmough 2002) from the model's own right-hand side and compares it with the printed value at the same parameters. Write `f` from the printed equations, not from the paper's F and V, and put only S -> infected transmission in `new_infections`. It fails when:

- the printed R0 leaves out a factor such as the susceptible population S0 (the message gives the ratio);
- the printed R0 is the square root of rho(F V^-1) (named in the message);
- an infected compartment, such as quarantine with a return to I, was left out of the paper's F and V;
- the model has no disease-free state at all, because a term feeds an infected compartment with no infected present.

Check a printed endemic point with `check_equilibrium(f, x_star)` at a few parameter sets where it should exist. A fractional order does not change either check, since both come from f = 0 and its Jacobian.

A claim that a fractional model "fits better" needs the integer-order model fitted on its own, with error values for both models and, because the fractional model has one more parameter, out-of-sample or penalised (AIC/BIC) scores. No check here can supply that.
