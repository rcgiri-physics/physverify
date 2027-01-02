# physverify — code verification for numerical simulation

[![tests](https://github.com/rcgiri-physics/physverify/actions/workflows/ci.yml/badge.svg)](https://github.com/rcgiri-physics/physverify/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/physverify)](https://pypi.org/project/physverify/) [![Python](https://img.shields.io/pypi/pyversions/physverify)](https://pypi.org/project/physverify/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23534512.svg)](https://doi.org/10.5281/zenodo.23534512) [![Docs](https://img.shields.io/badge/docs-site-blue)](https://rcgiri-physics.github.io/physverify/)

**Test whether simulation code behaves as the mathematics predicts.** Check convergence order, agreement with exact or manufactured solutions, conservation laws, and time-integration coefficients.

A simulation can run, give plausible numbers and still be wrong: a sign slip, a missing factor of 2, one coefficient copied with a digit dropped. Comparing with one stored answer rarely shows it, because nobody knows the exact answer for a real simulation. The mathematics still predicts things you can test: the error must shrink at the method's order, a manufactured solution must come back, an insulated domain must keep its heat, a Runge–Kutta table must satisfy its order conditions. physverify runs those tests and says in plain words what was tested and what came out: PASS, FAIL, EXACT or INCONCLUSIVE, with the numbers.

Its strongest coverage is ODE time integration; PDEs are covered in selected cases (the heat equation in 1D, 2D and 3D, and 1D transport). It needs only NumPy and runs from Python, the command line, pytest or GitHub Actions. [qmat](https://github.com/Parallel-in-Time/qmat) and [exponax-spde](https://github.com/GVourvachakis/exponax-spde) run its checks in their own tests. Current release: 0.12.0 (v0.12.0); actively developed, feedback welcome.

## Try it

```bash
pip install physverify
physverify demo
```

With conda: `conda install -c conda-forge physverify`.

The demo checks a correct damped-oscillator solver (all checks pass), then the same solver with the damping 10% too large. The broken one still gives a smooth, plausible curve, and every check fails:

![Error against step size: the correct solver follows the slope-2 line, the broken one levels off](https://raw.githubusercontent.com/rcgiri-physics/physverify/main/docs/images/convergence.svg)

New to this? [Start here](https://rcgiri-physics.github.io/physverify/start-here/) takes about ten minutes.

## Verify your simulation code

Write the reference from the physics (a textbook, a paper, the project's README), never from the code under test; otherwise a bug in the code is copied into the reference and the check passes.

| What you have | Start with |
|---|---|
| Errors you measured at a few step or grid sizes | `check_order` (first example below) |
| Runge–Kutta, IMEX or Rosenbrock coefficients | `physverify.butcher.check_tableau` (second example below) and its relatives |
| A fixed-step ODE solver function | `physverify init`, then `physverify run` or pytest (third example below) |
| A problem with a closed-form solution | `physverify references` lists the exact solutions |
| A 2D or 3D heat-equation solver | [the heat checks](https://rcgiri-physics.github.io/physverify/checks/heat/) |

Always include a problem where f depends on t (for example y′ = y cos t): a stage at the wrong time or a missing ∂f/∂t term does not show on y′ = λy.

**Convergence order, as a pytest test.** Run the solver at a few step sizes, measure the error against an exact solution, and check the order:

```python
import numpy as np
from physverify import check_order

def midpoint_error(n):                    # y' = -y, y(0) = 1, exact y(1) = exp(-1)
    h, y = 1.0 / n, 1.0
    for _ in range(n):
        y = y + h * -(y + h / 2 * -y)
    return abs(y - np.exp(-1.0))

def test_midpoint_is_second_order():
    ns = [10, 20, 40, 80]
    result = check_order([1 / n for n in ns], [midpoint_error(n) for n in ns], expected=2)
    assert result.status == "PASS", result.message    # "observed order 2.03 (expected 2)"
```

**A Runge–Kutta table, from the coefficients alone** (no solver needed):

```python
from physverify.butcher import check_tableau

A = [[0, 0, 0, 0], [1/2, 0, 0, 0], [0, 1/2, 0, 0], [0, 0, 1, 0]]
print(check_tableau(A, b=[1/6, 1/3, 1/3, 1/6], c=[0, 1/2, 1/2, 1], claimed=4))
# PASS: order 4 confirmed by the order conditions
```

Change the last row of `A` to `[0, 0, 0.9, 0]` and the verdict is FAIL: the table satisfies the order conditions only up to order 1. The same module checks embedded pairs, stability claims, dense output (`check_dense_output`), IMEX order and coupling conditions (`check_additive`) and Rosenbrock and W-methods (`check_rosenbrock`).

**A whole solver, from a spec.** `physverify init verify_solver.py --solver mysolver --order 4` writes a starter spec for a fixed-step ODE solver. Fill in the right-hand side from the physics, then run `physverify run verify_solver.py` or `pytest verify_solver.py`. The starter spec runs manufactured-solution, reference-solution and exact-patch checks; add a `quantity` function (an energy, a mass) to check conservation as well.

**On every push.** A failed check fails the job, like a broken unit test ([CI guide](https://rcgiri-physics.github.io/physverify/ci/)):

```yaml
      - uses: rcgiri-physics/physverify@v0.12.0
        with:
          specs: tests/verify_*.py
```

## What it checks

| Check | The question it answers |
|---|---|
| [Order of convergence](https://rcgiri-physics.github.io/physverify/checks/order/) | Does the error shrink as fast as the method promises? |
| [Manufactured solutions](https://rcgiri-physics.github.io/physverify/checks/manufactured-solutions/) | Does the code solve *these* equations, source terms and all? |
| [Reference and exact solutions](https://rcgiri-physics.github.io/physverify/checks/exact-references/) | Does it agree with a closed-form result or an independent, more accurate solution? |
| [Conservation and budgets](https://rcgiri-physics.github.io/physverify/checks/conservation/) | Is energy kept? Does heat leak through an insulated wall? |
| [Exact patch tests](https://rcgiri-physics.github.io/physverify/checks/patch/) | Does it reproduce a solution it should get to round-off? |
| [Time-integration coefficients](https://rcgiri-physics.github.io/physverify/checks/runge-kutta/) | Do the Runge–Kutta, IMEX or Rosenbrock coefficients have the order their name says? |
| [Statistics](https://rcgiri-physics.github.io/physverify/checks/statistics/) | Do the error bars mean what they say? Is a Monte Carlo sampler correct? |

Every example in the documentation is a small script in [`docs/examples/`](https://github.com/rcgiri-physics/physverify/tree/main/docs/examples), and the output shown is what it printed. [Recipes](https://rcgiri-physics.github.io/physverify/recipes/) · [What a PASS means](https://rcgiri-physics.github.io/physverify/assumptions/) · [Troubleshooting](https://rcgiri-physics.github.io/physverify/troubleshooting/) · [API](https://rcgiri-physics.github.io/physverify/api/)

## With an AI coding assistant

An assistant reading code makes many claims, and reading cannot tell the right ones from the wrong ones: of 119 claims five AI reviewers made about repositories found clean earlier, check runs showed 10 were wrong and 18 stayed unsettled. A run against a reference from the physics decides. [Start here](https://rcgiri-physics.github.io/physverify/start-here/#with-an-ai-assistant) has a prompt to paste into Claude Code, Codex, Cursor or Copilot, [AGENTS.md](https://github.com/rcgiri-physics/physverify/blob/main/AGENTS.md) gives an assistant the rules, and the [assistant guide](https://rcgiri-physics.github.io/physverify/agent/) shows an agent skill and a hook that runs the checks after every edit.

The checks run your project's Python code on your computer, so use them on projects you trust, or inside the [sandbox](https://github.com/rcgiri-physics/physverify/tree/main/sandbox).

## Runge–Kutta table census

Coefficient tables are copied by hand from papers into code, and one wrong digit can lower a method's order with no visible sign: adaptive step control hides it, and a test on y′ = λy often cannot see it. In November 2026, `physverify.butcher` (including the Rosenbrock, IMEX and dense-output checks added in 0.9.0) was run on 847 Runge–Kutta tables (explicit, implicit, IMEX and low-storage) from 34 libraries, and then on the Rosenbrock and W-method tables of every Rosenbrock code a GitHub search found. NodePy agreed on all 680 passing tables it was run on, and 344 tables were compared with their first published source.

- 791 of the 847 tables pass and 39 fail; each failure was reviewed by hand, and more than half are defects (the others are by design, harmless or still open).
- Most defects show only when f depends on t (a stage at the wrong time, a missing ∂f/∂t term) or only in the error estimate, so a test on y′ = λy passes. Test with a time-dependent problem too.
- 23 defect reports were sent to the libraries. By 2026-11-21, 5 were confirmed by the maintainers, 2 had fixes in review and 16 were waiting for a reply; since then RungeKutta.jl, marco and PETSc have fixed theirs, and OrdinaryDiffEq.jl has fixed two more (checked 2026-12-07). A library is named here only after its maintainers confirm.

[The census page](https://rcgiri-physics.github.io/physverify/census/) has the method, the outcomes and what was not covered. The tables themselves are published as a separate dataset, [runge-kutta-catalog](https://github.com/rcgiri-physics/runge-kutta-catalog) ([doi:10.5281/zenodo.24412889](https://doi.org/10.5281/zenodo.24412889)): every table with its library, version and source, the methods compared with their first published sources, 96 Rosenbrock tables, 59 low-storage tables unfolded to the Butcher table the code uses, and scripts that re-check each one with physverify (version 0.2.0). The counts hold for these libraries only; they are not an error rate for numerical software.

## Confirmed by maintainers

Three examples. [The full record](https://rcgiri-physics.github.io/physverify/confirmed/) lists every confirmed report, each with a link to the maintainer's response or the fix.

- **[qmat](https://github.com/Parallel-in-Time/qmat/issues/23):** three Runge–Kutta schemes were labelled one order higher than they have. The maintainers corrected them and now check their tables with `physverify.butcher` in their own tests ([PR #24](https://github.com/Parallel-in-Time/qmat/pull/24)).
- **[OrdinaryDiffEq.jl](https://github.com/SciML/OrdinaryDiffEq.jl/issues/5001):** one node of the 12th-order Feagin table was stored as 2 instead of 0.2, so on a time-dependent problem the method converged at first order. A maintainer confirmed it, and it is fixed ([PR #5002](https://github.com/SciML/OrdinaryDiffEq.jl/pull/5002)). Two later reports were fixed as well: a dropped digit in a low-storage table ([#5004](https://github.com/SciML/OrdinaryDiffEq.jl/issues/5004)), and symplectic methods that lost order with a time-dependent force or had kick and drift swapped ([#5014](https://github.com/SciML/OrdinaryDiffEq.jl/issues/5014)).
- **[PETSc](https://gitlab.com/petsc/petsc/-/issues/2003):** four 4th-order Rosenbrock schemes (GRK4T, SHAMP4, VELDD4, 4L) were built with a2 = −2, so the second stage sat at t − 2h. They still had order 4, but they were not the published methods. Fixed by the maintainers ([MR !9905](https://gitlab.com/petsc/petsc/-/merge_requests/9905)).

These show that the defects were real; they are not a bug rate for physics code.

## How well it works

- **Seeded bugs:** of 43 bugs added one at a time to five small solvers, the checks flagged all 43 (two of them only after checks were added for those two; plain "compare with one answer" tests: 33), with no false alarms. 37 of the bugs and all the checks were written by the same person (six bugs came from outside contributors), so this mostly shows the tool works as designed, not how it does on other code. `python scripts/reproduce_all.py` regenerates the tables.
- **AI review claims on 100 repositories (2026-11):** five AI reviewers reviewed 100 public physics repositories. On the 50 that earlier testing had found clean, 119 review claims were each checked by a run: 40 changed a result, 51 were real but minor, 10 were wrong and 18 could not be settled. Counts hold for this sample only; the labels come from two automated checkers following written rules ([preprint, doi:10.5281/zenodo.24224433](https://doi.org/10.5281/zenodo.24224433)).
- **Earlier testing of public repositories (October 2026):** of the first 74 defects reported to authors, 14 were found by a physverify check as such, 11 by running the code at all, and the rest by each repository's test script or by reading ([ledger](https://github.com/rcgiri-physics/physverify/blob/main/results/corpus/LEDGER.md), [results](https://rcgiri-physics.github.io/physverify/results/)).

## Also included

- **A spec without Python:** `[[tool.physverify.ode]]` tables in `pyproject.toml` name the solver, its claimed order and the equations as text ([declarative specs](https://rcgiri-physics.github.io/physverify/declarative/)).
- **Compiled solvers** (C, C++, Fortran, Julia) through their command line ([guide](https://rcgiri-physics.github.io/physverify/compiled/)).
- `physverify mutate` changes the solver one small step at a time and reports which changes the specs catch, so you can see whether your checks can fail ([guide](https://rcgiri-physics.github.io/physverify/mutate/)).
- `physverify confirm` records one suspected defect, its reference and the run that settles it, with a fixed verdict rule ([guide](https://rcgiri-physics.github.io/physverify/confirm/)).
- `physverify scan PATH` reads source code without running it and flags a fixed set of patterns worth a closer look; a clean scan means only that those patterns were not found ([command line](https://rcgiri-physics.github.io/physverify/running/cli/)).
- `physverify references` lists exact reference solutions, and the [sandbox](https://github.com/rcgiri-physics/physverify/tree/main/sandbox) runs code you did not write without network access.

## Limits

Strongest for ODE time integration; PDE checks cover selected cases so far (the heat equation in 1D, 2D and 3D, and 1D transport). Your code needs a way to add a source term for manufactured solutions, or a small wrapper that can itself be wrong. A PASS means these checks found nothing wrong; it does not prove the simulation correct, and it is only as independent as the reference you wrote: see [What a PASS means](https://rcgiri-physics.github.io/physverify/assumptions/).

## Contributors

Thanks to everyone who has contributed a pull request:

- [@techkayacodes](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3Atechkayacodes): driven damped oscillator reference, `check_derivative` step-size diagnosis, `check_order` plateau message
- [@Mazen-alshryfy](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3AMazen-alshryfy): Kepler orbit and 1D wave references, `brownian_paths`, a seeded bug for the benchmark, docs recipes and pitfalls
- [@GVourvachakis](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3AGVourvachakis): Ornstein–Uhlenbeck and stochastic heat-mode references
- [@Tejaa11](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3ATejaa11): geometric Brownian motion reference
- [@hasan2733](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3Ahasan2733): KdV single-soliton reference, overflow and underflow fix in the geometric Brownian motion reference
- [@jseiden12](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3Ajseiden12): leapfrog pitfall in the docs, `check_derivative` corner cases
- [@Daronely](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3ADaronely): viscous Burgers travelling front reference, five seeded bugs for the benchmark
- [@AyushPaul26](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3AAyushPaul26): blackbody flux recipe with units
- [@suirindo](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3Asuirindo): thermodynamic consistency recipe
- [@Aaditya1305](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3AAaditya1305): docs examples for recovering Runge–Kutta coefficients and testing an autonomous-only stepper
- [@flaviomartil](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3Aflaviomartil): torque-free rigid body reference, `check_order` hint
- [@Wareeday](https://github.com/rcgiri-physics/physverify/pulls?q=is%3Apr+is%3Amerged+author%3AWareeday): constants census of SciPy and ASE, CODATA 2022 `epsilon_0` and full-precision `hbar` and `sigma` in `physverify.constants`

## Contributing, citing, licence

Feedback is the most useful contribution: try physverify on a solver you know and tell us what was flagged, what was missed and where you got stuck ([trial report](https://github.com/rcgiri-physics/physverify/issues/new?template=trial_report.md)). Questions, bug reports and small documentation fixes are all welcome; see [CONTRIBUTING.md](https://github.com/rcgiri-physics/physverify/blob/main/CONTRIBUTING.md), the [code of conduct](https://github.com/rcgiri-physics/physverify/blob/main/CODE_OF_CONDUCT.md), [SUPPORT.md](https://github.com/rcgiri-physics/physverify/blob/main/SUPPORT.md) and [SECURITY.md](https://github.com/rcgiri-physics/physverify/blob/main/SECURITY.md) on running untrusted code.

To cite, use [doi:10.5281/zenodo.23534512](https://doi.org/10.5281/zenodo.23534512) or [CITATION.cff](https://github.com/rcgiri-physics/physverify/blob/main/CITATION.cff). Changes: [CHANGELOG.md](https://github.com/rcgiri-physics/physverify/blob/main/CHANGELOG.md); plans: [ROADMAP.md](https://github.com/rcgiri-physics/physverify/blob/main/ROADMAP.md). The methods are standard and other tools do parts of this, some better (NodePy for Runge–Kutta analysis, MASA for manufactured solutions); see [related work and credits](https://rcgiri-physics.github.io/physverify/related-work/). MIT licence, copyright (c) 2026 Ram Chandra Giri.

