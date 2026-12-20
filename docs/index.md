# physverify — code verification for numerical simulation

**Test whether simulation code behaves as the mathematics predicts.** Check convergence order, agreement with exact or manufactured solutions, conservation laws, and time-integration coefficients.

A simulation can run, draw nice plots and still be wrong: a minus sign in the wrong place, a factor of 2 missing, a time step that is off by one. Ordinary tests often miss these, because nobody knows the exact answer for a real simulation. The mathematics still predicts things you can test, and physverify runs those tests and explains each result in plain words. Its strongest coverage is ODE time integration; PDEs are covered in selected cases.

```bash
pip install physverify
physverify demo
```

![Error against step size: the correct solver follows the slope-2 line, the broken one levels off](images/convergence.svg)


**Run it on every push:** add the [GitHub Action](ci.md) to your workflow; a failed check fails the job.

```yaml
      - uses: rcgiri-physics/physverify@v0.12.0
        with:
          specs: tests/verify_*.py
```

**Before trusting a PASS**, read [What a PASS means](assumptions.md): the checks are only as independent as the reference equations you write.

## What it checks

| Check | The question it answers | Example |
|---|---|---|
| [Manufactured solutions](checks/manufactured-solutions.md) | Does the code solve *these* equations? | A midpoint method with a half-step typo |
| [Order of convergence](checks/order.md) | Does the error shrink as fast as the method promises? | Hand in your own step sizes and errors |
| [Reference solutions](checks/reference.md) | Does it agree with an independent, more accurate solution? | A pendulum |
| [Conserved quantities and budgets](checks/conservation.md) | Is energy kept? Does heat leak through an insulated wall? | Velocity Verlet, a 1D heat solver |
| [Exact patch tests](checks/patch.md) | Does it reproduce a solution it should get exactly? | A stage evaluated at the wrong time |
| [Runge-Kutta tables](checks/runge-kutta.md) | Do the coefficients have the order and stability their name says? | A table labelled order 3 that is order 2 |
| [Exact references](checks/exact-references.md) | Does it match a known closed-form result? | Morse oscillator energy levels |
| [Statistics](checks/statistics.md) | Do the error bars mean what they say? Is a Monte Carlo sampler correct? | 68% intervals that cover 30% |
| [A suspected bug](ai-review.md) | Is this claim from a review (yours or an AI's) true? | A power spectrum deconvolved by W instead of W² |

Every example on this site is a small script in [`docs/examples/`](https://github.com/rcgiri-physics/physverify/tree/main/docs/examples), and the output shown is what it printed.

## What a result looks like

```text
mms        PASS   midpoint damped oscillator: observed order 2.04 (expected 2)
reference  PASS   midpoint damped oscillator: observed order 2.01 (expected 2)
mms        PASS   midpoint damped oscillator (whole trajectory): observed order 2.02 (expected 2)
patch      EXACT  midpoint damped oscillator: reproduced to round-off (largest error 2.7e-15), as designed
4 of 4 checks passed
```

Each check reports **PASS**, **FAIL**, **EXACT** (reproduced to round-off), **INCONCLUSIVE** (the errors could not be measured; the message says why), **ERROR** (the code crashed) or **SKIP** (an optional package is missing).

## Does it work?

- **Runge–Kutta table census (2026-11):** 847 tables from 34 libraries checked against their order conditions; 791 pass and 39 fail. Reports to the libraries and the maintainers' replies are counted on [the census page](census.md), with dates; the tables are published as [runge-kutta-catalog](https://github.com/rcgiri-physics/runge-kutta-catalog) ([doi:10.5281/zenodo.24412889](https://doi.org/10.5281/zenodo.24412889)).
- **Confirming review claims (100 repositories, 2026-11):** five AI reviewers reviewed 100 public physics repositories. On the 50 that earlier testing had found clean, 119 review claims were each checked by a run: 40 changed a result (33 distinct defects in 19 repositories), 51 were real but minor, 10 were wrong and 18 could not be settled. So review finds real defects that testing missed, and a run is what tells them from the wrong ones. Counts within this sample only; see [Checking an AI code review](ai-review.md).

![Of 119 claims checked on repositories tested clean: 40 changed a result, 51 were real but minor, 10 were wrong, 18 stayed open](images/claim-outcomes.svg)

- **Seeded bugs:** of 43 bugs added one at a time to five small solvers, it caught all 43 (two of them only after checks were added for those two), with no false alarms on the bug-free versions. 37 of the bugs and all the checks were written by the same person (six bugs came from outside contributors), so this mostly shows the tool works as designed; it is not a promise about other code.
- **Public repositories:** it was tried on more than 500 public physics repositories in a locked-down container and found confirmed bugs in some of them; see [Results on real code](results.md).

## Where to go next

- New here: [Getting started](getting-started.md), then [How it works](how-it-works.md).
- Have a solver to check: [Recipes](recipes.md).
- Have a suspected bug to settle: [Confirming one suspected defect](confirm.md), or a whole list from a review: [Checking an AI code review](ai-review.md).
- Want it on every push: [Continuous integration](ci.md).

## Citing

If physverify helps your work, please cite it: [doi:10.5281/zenodo.23534512](https://doi.org/10.5281/zenodo.23534512) (all versions; each release also has its own DOI on Zenodo).

physverify is actively evolving (version 0.12.0), welcoming contributions and test cases from the computational physics community. Status: under active development and maintenance, tested on a growing corpus of public physics codes; releases come at milestones. See [how to help](https://github.com/rcgiri-physics/physverify/blob/main/CONTRIBUTING.md) and [GitHub issues](https://github.com/rcgiri-physics/physverify/issues).
