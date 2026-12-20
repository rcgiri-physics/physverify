# Roadmap

Where physverify stands and what may come next. Nothing here is promised or scheduled; the order is a rough guess at what would help users most. Suggestions are welcome as [GitHub issues](https://github.com/rcgiri-physics/physverify/issues). The roadmap as it stood until 2026-11-28, with the October plan for `scan`, is kept in [docs/history/roadmap-2026-11.md](docs/history/roadmap-2026-11.md).

## Principles

- **Evidence before features.** Independent trial reports (see CONTRIBUTING.md) come before new check families.
- **Independence of the reference is the first concern.** Every recipe and template asks for equations written from the physics, and for a second, independent check.
- **A PASS is a bounded claim.** Every output says what was tested; [What a PASS means](docs/assumptions.md) says what was not.
- **Deepen before widening.** Coverage grows where it adds value for ODE/PDE time integration, convergence or conservation. Statistical (Monte Carlo) checks grow carefully: each new one with its false-alarm rate and power measured over repeated seeds.
- **Every published number is regenerable** with `python scripts/reproduce_all.py`, or says why not.
- **Confirm suspected defects rather than hunt for them.** Reading code (by a person or an AI reviewer) finds many suspicions; physverify settles them by running the code against an independent reference. `scan` stays a fast, safe first pass with no new rules (decided 2026-11-14).

## Released

| Version | Date | Main additions |
|---|---|---|
| 0.5.0 | 2026-10-24 | `physverify scan` (static checks); the benchmark moved out of the installed package |
| 0.6.0 | 2026-10-26 | `scan --run` probes, in the sandbox only |
| 0.7.0 | 2026-10-31 | checks from the daily corpus sessions; `fit_order_error`, `gci`; real tableaux in `check_tableau` |
| 0.8.0 | 2026-11-15 | `physverify confirm`: one suspected defect, one run, one recorded verdict |
| 0.9.0 | 2026-11-21 | checks from the Runge-Kutta table census: Rosenbrock and W-methods, IMEX coupling, dense output |
| 0.9.1 | 2026-11-21 | fixes for checks that could report success when they should not |
| 0.10.0 | 2026-11-30 | 2D and 3D heat checks, long-run energy drift, units, Monte Carlo order; declarative specs, compiled solvers, `mutate`; `scan` in CI; a correctness round and two audit rounds |
| 0.12.0 | 2026-12-20 | index-1 DAE conditions for Rosenbrock methods, SSP coefficient, `check_time_grid`, checks for printed paper claims |
| 0.11.0 | 2026-12-07 | residual audit, low-storage RK tables, contributed exact references; `physverify mcp` and six `scan --run` probes removed |

## In 0.12.0

Listed under 0.12.0 in the [changelog](CHANGELOG.md):

- **Rosenbrock methods for DAEs:** `check_rosenbrock(..., claimed_dae=p)` checks the index-1 DAE order conditions (no. 18-40, Steinebach 2023) and Jax's inexact-Jacobian conditions 45-47.
- **IMEX and SSP:** `ssp_coefficient` and `check_ssp`; `check_additive` covers pairs whose parts have different nodes.
- **Checks for claims printed in papers:** splitting and composition order, multistep order and error constants, residuals of printed solutions, equilibria and their stability, root-finder order, `check_reproduction_number`.
- **From contributors:** `check_time_grid` (#226).

## Open, in rough order

1. **Runge-Kutta catalogue v0.2** ([runge-kutta-catalog](https://github.com/rcgiri-physics/runge-kutta-catalog)): outcomes refreshed from each library, then the IMEX pairs, dense output, splitting and multistep results already checked in the census.
2. **Real steppers whose tables pass:** run a few libraries' own stepping code on an autonomous problem and on y′ = y cos t, with a separate verdict for the endpoint order, the error estimate and the dense output.
3. **Smaller items:** IMEX stiff-order conditions; wave and advection-diffusion checks after heat; whole PDE order studies from SymPy; stochastic checks that stop sampling once the result is decisive.
4. **Next census of hand-copied tables:** quadrature rules first (Gauss-Kronrod, Lebedev, Gauss-Jacobi), then finite-difference stencils, then physical constants against CODATA 2022.
5. **1.0:** freeze the API, remove what is deprecated, and move from Alpha to Beta.

## Not planned

- New `scan` rules or stages (2026-11-14: #17, #18, #19, #20 and #55 closed as not planned).
- A general bug rate for physics code: the corpus counts describe their samples only.
