# Order of convergence

**Question:** does the error shrink as fast as the method promises?

Before comparing final errors, run `physverify.check_time_grid(t, t0, t_end)` to check that output times increase strictly, stay in bounds and reach the requested endpoint within round-off.

Every study on this site ends in `check_order(hs, errors, expected)`. If you already run your own convergence study, you can call it directly.

```python
--8<-- "docs/examples/check_order_direct.py"
```

Output:

```text
--8<-- "docs/examples/output/check_order_direct.txt"
```

## How the verdict is decided

- The observed order is fitted on the finest resolutions (`fit_points`, default 4) whose errors are above the round-off floor.
- **PASS** when it lies within `tol_low` below and `tol_high` above the expected order (defaults 0.3 and 1.0; `tol=` sets both). Higher than expected is allowed, because some problems superconverge. A NaN or negative band raises ValueError; `float("inf")` removes that side of the band. Complex errors count by their size.
- **EXACT** when every error is below the floor (default 1e-12, scaled by the solution's size): the code reproduced the solution, so the order cannot be measured.
- **INCONCLUSIVE** when fewer than two errors are above the floor. The message says so, and that coarser resolutions are needed.

## Choosing step sizes

- Use at least four resolutions, each twice the previous.
- Keep the finest error well above round-off (about 1e-11). For a 4th-order method that often means *coarser* steps than you would use in production.
- Count steps, do not test times: run exactly `n` steps of size `t_end / n`. See [Convergence-study pitfalls](../pitfalls.md).

## How sure is the fitted order?

`physverify.order.fit_order_error(hs, errors)` returns the fitted order with its standard error from the scatter about the line: 3.9 with 0.05 supports order 4, 3.9 with 0.6 supports nothing yet. For three solutions of a quantity on grids refined by a constant ratio, `gci(f_fine, f_medium, f_coarse, r)` gives the observed order, the Richardson extrapolate and the grid convergence index, a relative error band on the fine solution (Roache 1994; Celik et al., *J. Fluids Eng.* 130, 078001, 2008), and says when the convergence is oscillatory.


## Errors estimated by Monte Carlo

When each error is a sample mean (the strong error of an SDE scheme, E|X_N - X(T)|), pass its standard
error too: `check_order_mc(hs, errors, stderr, expected)`. It fits the order with weights from the standard
errors and gives PASS only when the 99% confidence interval of the order lies inside the band, FAIL when the
interval lies wholly outside, and INCONCLUSIVE in between: then more paths or more step sizes are needed.
The rates measured on synthetic data are in its docstring.

Draw **new Brownian paths for every step size**: the fit treats the errors at different step sizes as
independent (`brownian_paths(ns, t_end, paths, ref_factor=16, rng=...)` draws fresh fine increments per step
size and returns them summed onto the coarse grid alongside the fine increments). Within one path, use the same increments for the scheme and the exact solution (geometric
Brownian motion has one), or the error includes the sampling difference. With that design, on geometric
Brownian motion (1000 seeds, 4000 paths per step size, N = 8 to 256), Euler-Maruyama at order 0.5 and
Milstein at order 1 passed in every run, and the 99% interval missed the slope of a 2 000 000-path reference
run in 6 and 8 runs of 1000 (10 expected); `scripts/order_mc_rates.py` repeats it. Coarsening one set of
fine paths for every step size makes the errors correlated. On that problem the interval still covered, but
in a constructed model from an outside review it missed the true slope in 1484 of 5000 runs, against 34 of
5000 with independent paths, so that design is not supported.
