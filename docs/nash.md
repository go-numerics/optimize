# Nash's compact methods

`NelderMeadNash`, `BFGSNash` and `CGNash` implement J. C. Nash, *Compact
Numerical Methods for Computers* (1990), algorithms 19, 21 and 22. They are the
counterparts of the methods behind R's `optim(method = "Nelder-Mead" | "BFGS" |
"CG")` and are separate from the SciPy-style `Minimize` methods.

Source status: the book is behind a publisher paywall and was not opened. The
algorithms are written from their published descriptions (Nelder & Mead 1965;
Fletcher 1970 for the inverse-Hessian update; Fletcher & Reeves 1964, Polak &
Ribière 1969 and Beale/Sorenson for the CG formulas). No R source was read.

## Stated bound

With `RelTol = 1e-12` and an analytic gradient, on the Moré-Garbow-Hillstrom
problems of `mgh_test.go` (Rosenbrock, Beale, helical, Wood, Powell singular,
Freudenstein-Roth, Brown-Dennis m = 20):

    |f - f*| <= 1e-7 * (1 + |f*|)

for all three methods (Brown-Dennis f* is tabulated to 7 digits). Powell
singular, whose Hessian is singular at the solution, converges only linearly:
the bound there is 1e-6 for all three (measured 4e-9, 2e-13, 1e-13). CG
once stopped early at 7e-3 there because the Polak-Ribiere numerator
g.(g-c), which is negative far from the optimum, doubled as the convergence
test; convergence now tests the gradient norm alone and a negative beta is
clamped to zero (a steepest-descent restart). On Freudenstein-Roth from the standard start a method may end at the
local minimum 48.98 or the global 0; either counts. The achieved errors are
logged by `TestNashMGH`.

With the default `RelTol` (sqrt of machine epsilon) the guarantee is the
method's own: it stops when f changes by less than `RelTol*(|f|+RelTol)`,
which bounds the last step, not the distance to the optimum.

## R iterates

Status: **iterates differ from R** until a trace from R is compared. Counts
(`Nfev`, `Njev`) follow Nash's bookkeeping (BFGS and CG count gradient
evaluations as `Njev`; finite-difference evaluations are added to `Nfev`).
Without a user gradient the central difference step is `NDEps` (default 1e-3,
unscaled), as documented for R's `ndeps`.

## Performance

No timing claim yet: see `docs/perf-exempt.md`.
