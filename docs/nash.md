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
the bound there is 1e-6 for all three (measured 4e-9, 2e-13, 1e-13). The
bound for CG holds with `NashOptions.Refined` (below) and `MaxIter` large
enough; with R's default `MaxIter` of 100 CG stops at the iteration limit
(status 1), as R does. On Freudenstein-Roth from the standard start a method
may end at the local minimum 48.98 or the global 0; either counts. The achieved errors are
logged by `TestNashMGH`.

With the default `RelTol` (sqrt of machine epsilon) the guarantee is the
method's own: it stops when f changes by less than `RelTol*(|f|+RelTol)`,
which bounds the last step, not the distance to the optimum.

## SANN

`SANN` is simulated annealing with Metropolis acceptance (Belisle 1992,
doi:10.2307/3214721). Candidate: `x + Scale*T*N(0,1)` per coordinate; accept
when f does not increase, else with probability `exp(-(f(cand)-f(x))/T)`;
temperature `T = Temp / log(((t-1) div TMax)*TMax + e)` at iteration t (t = 1
is the first candidate), constant over blocks of `TMax` evaluations
(`SANNTemperature`). Defaults: `MaxIter` 10000 evaluations, `TMax` 10, `Temp`
10, `Scale` 1. It returns the best point visited, has no convergence test
(Status 0, Nfev = MaxIter) and rejects a non-finite candidate.

The random stream is injectable (`SANNOptions.Rand`, as is the candidate
kernel); the default is a seeded PCG stream, so a run is reproducible per
`Seed`. Draw order per iteration: the candidate's n normals, then one uniform
only when the candidate is worse.

Stated bound (`TestSANNSeededAndBound`): on the 2-D sphere from (1, 1) with
`Temp` 1, `Scale` 0.1 and 20000 evaluations, seeds 1 to 5 all end with
f <= 1e-2. SANN is a global, low-precision method: the final precision is set
by the cooling, not by a tolerance, and the MGH 1e-7 bound of the other three
does not apply. The exact walk is held by a scripted stream
(`TestSANNScriptedWalk`).

SANN and R: R's run depends on its own stream (Mersenne-Twister seeded by
`set.seed`, inversion normals), which this module does not reimplement, so
iterates differ from R's `SANN` vectors (go-embedded-r/optim-vectors,
`sann.json`) for the same seed. The schedule and acceptance rule are
Belisle's and the draw order is the one stated above (not checked against R's);
a caller that has R's stream (go-embedded-r) plugs it
in through `SANNOptions.Rand` and compares against the vectors there.

## R iterates

Compared with the black-box R 4.6.2 runs of go-embedded-r/optim-vectors v0.1.0
(`testdata/rvectors`, `rvectors_test.go`; R's sources were not read):

- Nelder-Mead: evaluation count, code and value are R's on all 7 problems.
- BFGS: gradient count and code are R's on all 14 runs; the evaluation count
  too with an analytic gradient (within one in two runs); value to 1e-9.
- CG (R defaults, `maxit` 100): the code (19 runs hit the limit) and the
  gradient count are R's on all 21 runs, the function count on 16 and the
  value on those 16. The other 5 (Polak-Ribiere on four problems,
  Beale-Sorenson on Wood) drift after dozens of iterations, where the order of
  the sums in the test problems decides the last bit.

Two facts about R's CG were read off its traces and are reproduced by default:
the accepted line-search step is always moved to half its length (the
quadratic interpolation uses the accepted value as its base), and the
convergence test is the beta numerator itself (so a Polak-Ribiere run can
restart where a norm test would stop). The first makes R's CG slow; the
second made an earlier version of this port stop at f = 7e-3 on Powell
singular. `NashOptions.Refined` replaces both (true quadratic fit, norm test,
negative beta clamped to a restart) and is what the 1e-7 bound above uses.

Counts
(`Nfev`, `Njev`) follow Nash's bookkeeping (BFGS and CG count gradient
evaluations as `Njev`; finite-difference evaluations are added to `Nfev`, which
R's reported function count excludes).
Without a user gradient the central difference step is `NDEps` (default 1e-3,
unscaled), as documented for R's `ndeps`.

## Performance

No timing claim yet: see `docs/perf-exempt.md`.
