# NLMinB (the counterpart of R's `nlminb`)

`NLMinB(f, grad, x0, lower, upper, opts)` minimises `f` over a box with R's
calling shape: `lower` and `upper` are nil or one value per variable (`+-Inf` for a
missing side), `grad` is nil for a finite-difference gradient, and the controls
carry `nlminb`'s names and defaults (`EvalMax` 200, `IterMax` 150, `RelTol` 1e-10).

**It is not PORT.** The contract is "the same optimum within a stated bound", not
PORT's iterates. `NLMinB` runs the package's L-BFGS-B port (`Minimize` with
`LBFGSB`: projected path, generalised Cauchy point, subspace minimisation, a
line search that keeps the iterate in the box) with `Ftol = RelTol`, the
evaluation and iteration limits mapped, and the outcome renamed to `nlminb`'s
codes. A start outside the box is moved onto it. The finite-difference gradient
is a forward difference with step `1.49e-8 * max(1, |x_i|)`, turned backward at
an upper bound so every evaluation stays inside the box.

## What was opened

- Byrd, Lu, Nocedal & Zhu, *A limited memory algorithm for bound constrained
  optimization* (Northwestern TR NAM-08, 1994), pp. 1-5: opened; it describes the
  algorithm `NLMinB` rests on (the L-BFGS-B code of this package).
- R help page `?nlminb` (argument names, defaults, the meaning of `convergence`
  and the messages): opened as text.
- Not opened, by rule: R's sources and the netlib PORT library.

## Return codes

`Result.Status` carries the number in R's message where there is one;
`Success` mirrors R's `convergence == 0`.

| Go constant | code | message | R's message |
|---|---|---|---|
| `NLMinBRelative` | 4 | `relative convergence (4)` | same |
| `NLMinBGradient` | 11 | `projected gradient below GradTol` | none (R has no such test) |
| `NLMinBEvalLimit` | 9 | `function evaluation limit reached without convergence (9)` | same |
| `NLMinBIterLimit` | 10 | `iteration limit reached without convergence (10)` | same |
| `NLMinBFalse` | 8 | `false convergence (8): ...` | `false convergence (8)` |

Never produced: X-convergence (3), absolute function convergence (6), singular
convergence (7) (there is no `AbsTol`, `XTol` or `Scale` option), and R's
`evaluations` split: `Nfev` counts objective evaluations including those of the
finite-difference gradient, while `EvalMax` bounds the evaluations of the
algorithm without them. A NaN objective ends as false convergence, not as an error.

## Stated bound

On the Moré-Garbow-Hillstrom problems of `mgh_test.go` (the seven standard starts
of `testdata/rvectors`), analytic or finite-difference gradient, default controls:

    |f - f*| <= 1e-6 * (1 + |f*|)

Measured worst case 2.2e-8 (Powell singular, whose Hessian is singular at the
solution). Bounded problems are tested by `TestNLMinBBounds`: a corner, an active
upper bound on Rosenbrock (solution `(0.5, 0.25)`), a start on the bound, a start
outside the box, a fixed variable and a one-sided box, each with and without a
gradient, asserting `|x - x*| <= 1e-6`, the objective bound and that no iterate
leaves the box.

## Agreement with R (`testdata/rvectors/nlminb.json`, R 4.6.2, 14 runs)

The vectors are unbounded, so they test the unconstrained path only.
`TestNLMinBAgainstR` runs the 14 runs with R's defaults:

- the optimum is within the bound on **14 of 14**;
- the convergence flag equals R's on **12 of 14**. The two others are Powell
  singular, where R ends without convergence (`iteration limit (10)` with a
  gradient, `false convergence (8)` without) after reaching f = 4e-46 and 9e-40,
  and `NLMinB` converges by relative reduction at f = 2.2e-8;
- on the other runs R stops by X-convergence (3) at f between 1e-25 and 1e-20
  where `NLMinB` stops by relative reduction (4) at f between 1.7e-17 and 2e-11,
  still inside the bound. Iteration counts differ (Go 15-86, R 10-76 on the converged runs).

Performance: see `docs/perf-exempt.md`.
