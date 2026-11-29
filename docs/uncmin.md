# Uncmin (the counterpart of R's `nlm`)

`Uncmin` is a Dennis–Schnabel-style unconstrained minimiser: a Newton-type step
from a positive definite model Hessian, globalised by a backtracking line search
(`UncminLineSearch`, what `nlm` uses) or a dogleg trust region
(`UncminDogleg`), in variables scaled by `TypSize`. The model Hessian is a BFGS
secant approximation (`UncminSecant`, started at `max(|f|, FScale)*I`) or a
forward difference of the gradient (`UncminFiniteDiff`, shifted to positive
definite by `mu*I` when needed). The gradient is analytic or, when nil, forward
differences that switch once to central differences when a global step fails.
The controls carry `nlm`'s names and defaults (`TypSize`, `FScale`, `NDigit` 12,
`GradTol` 1e-6, `StepMax`, `StepTol` 1e-6, `IterLim` 100).

## What was opened

- Byrd, Lu, Nocedal & Zhu, *A limited memory algorithm for bound constrained
  optimization* (Northwestern TR NAM-08, 1994), pp. 1–5: opened, used for NLMinB
  (docs/nlminb.md), not for Uncmin.
- Wikipedia, *Powell's dog leg method*: opened; the dogleg step (Newton step
  inside the radius, else the Cauchy point truncated to the boundary, else the
  segment between them) and the Cauchy step length.
- Wikipedia, *Trust region*: opened; the ratio test (shrink below 1/4, expand
  above 3/4 at the boundary).
- R help pages `?nlm` (argument names, defaults and the meaning of codes 1–5):
  opened as text.
- Schnabel, Koontz & Weiss, *A modular system of algorithms for unconstrained
  minimization* (CU-CS-240-82; ACM TOMS 11(4), 1985): found, **not opened**
  (only the bibliographic record and the abstract-level description of three step
  strategies and analytic or finite-difference gradients were read). The line
  search (quadratic then cubic interpolation, acceptance
  `f(x+lp) <= f(x) + 1e-4 l g.p`) and the BFGS update are written from the
  published descriptions of Dennis & Schnabel's book, which was not opened either.
- Not opened, by rule: R's sources and any UNCMIN source code.

## Return codes

`Result.Status` is `nlm`'s `code`; `Success` is true for 1 and 2.

| Go constant | code | meaning (same as R's documented meaning) |
|---|---|---|
| `UncminGradient` | 1 | relative gradient close to zero: the largest of abs(g_i) * max(abs(x_i), typ_i) / max(abs(f), FScale), in scaled variables, is at most `GradTol` |
| `UncminStep` | 2 | successive iterates within `StepTol` (relative) |
| `UncminNoStep` | 3 | the last global step found no lower point |
| `UncminIterLim` | 4 | iteration limit exceeded |
| `UncminStepMax` | 5 | `StepMax` exceeded five consecutive times |

Differences from R: no `hessian=` output, no `check.analyticals`, no `print.level`
tracing; `Result.Nfev` includes finite-difference evaluations.

## Stated bound

On the Moré–Garbow–Hillstrom problems of `mgh_test.go` (the seven standard starts
of `testdata/rvectors`), for both strategies, both Hessians, analytic or finite-
difference gradient (8 configurations per problem, 56 runs) and the default controls
with `IterLim` 1000:

    |f - f*| <= 1e-6 * (1 + |f*|)        and        Status in {1, 2}

Measured worst case 9.0e-8 (Rosenbrock, finite-difference gradient: the relative-
gradient test at 1e-6 stops there; with an analytic gradient the worst is 6e-10,
Powell singular, whose Hessian is singular at the solution). Freudenstein–Roth
reaches the local minimum 48.98 from the standard start, as R does. Brown–Dennis
f* is tabulated to 7 digits. `TestUncminMGH` asserts the bound and logs every
run.

## Agreement with R (`testdata/rvectors/nlm.json`, R 4.6.2, 14 runs)

`TestUncminAgainstR` runs `Uncmin` with R's defaults (line search, secant Hessian,
`nlm_nograd` = finite differences, `nlm_grad` = analytic gradient).

| | agree | differ |
|---|---|---|
| optimum within the bound | 14 of 14 | none |
| termination code | 10 of 14 | helical valley (both runs), Wood and Powell singular without gradient: Uncmin stops on code 1 where R stops on code 2 |
| iterations | none exactly (Uncmin 13–49, R 16–49; Rosenbrock 37–38 against R's 23–24, Beale 13 against 16) | |
| iterates | **iterates differ from R** | |

The iterates differ because R's initial Hessian scaling, its line-search constants
and its finite-difference step switching are not reproduced; the contract is the
optimum within the bound and the code meanings above, not the trajectory.

## Performance

No timing is claimed: the machine's 1-minute load was 11.6 (> 8) on 2026-11-29.
Recorded in [perf-exempt.md](perf-exempt.md) as a debt: measure against SciPy BFGS
and trust-constr, interleaved, single core, at load below 8. Allocation per
iteration is O(n²) for the factor and a few vectors.
