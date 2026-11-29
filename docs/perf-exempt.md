# Public functions without a performance case

Read by `refbench` in the CI mode (`cd bench && go test -run TestPerf .`): every
public function of the module has a case in `bench/perf_test.go` or is named here
with its reason. The method and the table are in [perf.md](perf.md). A row here
is a debt or a deliberate absence, not a verdict.

## Result accessors and constructors (no solver, no SciPy counterpart)

`OptimizeResult` attributes are plain NumPy arrays in SciPy; here the slices are
the fields and these methods copy one into an `ndarray`, once per call.

- `CurveFitResult.PcovArray`: copies `Pcov` into an n×n ndarray.
- `CurveFitResult.Perr`: square roots of the covariance diagonal (`np.sqrt(np.diag(pcov))`, a one-line NumPy expression).
- `CurveFitResult.PoptArray`: copies `Popt` into an ndarray.
- `LPResult.XArray`: copies `X` into an ndarray.
- `LSResult.JacArray`: copies `Jac` into an ndarray.
- `LSResult.XArray`: copies `X` into an ndarray.
- `LeastsqResult.CovXArray`: copies `CovX` into an ndarray.
- `LeastsqResult.FjacArray`: copies `Fjac` into an ndarray.
- `LeastsqResult.Success`: compares `Ier` with 1..4.
- `LeastsqResult.XArray`: copies `X` into an ndarray.
- `Result.HessInvArray`: copies `HessInv` into an ndarray.
- `Result.XArray`: copies `X` into an ndarray.
- `RootResult.FjacArray`: copies `Fjac` into an ndarray.
- `RootResult.XArray`: copies `X` into an ndarray.
- `Float`: pointer constructor for an optional option.
- `Int`: pointer constructor for an optional option.
- `Unbounded`: returns the free interval.

## R-compatible entry points (the reference is R, not scipy.optimize)

The reference of these is R (`uniroot`, `polyroot`, `optim`), which the refbench
worker does not drive and which is not installed on the machine that wrote them:
a debt, to be measured against R single core when a host with R is available.

- `BrentqExtend`: R `uniroot(extendInt=)`; the solve itself is `Brentq`, which has a row.

## Quadratic programming (SciPy has no QP solver)

Measured against OSQP and the `quadprog` package by `tools/qpbench`
(docs/perf.md, "Quadprog"); SciPy 1.18.1 offers `linprog` and `minimize` only,
so the reference of this campaign has nothing to time. Allocation counts of the
solver are covered by `qp_bench_test.go` (`-benchmem`).

- `Quadprog`: no scipy.optimize reference; see above.
- `NewQPSolver`: as `Quadprog`.
- `QPSolver.Solve`: as `Quadprog`.
- `QPSolver.UpdateQ`: as `Quadprog` (warm-start API, no SciPy equivalent).
- `QPSolver.UpdateBounds`: as `QPSolver.UpdateQ`.
- `QPSolver.UpdateMatrixValues`: as `QPSolver.UpdateQ`.
- `QPSolver.WarmStart`: as `QPSolver.UpdateQ`.

## Polynomial roots (the reference is R / NumPy, measured later)

- `Polyroot`: R `polyroot` is not installed on the machine that wrote it and `numpy.roots` (a companion-matrix eigenproblem) is outside the scipy.optimize row set: a debt, to time against both single core.

## Nash's compact methods (the reference is SciPy Nelder-Mead / BFGS / CG, timing deferred)

- `BFGSNash`: as `NelderMeadNash`.
- `CGNash`: as `NelderMeadNash`.
- `SANN`: SciPy has no annealing counterpart with this schedule (`dual_annealing` is a different algorithm), and the 1-minute load was 12.8 (> 8) on 2026-11-29, so no timing is claimed. The cost is MaxIter objective evaluations plus n normal draws each; a debt: time the per-iteration overhead against the objective at load below 8.
- `PolyrootContext`: `Polyroot` with a conjugate-order option and a `ctx.Err()` poll per sweep and per 64 roots; the iteration is the one of `Polyroot` (same debt: time against R `polyroot` and `numpy.roots`, single core), and the 1-minute load was above 8 on 2026-11-29, so no timing is claimed. The added cost is one `ctx.Err()` per sweep and per 64 roots, to be measured against `Polyroot` at load below 8.
- `Uncmin`: R `nlm` has no timing partner here and SciPy's BFGS / trust-constr are different algorithms, so the comparison is time to a stated f-bound; the 1-minute load was 11.6 (> 8) on 2026-11-29, so no timing is claimed. A debt: measure against SciPy BFGS and trust-constr, interleaved, single core, at load below 8.
- `NLMinB`: a thin layer over `Minimize` with `LBFGSB` (whose timing against SciPy's L-BFGS-B is measured with that method); R's `nlminb` is a different algorithm (PORT) with no timing partner here, and the 1-minute load was 51.9 (> 8) on 2026-11-29, so no timing is claimed. A debt: measure `NLMinB` against `scipy.optimize.minimize(method='L-BFGS-B')` with the same bounds, interleaved, single core, at load below 8.
- `SANNTemperature`: a scalar formula, one log and one division, evaluated once per TMax block of `SANN`; nothing to time apart from `SANN`.
- `NelderMeadNash`: the SciPy counterparts exist (`minimize` Nelder-Mead, BFGS, CG) but the machine's 1-minute load was 15 (> 8) when this was written, so no timing is claimed; the methods differ from SciPy's in algorithm (different line search, no Wolfe conditions), so the comparison is time to a stated f-bound. A debt: measure interleaved, single core, at load below 8.

## Random sources (a port of NumPy's generators, not a scipy.optimize function)

The reference of these is `numpy.random.Generator` / `RandomState`, outside the
scipy.optimize row set; the streams are verified bit for bit by the package's
fixtures (`rng.go`), and every global optimiser row above draws from them.
A NumPy-vs-Go row for the generators is a follow-up.

- `NewRNG`: constructor.
- `NewLegacyRNG`: constructor.
- `RNGFromGenerator`: constructor.
- `RNGFromRandomState`: constructor.
- `RandomSource.Float64`: scalar draw, `Generator.random()`.
- `RandomSource.Uniform`: scalar draw, `Generator.uniform()`.
- `RandomSource.FillUniform`: array draw, `Generator.uniform(size=)`.
- `RandomSource.IntN`: scalar draw, `Generator.integers()`.
- `RandomSource.FillIntN`: array draw, `Generator.integers(size=)`.
- `RandomSource.ShuffleInt64`: `Generator.shuffle` of an int64 array.
