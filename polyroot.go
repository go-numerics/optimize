package optimize

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"sort"
)

// ErrNoConvergence reports an iteration that ran out of sweeps; the result
// returned with it is the best iterate.
var ErrNoConvergence = errors.New("optimize: no convergence")

// Polyroot returns the complex roots of the polynomial
//
//	coef[0] + coef[1]·z + … + coef[n]·zⁿ
//
// (coefficients in increasing order, as R's polyroot takes them), by the
// Ehrlich–Aberth simultaneous iteration (Ehrlich 1967, Aberth 1973) started
// on Bini's circle of radius from the Cauchy-type bound, with the
// reversed-polynomial evaluation for |z| > 1 so that high degrees do not
// overflow. Leading zero coefficients lower the degree and a zero constant
// term gives exact zero roots. The roots are returned by increasing modulus
// (ties by argument), the order R's polyroot lists them in for well separated
// moduli; this is a different algorithm from R's Jenkins–Traub, so equality
// is within the stated bound, not bit for bit.
//
// The polynomial and its derivative are evaluated by plain Horner while the
// pass shows them accurate (|p| and |p'| above 16·n·eps times their own
// condition scales Σ|c_k||z|^k and Σk|c_k||z|^(k-1), accumulated in the same
// pass), and by the compensated Horner scheme (Graillat, Langlois & Louvet
// 2005: error-free transformations, FMA products), accurate as if computed in
// twice the working precision, otherwise: near a root, where the plain
// evaluation is all noise. Well-conditioned inputs (random coefficients) so
// run at the plain speed of v0.16.0 with the same allocations (measured
// under load, see the pull request); the compensated evaluation is only
// paid for where it changes the answer. A plain
// Horner evaluation has noise eps·Σ|c_k||z|^k, which for the Chebyshev
// polynomial T40 near ±1 is as large as the spacing of the roots (two roots
// collapsed onto one, 75 evaluation-noise units of error); the compensated
// evaluation returns every root of T20, T30, T40 and T50 distinct and within
// a few ulp (asserted in TestPolyrootChebyshev against 400-bit roots). For a
// simple root z the error is bounded by the final rounding plus the
// compensated noise (n·eps)²·Σ|c_k||z|^k / |p'(z)|. No allocation is added.
//
// An all-zero or empty coefficient slice is an ErrInput; non-finite
// coefficients too. A failure to converge in 500 sweeps (multiple or
// clustered roots at the limit of the precision) returns the best iterate
// together with ErrNoConvergence.
//
// Polyroot is PolyrootContext with context.Background() and nil options.
//
// Divergence from R, documented and kept: R's polyroot fails with "root
// finding code failed" on some large random inputs (observed black-box on
// runif(1500)); this implementation converges on them and returns the roots.
func Polyroot(coef []complex128) ([]complex128, error) {
	return PolyrootContext(context.Background(), coef, nil)
}

// ConjugateOrder selects how roots of equal modulus are listed.
type ConjugateOrder int

const (
	// ArgumentOrder (the zero value) lists roots of equal modulus by
	// increasing argument in (-π, π]: a conjugate pair comes negative
	// imaginary part first.
	ArgumentOrder ConjugateOrder = iota
	// PositiveImagFirst lists roots of equal modulus by increasing |argument|
	// and, for the two members of a conjugate pair, the one with positive
	// imaginary part first, as R's polyroot lists them.
	PositiveImagFirst
)

// PolyrootOptions configures PolyrootContext. A nil *PolyrootOptions is the
// zero value.
type PolyrootOptions struct {
	// ConjugateOrder orders roots of equal modulus (relative tolerance 1e-12).
	ConjugateOrder ConjugateOrder
}

// ctxPollRoots bounds the work between two polls of ctx inside a sweep: ctx
// is polled at the start of every sweep and then every ctxPollRoots roots, so
// cancellation is noticed within ctxPollRoots Newton steps of O(degree) each
// plus the same number of O(degree) correction sums.
const ctxPollRoots = 64

// PolyrootContext is Polyroot with an order option and cancellation. ctx.Err()
// is polled before the first sweep, at the start of every sweep and every 64
// roots within a sweep; on cancellation it returns nil and ctx.Err() (the
// error is ctx's own, so errors.Is(err, context.Canceled) holds).
func PolyrootContext(ctx context.Context, coef []complex128, opts *PolyrootOptions) ([]complex128, error) {
	var o PolyrootOptions
	if opts != nil {
		o = *opts
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	for _, c := range coef {
		if cmplx.IsNaN(c) || cmplx.IsInf(c) {
			return nil, fmt.Errorf("%w: non-finite coefficient", ErrInput)
		}
	}
	n := len(coef)
	for n > 0 && coef[n-1] == 0 {
		n--
	}
	if n == 0 {
		return nil, fmt.Errorf("%w: zero polynomial", ErrInput)
	}
	c := append([]complex128(nil), coef[:n]...)
	// Exact zero roots.
	nz := 0
	for nz < len(c)-1 && c[nz] == 0 {
		nz++
	}
	c = c[nz:]
	deg := len(c) - 1
	roots := make([]complex128, 0, deg+nz)
	for range nz {
		roots = append(roots, 0)
	}
	z, err := aberth(ctx, c) // no roots for a constant: deg == 0 gives an empty z
	if err != nil && !errors.Is(err, ErrNoConvergence) {
		return nil, err
	}
	roots = append(roots, z...)
	sort.SliceStable(roots, func(i, j int) bool {
		ai, aj := cmplx.Abs(roots[i]), cmplx.Abs(roots[j])
		if math.Abs(ai-aj) > 1e-12*math.Max(ai, aj) {
			return ai < aj
		}
		if o.ConjugateOrder == PositiveImagFirst {
			pi, pj := math.Abs(cmplx.Phase(roots[i])), math.Abs(cmplx.Phase(roots[j]))
			if math.Abs(pi-pj) > 1e-12 {
				return pi < pj
			}
			return imag(roots[i]) > imag(roots[j])
		}
		return cmplx.Phase(roots[i]) < cmplx.Phase(roots[j])
	})
	return roots, err
}

// aberth solves a polynomial with c[0] != 0 and c[deg] != 0, deg >= 1. It
// returns ctx.Err() as soon as ctx is done (see ctxPollRoots).
func aberth(ctx context.Context, c []complex128) ([]complex128, error) {
	return aberthSweeps(ctx, c, maxSweeps)
}

// maxSweeps bounds the Ehrlich–Aberth sweeps before ErrNoConvergence.
const maxSweeps = 500

// aberthSweeps is aberth with the sweep limit as a parameter (so that the
// ErrNoConvergence path can be tested without a polynomial that defeats the
// iteration).
func aberthSweeps(ctx context.Context, c []complex128, sweeps int) ([]complex128, error) {
	deg := len(c) - 1
	if deg == 1 {
		return []complex128{-c[0] / c[1]}, nil
	}
	// Starting points: a circle whose radius is the geometric mean bound
	// |c0/cn|^(1/n), with an irrational angular offset so that no start is
	// symmetric with a root.
	r := math.Pow(cmplx.Abs(c[0]/c[deg]), 1/float64(deg))
	// Cauchy-type safeguard for polynomials with a dominant middle term.
	var maxRatio float64
	for k := 1; k <= deg; k++ {
		if c[deg-k] != 0 {
			maxRatio = math.Max(maxRatio, math.Pow(cmplx.Abs(c[deg-k]/c[deg]), 1/float64(k)))
		}
	}
	if maxRatio > 0 && r < maxRatio/2 {
		r = maxRatio / 2
	}
	z := make([]complex128, deg)
	for i := range z {
		z[i] = cmplx.Rect(r, 2*math.Pi*float64(i)/float64(deg)+0.4)
	}
	done := make([]bool, deg)
	for sweep := 0; sweep < sweeps; sweep++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		all := true
		for i := range z {
			if done[i] {
				continue
			}
			if i%ctxPollRoots == ctxPollRoots-1 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			ratio, settled := newtonRatio(c, z[i]) // p/p'
			var s complex128
			for j := range z {
				if j != i {
					s += 1 / (z[i] - z[j])
				}
			}
			w := ratio / (1 - ratio*s)
			if cmplx.IsNaN(w) || cmplx.IsInf(w) {
				// A coincident iterate: nudge it and carry on.
				z[i] += complex(1e-8*(1+cmplx.Abs(z[i])), 1e-8)
				all = false
				continue
			}
			z[i] -= w
			// One last step is taken from a settled iterate, then it rests.
			if settled || cmplx.Abs(w) <= 2*epsmch*cmplx.Abs(z[i]) || ratio == 0 {
				done[i] = true
			} else {
				all = false
			}
		}
		if all {
			return z, nil
		}
	}
	return z, ErrNoConvergence
}

// newtonRatio returns p(z)/p'(z) (0 when p(z) == 0), evaluating the reversed
// polynomial when |z| > 1 to avoid overflow.
//
// settled is true when |p(z)| is below the rounding noise of its own
// evaluation (a running bound, Σ|c_k||z|^k times 4·n·eps), so that no
// further step can improve z: ill-conditioned polynomials stop there
// instead of exhausting the sweeps.
func newtonRatio(c []complex128, z complex128) (ratio complex128, settled bool) {
	n := len(c) - 1
	// Compensated Horner (Graillat–Langlois–Louvet): the evaluation is as
	// accurate as in twice the working precision, so its remaining noise is
	// of the order (n·eps)²·Σ|c_k||z|^k, the γ_{2n}² term of their bound.
	noise := 4 * float64(n) * epsmch
	noise *= noise
	// The forward Horner sum needs |z|^n to stay finite: once it overflows
	// (an Inf or NaN survives to the end of the recurrence) the reversed
	// polynomial is evaluated at 1/z, which costs one rounding of 1/z and is
	// only used there.
	az := cmplx.Abs(z)
	if p, dp, a, ad := plainHorner(c, z, az); finiteC(p) && finiteC(dp) {
		if plainTrusted(p, dp, a, ad, n) {
			return p / dp, false
		}
		p, dp, a = compHorner(c, z, az)
		if p == 0 {
			return 0, true
		}
		return p / dp, cmplx.Abs(p) <= noise*a
	}
	t := 1 / z
	at := cmplx.Abs(t)
	// q(t) = Σ c[k] t^(n-k): Horner over increasing k.
	q, dq, a, ad := plainHornerRev(c, t, at)
	if plainTrusted(q, dq, a, ad, n) {
		return z / (complex(float64(n), 0) - t*dq/q), false
	}
	q, dq, a = compHornerRev(c, t, at)
	if q == 0 {
		return 0, true
	}
	// p/p' = z / (n - t q'/q)
	return z / (complex(float64(n), 0) - t*dq/q), cmplx.Abs(q) <= noise*a
}

func finiteC(z complex128) bool { return !cmplx.IsNaN(z) && !cmplx.IsInf(z) }

// plainTrustFactor is how many times larger than its own rounding-noise bound
// (n·eps times the condition scale) a plain Horner value must be before the
// step is taken from it: the relative error of p and p' is then below
// 1/plainTrustFactor, which leaves the Aberth step's convergence unharmed.
// Below it the evaluation is repeated by the compensated scheme.
const plainTrustFactor = 16

// plainTrusted reports whether the plain Horner values p, dp (with condition
// scales a = Σ|c_k||z|^k and ad = Σk|c_k||z|^(k-1)) are accurate to well
// under their own size, so the compensated evaluation is not needed. A zero p
// is never trusted (it is an exact root or a cancellation).
func plainTrusted(p, dp complex128, a, ad float64, n int) bool {
	u := plainTrustFactor * float64(n) * epsmch
	return cmplx.Abs(p) > u*a && cmplx.Abs(dp) > u*ad
}

// plainHorner is the plain Horner evaluation of p and p' with the two
// condition scales of plainTrusted, accumulated in the same pass.
func plainHorner(c []complex128, z complex128, az float64) (p, dp complex128, a, ad float64) {
	n := len(c) - 1
	p = c[n]
	a = cmplx.Abs(c[n])
	for k := n - 1; k >= 0; k-- {
		dp = dp*z + p
		p = p*z + c[k]
		ad = ad*az + a
		a = a*az + cmplx.Abs(c[k])
	}
	return
}

// plainHornerRev is plainHorner on the coefficients in decreasing order of
// power, i.e. Σ c[k] t^(n-k).
func plainHornerRev(c []complex128, t complex128, at float64) (q, dq complex128, a, ad float64) {
	n := len(c) - 1
	q = c[0]
	a = cmplx.Abs(c[0])
	for k := 1; k <= n; k++ {
		dq = dq*t + q
		q = q*t + c[k]
		ad = ad*at + a
		a = a*at + cmplx.Abs(c[k])
	}
	return
}

// twoSum is Knuth's error-free sum: x = fl(a+b), a+b = x+y exactly.
func twoSum(a, b float64) (x, y float64) {
	x = a + b
	z := x - a
	y = (a - (x - z)) + (b - z)
	return
}

// twoProd is the FMA error-free product: x = fl(a·b), a·b = x+y exactly.
func twoProd(a, b float64) (x, y float64) {
	// The explicit conversion forbids fusing a·b into the caller's next
	// addition (spec, "Floating-point operators"): a fused x would no longer
	// be fl(a·b) and y would not be its error.
	x = float64(a * b)
	y = math.FMA(a, b, -x)
	return
}

// hornerStep returns the rounded s·z + c together with the rounding error of
// the step (not exactly zero only when an operation rounded): the real part
// of s·z + c is sr·x − si·y + cr, the imaginary part sr·y + si·x + ci, each a
// sum of two products and a coefficient, so four error-free transformations
// per component capture every rounding.
func hornerStep(s, z, c complex128) (r, e complex128) {
	sr, si, x, y := real(s), imag(s), real(z), imag(z)
	p1, e1 := twoProd(sr, x)
	p2, e2 := twoProd(si, y)
	s1, e3 := twoSum(p1, -p2)
	re, e4 := twoSum(s1, real(c))
	p3, e5 := twoProd(sr, y)
	p4, e6 := twoProd(si, x)
	s2, e7 := twoSum(p3, p4)
	im, e8 := twoSum(s2, imag(c))
	return complex(re, im), complex((((e1 - e2) + e3) + e4), (((e5 + e6) + e7) + e8))
}

// compHorner evaluates p(z) = Σ c[k] z^k by the compensated Horner scheme
// (Graillat, Langlois, Louvet 2005, Algorithm 7 with the corrective Horner
// sum of section 4): the errors e_i of the steps s_i = s_{i+1}·z + c_i are
// themselves summed as the polynomial Σ e_i z^i, and the result is
// fl(s_0 + that sum). The derivative dp is compensated the same way (its
// Horner recurrence is fed the compensated s_{k+1}): a plain p' carries noise
// of the order eps·Σk|c_k||z|^k, which for T_50 near ±1 exceeds p' itself and
// stalls the iteration. a = Σ|c_k||z|^k is the condition scale of the
// evaluation, az = |z|.
func compHorner(c []complex128, z complex128, az float64) (p, dp complex128, a float64) {
	n := len(c) - 1
	p = c[n]
	a = cmplx.Abs(c[n])
	var corr, dcorr complex128
	for k := n - 1; k >= 0; k-- {
		// d_k = d_{k+1}·z + s_{k+1}, where s_{k+1} is the compensated
		// value p + corr: its low part enters the derivative's own
		// correction, so p' is as accurate as p.
		var de complex128
		dp, de = hornerStep(dp, z, p)
		dcorr = dcorr*z + de + corr
		var e complex128
		p, e = hornerStep(p, z, c[k])
		corr = corr*z + e
		a = a*az + cmplx.Abs(c[k])
	}
	return p + corr, dp + dcorr, a
}

// compHornerRev is compHorner on the coefficients taken in decreasing order
// of power, i.e. Σ c[k] t^(n-k).
func compHornerRev(c []complex128, t complex128, at float64) (q, dq complex128, a float64) {
	n := len(c) - 1
	q = c[0]
	a = cmplx.Abs(c[0])
	var corr, dcorr complex128
	for k := 1; k <= n; k++ {
		var de complex128
		dq, de = hornerStep(dq, t, q)
		dcorr = dcorr*t + de + corr
		var e complex128
		q, e = hornerStep(q, t, c[k])
		corr = corr*t + e
		a = a*at + cmplx.Abs(c[k])
	}
	return q + corr, dq + dcorr, a
}
