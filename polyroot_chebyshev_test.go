package optimize

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"sort"
	"testing"
)

// chebyshevCoef returns the monomial coefficients of the Chebyshev polynomial
// T_n (increasing order) from the exact integer recurrence
// T_{k+1} = 2x T_k - T_{k-1}, rounded to float64 (exact up to n = 40).
func chebyshevCoef(n int) (coef []complex128, exact []*big.Int) {
	prev := []*big.Int{big.NewInt(1)}
	cur := []*big.Int{big.NewInt(0), big.NewInt(1)}
	if n == 0 {
		cur = prev
	}
	for k := 1; k < n; k++ {
		next := make([]*big.Int, k+2)
		for i := range next {
			next[i] = new(big.Int)
		}
		for i, c := range cur {
			next[i+1].Add(next[i+1], new(big.Int).Lsh(c, 1))
		}
		for i, c := range prev {
			next[i].Sub(next[i], c)
		}
		prev, cur = cur, next
	}
	coef = make([]complex128, len(cur))
	for i, c := range cur {
		f, _ := new(big.Float).SetInt(c).Float64()
		coef[i] = complex(f, 0)
	}
	return coef, cur
}

const oraclePrec = 400

// oracleRoots refines cos((2k-1)π/(2n)) by Newton in 400-bit arithmetic on
// the float64 coefficients themselves (so that the oracle is the exact root
// set of the polynomial handed to Polyroot, also when the coefficients had to
// be rounded). It returns the roots increasing, and for each the noise scale
// eps·Σ|c_i||r|^i / |p'(r)|: the root displacement one eps of evaluation
// noise stands for.
func oracleRoots(coef []complex128) (roots []float64, noise []float64) {
	n := len(coef) - 1
	cf := make([]*big.Float, n+1)
	for i, c := range coef {
		cf[i] = new(big.Float).SetPrec(oraclePrec).SetFloat64(real(c))
	}
	eval := func(x *big.Float) (p, dp, a *big.Float) {
		p = new(big.Float).SetPrec(oraclePrec).Set(cf[n])
		dp = new(big.Float).SetPrec(oraclePrec)
		a = new(big.Float).SetPrec(oraclePrec).Abs(cf[n])
		ax := new(big.Float).SetPrec(oraclePrec).Abs(x)
		t := new(big.Float).SetPrec(oraclePrec)
		for k := n - 1; k >= 0; k-- {
			dp.Mul(dp, x)
			dp.Add(dp, p)
			p.Mul(p, x)
			p.Add(p, cf[k])
			a.Mul(a, ax)
			a.Add(a, t.Abs(cf[k]))
		}
		return
	}
	for k := 1; k <= n; k++ {
		x := new(big.Float).SetPrec(oraclePrec).SetFloat64(math.Cos(float64(2*k-1) * math.Pi / float64(2*n)))
		for it := 0; it < 12; it++ {
			p, dp, _ := eval(x)
			x.Sub(x, p.Quo(p, dp))
		}
		_, dp, a := eval(x)
		xf, _ := x.Float64()
		d, _ := dp.Float64()
		af, _ := a.Float64()
		roots = append(roots, xf)
		noise = append(noise, epsmch*af/math.Abs(d))
	}
	return roots, noise
}

// chebyshevErrors returns the worst |z-r|/noise over the computed roots and
// the number of true roots not matched by exactly one computed root.
func chebyshevErrors(t *testing.T, n int, opts *PolyrootOptions) (worst, worstUlp float64, unmatched int) {
	t.Helper()
	coef, _ := chebyshevCoef(n)
	roots, noise := oracleRoots(coef)
	got, err := PolyrootContext(t.Context(), coef, opts)
	if err != nil {
		t.Fatalf("T%d: %v", n, err)
	}
	if len(got) != n {
		t.Fatalf("T%d: %d roots", n, len(got))
	}
	sort.Slice(got, func(i, j int) bool { return real(got[i]) < real(got[j]) })
	// Sorted computed roots against sorted true roots, one to one; a
	// collapse shows as a pairing error far above the noise.
	idx := make([]int, n)
	for i := range idx {
		idx[i] = i
	}
	rootsK, noiseK := roots, noise
	sort.Slice(idx, func(a, b int) bool { return rootsK[idx[a]] < rootsK[idx[b]] })
	for i, k := range idx {
		// The complex distance: a spurious imaginary part is an error too.
		e := math.Hypot(real(got[i])-rootsK[k], imag(got[i])) / noiseK[k]
		if e > worst {
			worst = e
		}
		// The noise units of the central roots are huge: also bound the
		// error in ulps of the root, which the near-±1 cluster tests.
		if u := math.Hypot(real(got[i])-rootsK[k], imag(got[i])) / (epsmch * math.Abs(rootsK[k])); u > worstUlp {
			worstUlp = u
		}
	}
	// Every true root matched by exactly one computed root: nearest-root
	// assignment must be a bijection.
	hit := make([]int, n)
	for _, g := range got {
		best, bi := math.Inf(1), 0
		for k, r := range rootsK {
			if d := math.Hypot(real(g)-r, imag(g)); d < best {
				best, bi = d, k
			}
		}
		hit[bi]++
	}
	for _, h := range hit {
		if h != 1 {
			unmatched++
		}
	}
	return worst, worstUlp, unmatched
}

// TestPolyrootReversedEvaluation: z^400 - 1e300 has its roots on a circle of
// radius 10^0.75 where |z|^400 = 1e300 sits beside the 1e308 limit of the
// coefficient range and the forward sum is refused (400·log2|z| > 900), so
// the roots are found through the reversed polynomial at 1/z.
func TestPolyrootReversedEvaluation(t *testing.T) {
	const n = 400
	coef := make([]complex128, n+1)
	coef[0] = -1e300
	coef[n] = 1
	got, err := Polyroot(coef)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != n {
		t.Fatalf("%d roots", n)
	}
	want := math.Pow(10, 0.75)
	seen := make(map[int]bool)
	for _, g := range got {
		if d := math.Abs(cmplx.Abs(g)-want) / want; d > 1e-13 {
			t.Fatalf("root %v: modulus off by %.3g", g, d)
		}
		// Argument is a multiple of 2π/n.
		k := int(math.Round(cmplx.Phase(g) * n / (2 * math.Pi)))
		if math.Abs(cmplx.Phase(g)-2*math.Pi*float64(k)/n) > 1e-12 {
			t.Fatalf("root %v: argument is not a multiple of 2π/%d", g, n)
		}
		k = (k + n) % n
		if seen[k] {
			t.Fatalf("root %v: argument %d found twice", g, k)
		}
		seen[k] = true
	}
}

// TestNewtonRatioFarOutside: for z^400 - 1 at z = 1000 the forward Horner sum
// overflows (|z|^400 = 1e1200); the Newton ratio p/p' ≈ z/n must still come
// out finite, through the reversed polynomial.
func TestNewtonRatioFarOutside(t *testing.T) {
	const n = 400
	coef := make([]complex128, n+1)
	coef[0] = -1
	coef[n] = 1
	z := complex(1000, 0)
	ratio, settled := newtonRatio(coef, z)
	if settled {
		t.Errorf("settled far from a root")
	}
	if want := z / n; cmplx.Abs(ratio-want) > 1e-12*cmplx.Abs(want) {
		t.Errorf("ratio %v, want %v", ratio, want)
	}
}

// TestNewtonRatioDerivativeOverflows: at |z|^400 = 1e307 the value of
// z^400 - 1 is finite but p' = 400 z^399 overflows (7e308 > MaxFloat64): the
// forward result is refused for its derivative alone.
func TestNewtonRatioDerivativeOverflows(t *testing.T) {
	const n = 400
	coef := make([]complex128, n+1)
	coef[0] = -1
	coef[n] = 1
	z := complex(math.Pow(10, 307.0/n), 0)
	ratio, _ := newtonRatio(coef, z)
	if want := z / n; cmplx.IsNaN(ratio) || cmplx.Abs(ratio-want) > 1e-12*cmplx.Abs(want) {
		t.Errorf("ratio %v, want %v", ratio, want)
	}
}

// TestNewtonRatioValueOverflows: at |z|^400 = 1.9e308 the value overflows but
// p' = 400 z^399 = 1.3e308 does not: the forward result is refused for its
// value alone.
func TestNewtonRatioValueOverflows(t *testing.T) {
	const n = 400
	coef := make([]complex128, n+1)
	coef[0] = -1
	coef[n] = 1
	// 1.9e308 itself is not a float64: take the 400th root of its logarithm.
	z := complex(math.Exp((math.Log(1.9)+308*math.Ln10)/n), 0)
	ratio, _ := newtonRatio(coef, z)
	if want := z / n; cmplx.IsNaN(ratio) || cmplx.Abs(ratio-want) > 1e-12*cmplx.Abs(want) {
		t.Errorf("ratio %v, want %v", ratio, want)
	}
}

// TestNewtonRatioForwardIsExactAtAnIntegerRoot: (z-3)(z-7) at z = 3 outside
// the unit disc is evaluated forward, exactly: p(3) = 0 and the ratio is 0.
// The reversed polynomial would meet the rounded 1/3 and report a residue.
func TestNewtonRatioForwardIsExactAtAnIntegerRoot(t *testing.T) {
	ratio, settled := newtonRatio([]complex128{21, -10, 1}, 3)
	if ratio != 0 || !settled {
		t.Errorf("ratio %v settled %v, want 0 true", ratio, settled)
	}
}

// TestNewtonRatioReversedExactZero: z^400 - 8 z^399 at its root z = 8 overflows
// forward (8^400 = 2^1200); the reversed polynomial at the exact 1/8 sums to
// exactly 0, a finished root.
func TestNewtonRatioReversedExactZero(t *testing.T) {
	const n = 400
	coef := make([]complex128, n+1)
	coef[n-1] = -8
	coef[n] = 1
	ratio, settled := newtonRatio(coef, 8)
	if ratio != 0 || !settled {
		t.Errorf("ratio %v settled %v, want 0 true", ratio, settled)
	}
}

// TestAberthNoConvergence: one sweep is not enough, and the best iterate comes
// back with ErrNoConvergence.
func TestAberthNoConvergence(t *testing.T) {
	z, err := aberthSweeps(t.Context(), []complex128{-1, 0, 0, 1}, 1)
	if !errors.Is(err, ErrNoConvergence) || len(z) != 3 {
		t.Errorf("got %d iterates, err %v", len(z), err)
	}
}

// TestAberthCoincidentDerivative: z² - 2 z0 z + 1 has p'(z0) = 0 at the first
// starting point z0 = e^{0.4i} of the circle |z| = 1, so the first Newton
// ratio is infinite; the iterate is nudged and the roots z0 ± sqrt(z0² - 1)
// are still found.
func TestAberthCoincidentDerivative(t *testing.T) {
	z0 := cmplx.Rect(1, 0.4)
	coef := []complex128{1, -2 * z0, 1}
	got, err := Polyroot(coef)
	if err != nil {
		t.Fatal(err)
	}
	d := cmplx.Sqrt(z0*z0 - 1)
	matchRoots(t, got, []complex128{z0 + d, z0 - d}, 1e-12)
}

func BenchmarkPolyrootChebyshev40(b *testing.B) {
	coef, _ := chebyshevCoef(40)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Polyroot(coef); err != nil {
			b.Fatal(err)
		}
	}
}

// TestPolyrootChebyshev pins the accuracy on T_n, whose n real roots
// cos((2k-1)π/2n) cluster at ±1 and whose monomial form has alternating
// coefficients of size up to ~2.4^n: the worst root error, in units of the
// root displacement one eps of Horner evaluation noise stands for, must stay
// below the stated bound and every true root must be hit by exactly one
// computed root.
func TestPolyrootChebyshev(t *testing.T) {
	const bound = 8.0
	for _, n := range []int{20, 30, 40, 50} {
		worst, worstUlp, unmatched := chebyshevErrors(t, n, nil)
		t.Logf("T%d: worst error %.3g noise units, %.3g eps·|root|, unmatched %d", n, worst, worstUlp, unmatched)
		if worstUlp > 8 {
			t.Errorf("T%d: worst error %.3g eps·|root| > 8", n, worstUlp)
		}
		if unmatched != 0 {
			t.Errorf("T%d: %d true roots not matched by exactly one computed root", n, unmatched)
		}
		if worst > bound {
			t.Errorf("T%d: worst error %.3g noise units > %g", n, worst, bound)
		}
	}
}
