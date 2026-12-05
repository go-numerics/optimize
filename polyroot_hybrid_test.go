package optimize

import (
	"math/cmplx"
	"math/rand"
	"testing"
)

// plainTrusted accepts a plain Horner value only when both p and p' exceed
// their noise bound u·scale, u = plainTrustFactor·n·eps; each side of each
// comparison is pinned.
func TestPlainTrusted(t *testing.T) {
	const n = 10
	u := plainTrustFactor * float64(n) * epsmch
	tests := []struct {
		name    string
		p, dp   complex128
		a, ad   float64
		trusted bool
	}{
		{"both well above", 1, 1, 1, 1, true},
		{"p just above", complex(1.01*u, 0), 1, 1, 1, true},
		{"p just below", complex(0.99*u, 0), 1, 1, 1, false},
		{"dp just above", 1, complex(0, 1.01*u), 1, 1, true},
		{"dp just below", 1, complex(0, 0.99*u), 1, 1, false},
		{"zero p", 0, 1, 1, 1, false},
		{"scale a matters", 1, 1, 2 / u, 1, false},
		{"scale ad matters", 1, 1, 1, 2 / u, false},
	}
	for _, tc := range tests {
		if got := plainTrusted(tc.p, tc.dp, tc.a, tc.ad, n); got != tc.trusted {
			t.Errorf("%s: plainTrusted = %v, want %v", tc.name, got, tc.trusted)
		}
	}
}

// Away from the roots of a well-conditioned polynomial the step is the plain
// Horner one, bit for bit, forward (|z| <= 1 here, no overflow either way)
// and in the reversed evaluation (a huge degree-free case is covered by
// TestPolyrootReversedEvaluation), and never settled.
func TestNewtonRatioWellConditionedIsPlain(t *testing.T) {
	coef := []complex128{6, -5, 1} // (z-2)(z-3)
	z := complex(0.5, 0.25)
	got, settled := newtonRatio(coef, z)
	p, dp, _, _ := plainHorner(coef, z, cmplx.Abs(z))
	if settled || got != p/dp {
		t.Errorf("forward: ratio %v settled %v, want %v false", got, settled, p/dp)
	}
	// Reversed: force the forward sum to overflow so the reversed plain
	// evaluation is the one used.
	big := make([]complex128, 401)
	big[0], big[400] = -1e300, 1
	zb := complex(10, 5)
	got, settled = newtonRatio(big, zb)
	tb := 1 / zb
	q, dq, _, _ := plainHornerRev(big, tb, cmplx.Abs(tb))
	want := zb / (complex(400, 0) - tb*dq/q)
	if settled || got != want {
		t.Errorf("reversed: ratio %v settled %v, want %v false", got, settled, want)
	}
}

// Whenever the plain values are trusted the step is exactly the plain one, so
// the speed of the plain path cannot silently be lost to the compensated one:
// over many seeded random polynomials the two differ in the last bits for at
// least some points, and newtonRatio follows the plain one at every trusted
// point, forward and reversed.
func TestNewtonRatioTrustedFollowsPlain(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	differ := [2]int{}
	trusted := [2]int{}
	for trial := 0; trial < 200; trial++ {
		coef := make([]complex128, 41)
		for i := range coef {
			coef[i] = complex(rng.Float64()-0.5, rng.Float64()-0.5)
		}
		z := cmplx.Rect(0.5+rng.Float64(), 6.28*rng.Float64())
		for dir := 0; dir < 2; dir++ {
			var want, comp complex128
			var ok bool
			c := coef
			if dir == 1 {
				// An overflowing forward sum selects the reversed evaluation.
				c = coef
				z = cmplx.Rect(1e15*(1+rng.Float64()), 6.28*rng.Float64())
				tt := 1 / z
				// Cancel the two leading terms to about 1e-4 so the plain
				// sum loses digits the compensated one keeps.
				c = append([]complex128(nil), coef...)
				c[len(c)-1] = -c[len(c)-2] * tt * complex(1+1e-4*rng.Float64(), 0)
				if fp, fdp, _, _ := plainHorner(c, z, cmplx.Abs(z)); finiteC(fp) && finiteC(fdp) {
					continue // the forward sum survived: not the reversed path
				}
				q, dq, a, ad := plainHornerRev(c, tt, cmplx.Abs(tt))
				ok = plainTrusted(q, dq, a, ad, len(c)-1)
				want = z / (complex(float64(len(c)-1), 0) - tt*dq/q)
				cq, cdq, _ := compHornerRev(c, tt, cmplx.Abs(tt))
				comp = z / (complex(float64(len(c)-1), 0) - tt*cdq/cq)
			} else {
				p, dp, a, ad := plainHorner(c, z, cmplx.Abs(z))
				ok = plainTrusted(p, dp, a, ad, len(c)-1)
				want = p / dp
				cp, cdp, _ := compHorner(c, z, cmplx.Abs(z))
				comp = cp / cdp
			}
			if !ok {
				continue
			}
			trusted[dir]++
			got, settled := newtonRatio(c, z)
			// Equal up to the fusing of multiply-adds, which the compiler may
			// do differently at the two call sites (1e-15 relative), far below
			// the 1e-13 by which the compensated step differs here.
			tolSame, tolDiffer := 0.0, 0.0
			if dir == 1 {
				tolSame, tolDiffer = 1e-15, 1e-13
			}
			if settled || cmplx.Abs(got-want) > tolSame*cmplx.Abs(want) {
				t.Fatalf("dir %d trial %d: ratio %v settled %v, want plain %v", dir, trial, got, settled, want)
			}
			if cmplx.Abs(comp-want) > tolDiffer*cmplx.Abs(want) {
				differ[dir]++
			}
		}
	}
	for dir := range differ {
		if trusted[dir] == 0 || differ[dir] == 0 {
			t.Errorf("dir %d: %d trusted points, %d where compensated differs: the test has no power", dir, trusted[dir], differ[dir])
		}
	}
}

// A degree-60 polynomial with random coefficients: every root has a residual
// within 1e-12 of its condition scale.
func TestPolyrootRandomWellConditioned(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	coef := make([]complex128, 61)
	for i := range coef {
		coef[i] = complex(rng.Float64(), 0)
	}
	roots, err := Polyroot(coef)
	if err != nil {
		t.Fatal(err)
	}
	if len(roots) != 60 {
		t.Fatalf("%d roots, want 60", len(roots))
	}
	for _, r := range roots {
		p, _, a, _ := plainHorner(coef, r, cmplx.Abs(r))
		if cmplx.Abs(p) > 1e-12*a {
			t.Errorf("root %v: |p| = %g exceeds 1e-12·%g", r, cmplx.Abs(p), a)
		}
	}
}

// BenchmarkPolyrootRandom150 is the consumer's workload shape (random
// coefficients) at a degree that runs in milliseconds.
func BenchmarkPolyrootRandom150(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	coef := make([]complex128, 151)
	for i := range coef {
		coef[i] = complex(rng.Float64(), 0)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Polyroot(coef); err != nil {
			b.Fatal(err)
		}
	}
}
