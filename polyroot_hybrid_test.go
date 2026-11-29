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
