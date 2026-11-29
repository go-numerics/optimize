package optimize

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"
)

// fromRoots expands the monic polynomial with the given roots.
func fromRoots(rs []complex128) []complex128 {
	c := []complex128{1}
	for _, r := range rs {
		next := make([]complex128, len(c)+1)
		for k, v := range c {
			next[k+1] += v
			next[k] -= v * r
		}
		c = next
	}
	return c
}

// matchRoots checks got against want as multisets within tol (relative to
// max(1,|want|)).
func matchRoots(t *testing.T, got, want []complex128, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d roots, want %d", len(got), len(want))
	}
	used := make([]bool, len(got))
	for _, w := range want {
		best, bi := math.Inf(1), -1
		for i, g := range got {
			if !used[i] {
				if d := cmplx.Abs(g - w); d < best {
					best, bi = d, i
				}
			}
		}
		used[bi] = true
		if best > tol*math.Max(1, cmplx.Abs(w)) {
			t.Errorf("root %v: nearest %v, distance %g > %g", w, got[bi], best, tol*math.Max(1, cmplx.Abs(w)))
		}
	}
}

func TestPolyrootBasics(t *testing.T) {
	// ?polyroot's own example, polyroot(c(6, -5, 1)): the roots 2 and 3.
	r, err := Polyroot([]complex128{6, -5, 1})
	if err != nil {
		t.Fatal(err)
	}
	matchRoots(t, r, []complex128{2, 3}, 1e-14)
	if real(r[0]) > real(r[1]) {
		t.Errorf("not ordered by modulus: %v", r)
	}
	// Degree 1, a leading zero, a zero constant term (exact zero roots).
	r, _ = Polyroot([]complex128{-4, 2})
	matchRoots(t, r, []complex128{2}, 0)
	r, _ = Polyroot([]complex128{-4, 2, 0, 0})
	matchRoots(t, r, []complex128{2}, 0)
	r, _ = Polyroot([]complex128{0, 0, 6, -5, 1})
	matchRoots(t, r, []complex128{0, 0, 2, 3}, 1e-14)
	if r[0] != 0 || r[1] != 0 {
		t.Errorf("zero roots not exact: %v", r)
	}
	// A constant has no roots.
	r, err = Polyroot([]complex128{5})
	if err != nil || len(r) != 0 {
		t.Errorf("constant: %v %v", r, err)
	}
	// x^2+1.
	r, _ = Polyroot([]complex128{1, 0, 1})
	matchRoots(t, r, []complex128{1i, -1i}, 1e-15)
}

func TestPolyrootExactSmallCases(t *testing.T) {
	// Degree 1 is solved directly: exactly -c0/c1, not a Newton step.
	r, _ := Polyroot([]complex128{1, 3})
	if len(r) != 1 || r[0] != -1.0/3 {
		t.Errorf("linear: %v", r)
	}
	r, _ = Polyroot([]complex128{0.1, 0.3})
	c0, c1 := complex(0.1, 0), complex(0.3, 0)
	if len(r) != 1 || r[0] != -c0/c1 {
		t.Errorf("linear 2: %v", r)
	}
	// A nonzero constant: no roots; with zero constant terms stripped first
	// only the exact zeros remain.
	r, err := Polyroot([]complex128{0, 0, 5})
	if err != nil || len(r) != 2 || r[0] != 0 || r[1] != 0 {
		t.Errorf("0,0,5: %v %v", r, err)
	}
}

func TestNewtonRatioAtAMultipleRoot(t *testing.T) {
	// p(z0) = p'(z0) = 0: the ratio is 0 (a finished root), never NaN, on
	// both the direct (|z| <= 1) and reversed (|z| > 1) evaluation.
	for _, tc := range []struct {
		c []complex128
		z complex128
	}{
		{[]complex128{1, -2, 1}, 1},
		{[]complex128{4, -4, 1}, 2},
	} {
		got, settled := newtonRatio(tc.c, tc.z)
		if got != 0 || !settled {
			t.Errorf("z=%v: ratio %v settled %v", tc.z, got, settled)
		}
	}
}

func TestPolyrootErrors(t *testing.T) {
	for _, c := range [][]complex128{nil, {0, 0}, {1, complex(math.NaN(), 0)}, {complex(math.Inf(1), 0), 1}} {
		if _, err := Polyroot(c); !errors.Is(err, ErrInput) {
			t.Errorf("%v: %v", c, err)
		}
	}
}

func TestPolyrootAccuracy(t *testing.T) {
	// zⁿ − rⁿ: exact coefficients, roots on a circle (expanding such roots
	// by multiplication would itself ruin the coefficients).
	circle := func(n int, rad float64) {
		c := make([]complex128, n+1)
		c[0], c[n] = complex(-math.Pow(rad, float64(n)), 0), 1
		var want []complex128
		for k := 0; k < n; k++ {
			want = append(want, cmplx.Rect(rad, 2*math.Pi*float64(k)/float64(n)))
		}
		r, err := Polyroot(c)
		if err != nil {
			t.Fatalf("n=%d r=%g: %v", n, rad, err)
		}
		matchRoots(t, r, want, 1e-12*math.Max(1, rad))
	}
	circle(64, 1)
	circle(200, 1)
	circle(40, 1e3) // c[0] = 1e120: needs the reversed evaluation
	circle(40, 1e-3)
	circle(300, 1e-1)
	var r []complex128
	var err error

	// Wilkinson 1..10: ill conditioned, a stated bound of 1e-7 holds.
	var w []complex128
	for k := 1; k <= 10; k++ {
		w = append(w, complex(float64(k), 0))
	}
	r, err = Polyroot(fromRoots(w))
	if err != nil {
		t.Fatal(err)
	}
	matchRoots(t, r, w, 1e-7)

	// Mixed moduli with conjugate pairs and a complex-coefficient case.
	mix := []complex128{0.5, 3, -7, 1 + 2i, 1 - 2i, -4 + 0.5i, 20i}
	r, err = Polyroot(fromRoots(mix))
	if err != nil {
		t.Fatal(err)
	}
	matchRoots(t, r, mix, 1e-11)
}

func TestPolyrootDoubleRoot(t *testing.T) {
	// (z-1)^2: a multiple root is reachable only to about sqrt(eps).
	r, _ := Polyroot([]complex128{1, -2, 1})
	matchRoots(t, r, []complex128{1, 1}, 1e-7)
	// z^6 - 1e-30 has roots on a tiny circle; z^3 forces ErrNoConvergence
	// handling not to panic on a triple root.
	r, _ = Polyroot([]complex128{-1, 3, -3, 1})
	matchRoots(t, r, []complex128{1, 1, 1}, 1e-4)
}
