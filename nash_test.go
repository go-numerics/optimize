package optimize

import (
	"errors"
	"math"
	"testing"
)

// nashBoundFor is the stated accuracy: with RelTol 1e-12 and an analytic
// gradient, |f - f*| <= bound*(1+|f*|) on the MGH set (Brown-Dennis f* is
// tabulated to 7 digits only). Powell singular converges only linearly (its
// Hessian is singular at the solution), so its bound is looser.
func nashBoundFor(name string, method string) float64 {
	switch {
	case name == "powell-singular":
		return 1e-6
	}
	return 1e-7
}

func TestNashMGH(t *testing.T) {
	for _, p := range mghProblems() {
		o := &NashOptions{RelTol: 1e-12}
		type run struct {
			method string
			r      *Result
		}
		var runs []run
		oc := *o
		oc.MaxIter = 2000
		oc.Type = PolakRibiere
		oc.Refined = true
		for _, m := range []string{"nm", "bfgs", "cg"} {
			var r *Result
			var err error
			switch m {
			case "nm":
				oo := *o
				oo.MaxIter = 20000
				r, err = NelderMeadNash(p.f, p.x0, &oo)
			case "bfgs":
				oo := *o
				oo.MaxIter = 2000
				r, err = BFGSNash(p.f, p.grad, p.x0, &oo)
			case "cg":
				r, err = CGNash(p.f, p.grad, p.x0, &oc)
			}
			if err != nil {
				t.Fatal(err)
			}
			runs = append(runs, run{m, r})
		}
		for _, ru := range runs {
			e := math.Abs(ru.r.Fun-p.fStar) / (1 + math.Abs(p.fStar))
			for _, a := range p.fAlt {
				e = math.Min(e, math.Abs(ru.r.Fun-a)/(1+math.Abs(a)))
			}
			t.Logf("%s %s: err=%.3g nfev=%d njev=%d status=%d", p.name, ru.method, e, ru.r.Nfev, ru.r.Njev, ru.r.Status)
			b := nashBoundFor(p.name, ru.method)
			if ru.method == "nm" {
				b = 1e-6
			}
			if e > b {
				t.Errorf("%s %s: |f-f*|/(1+f*) = %g > %g", p.name, ru.method, e, b)
			}
		}
	}
}

func TestNashCGTypes(t *testing.T) {
	p := mghProblems()[0]
	for _, ty := range []CGType{FletcherReeves, PolakRibiere, BealeSorenson} {
		r, err := CGNash(p.f, p.grad, p.x0, &NashOptions{RelTol: 1e-12, MaxIter: 5000, Type: ty})
		if err != nil {
			t.Fatal(err)
		}
		if r.Fun > 1e-6 {
			t.Errorf("type %d: f=%g status %d", ty, r.Fun, r.Status)
		}
	}
	if _, err := CGNash(p.f, p.grad, p.x0, &NashOptions{Type: 9}); !errors.Is(err, ErrInput) {
		t.Error("bad type accepted")
	}
}

func TestNashFiniteDifferenceAndDefaults(t *testing.T) {
	p := mghProblems()[1] // beale
	for _, r := range []func() (*Result, error){
		func() (*Result, error) { return BFGSNash(p.f, nil, p.x0, nil) },
		func() (*Result, error) { return CGNash(p.f, nil, p.x0, &NashOptions{MaxIter: 500}) },
		func() (*Result, error) { return NelderMeadNash(p.f, p.x0, nil) },
	} {
		res, err := r()
		if err != nil {
			t.Fatal(err)
		}
		if res.Fun > 1e-3 {
			t.Errorf("f=%g status %d", res.Fun, res.Status)
		}
	}
}

func TestNashLimitsAndAbsTol(t *testing.T) {
	p := mghProblems()[0]
	r, _ := NelderMeadNash(p.f, p.x0, &NashOptions{MaxIter: 10})
	if r.Status != 1 || r.Success {
		t.Errorf("nm limit: %+v", r)
	}
	r, _ = BFGSNash(p.f, p.grad, p.x0, &NashOptions{MaxIter: 3})
	if r.Status != 1 {
		t.Errorf("bfgs limit: %+v", r)
	}
	r, _ = CGNash(p.f, p.grad, p.x0, &NashOptions{MaxIter: 3})
	if r.Status != 1 {
		t.Errorf("cg limit: %+v", r)
	}
	r, _ = NelderMeadNash(p.f, p.x0, &NashOptions{AbsTol: 1, HasAbsTol: true})
	if !r.Success || r.Fun > 1 {
		t.Errorf("nm abstol: %+v", r)
	}
	r, _ = BFGSNash(p.f, p.grad, p.x0, &NashOptions{AbsTol: 1, HasAbsTol: true})
	if !r.Success || r.Fun > 1 {
		t.Errorf("bfgs abstol: %+v", r)
	}
	r, _ = CGNash(p.f, p.grad, p.x0, &NashOptions{AbsTol: 1, HasAbsTol: true, MaxIter: 2000, Refined: true})
	if r.Fun > 1 {
		t.Errorf("cg abstol: %+v", r)
	}
}

func TestNashInvalidAndNonFinite(t *testing.T) {
	sq := func(x []float64) float64 { return x[0] * x[0] }
	g := func(x, g []float64) { g[0] = 2 * x[0] }
	for _, x0 := range [][]float64{nil, {math.NaN()}, {math.Inf(1)}} {
		if _, err := NelderMeadNash(sq, x0, nil); !errors.Is(err, ErrInput) {
			t.Error("nm accepted", x0)
		}
		if _, err := BFGSNash(sq, g, x0, nil); !errors.Is(err, ErrInput) {
			t.Error("bfgs accepted", x0)
		}
		if _, err := CGNash(sq, g, x0, nil); !errors.Is(err, ErrInput) {
			t.Error("cg accepted", x0)
		}
	}
	if _, err := NelderMeadNash(nil, []float64{1}, nil); !errors.Is(err, ErrInput) {
		t.Error("nil f")
	}
	nan := func(x []float64) float64 { return math.NaN() }
	if _, err := NelderMeadNash(nan, []float64{1}, nil); !errors.Is(err, ErrInput) {
		t.Error("nm nan")
	}
	if _, err := BFGSNash(nan, g, []float64{1}, nil); !errors.Is(err, ErrInput) {
		t.Error("bfgs nan")
	}
	if _, err := CGNash(nan, g, []float64{1}, nil); !errors.Is(err, ErrInput) {
		t.Error("cg nan")
	}
	// A non-finite value away from x0 is treated as a large one.
	hole := func(x []float64) float64 {
		if x[0] < -0.01 {
			return math.Inf(1)
		}
		return (x[0] + 1) * (x[0] + 1)
	}
	// The minimum lies behind the hole, so the best finite point is at its
	// edge; the run must stay finite and never exceed f(x0).
	r, err := NelderMeadNash(hole, []float64{0}, &NashOptions{RelTol: 1e-12})
	if err != nil || r.Fun > 1 || math.IsNaN(r.Fun) || r.X[0] < -0.01 {
		t.Errorf("hole: %v %+v", err, r)
	}
}

func TestNashNelderMeadZeroStartAndShrink(t *testing.T) {
	// A start at the origin exercises the default step; a narrow valley
	// exercises the shrink branch.
	f := func(x []float64) float64 { return math.Abs(x[0]) + 100*math.Abs(x[1]-x[0]) }
	r, err := NelderMeadNash(f, []float64{0, 0}, &NashOptions{MaxIter: 2000})
	if err != nil || r.Fun > 1e-6 {
		t.Errorf("%v %+v", err, r)
	}
	r, _ = NelderMeadNash(f, []float64{3, -2}, &NashOptions{MaxIter: 5000, RelTol: 1e-14})
	if r.Fun > 1e-3 {
		t.Errorf("%+v", r)
	}
}

func TestNashNelderMeadShrinkToDegenerate(t *testing.T) {
	// A deterministic noise function has no descent: reflection and
	// contraction fail, the simplex shrinks, and for this seed the best vertex
	// moves so that the size stops decreasing (Nash's failure code 10).
	// The noise is an integer hash of the coordinates' bits, so it is the same
	// on every architecture (a sin-based one differs with the libm and FMA).
	f := func(x []float64) float64 {
		h := uint64(0x9e3779b97f4a7c15)
		for _, v := range x {
			h ^= math.Float64bits(v)
			h *= 0xff51afd7ed558ccd
			h ^= h >> 33
		}
		return float64(h>>11) / (1 << 53)
	}
	r, err := NelderMeadNash(f, []float64{0, 0.37, 0.74}, &NashOptions{MaxIter: 100000})
	if err != nil || r.Status != 10 || r.Success {
		t.Errorf("%v %+v", err, r)
	}
}

func TestNashNelderMeadFactors(t *testing.T) {
	p := mghProblems()[0]
	r, err := NelderMeadNash(p.f, p.x0, &NashOptions{RelTol: 1e-12, MaxIter: 5000, Alpha: 1, Beta: 0.5, Gamma: 2})
	if err != nil || r.Fun > 1e-8 {
		t.Errorf("%v %+v", err, r)
	}
	r2, _ := NelderMeadNash(p.f, p.x0, &NashOptions{RelTol: 1e-12, MaxIter: 5000, Alpha: 1.1, Beta: 0.4, Gamma: 2.5})
	if r2.Fun > 1e-6 {
		t.Errorf("%+v", r2)
	}
}

func TestNashBFGSStepSizeAndStall(t *testing.T) {
	p := mghProblems()[1]
	r, err := BFGSNash(p.f, nil, p.x0, &NashOptions{NDEps: 1e-6})
	if err != nil || r.Fun > 1e-6 {
		t.Errorf("%v %+v", err, r)
	}
	// Already at the minimum: the gradient is zero, no step is taken.
	q := mghProblems()[0]
	r, err = BFGSNash(q.f, q.grad, q.xStar, nil)
	if err != nil || !r.Success || r.Njev != 1 {
		t.Errorf("%v %+v", err, r)
	}
	// A gradient that vanishes after the first call: the second direction is
	// not a descent direction, the metric is reset, and the run ends.
	calls := 0
	sq := func(x []float64) float64 { return x[0] * x[0] }
	g := func(x, g []float64) {
		g[0] = 0
		if calls == 0 {
			g[0] = 2 * x[0]
		}
		calls++
	}
	r, err = BFGSNash(sq, g, []float64{3}, nil)
	if err != nil || !r.Success {
		t.Errorf("%v %+v", err, r)
	}
}

func TestNashInputGuardsAreHeldByTheCheck(t *testing.T) {
	// A constant objective never fails on its own, so only the argument check
	// can refuse these inputs.
	one := func([]float64) float64 { return 1 }
	g := func(x, g []float64) {}
	for _, x0 := range [][]float64{{}, {math.NaN()}, {math.Inf(-1)}, {1, math.Inf(1)}} {
		if _, err := NelderMeadNash(one, x0, nil); !errors.Is(err, ErrInput) {
			t.Errorf("nm accepted %v", x0)
		}
		if _, err := BFGSNash(one, g, x0, nil); !errors.Is(err, ErrInput) {
			t.Errorf("bfgs accepted %v", x0)
		}
		if _, err := CGNash(one, g, x0, nil); !errors.Is(err, ErrInput) {
			t.Errorf("cg accepted %v", x0)
		}
	}
	if _, err := BFGSNash(nil, g, []float64{1}, nil); !errors.Is(err, ErrInput) {
		t.Error("bfgs nil f")
	}
	if _, err := CGNash(nil, g, []float64{1}, nil); !errors.Is(err, ErrInput) {
		t.Error("cg nil f")
	}
}

func TestNashZeroOptionsEqualDefaults(t *testing.T) {
	// nil, the zero NashOptions and the documented defaults are one run.
	p := mghProblems()[0]
	def := &NashOptions{RelTol: math.Sqrt(epsmch)}
	same := func(name string, a, b, c *Result) {
		t.Helper()
		if a.Nfev != b.Nfev || a.Nfev != c.Nfev || a.Fun != b.Fun || a.Fun != c.Fun {
			t.Errorf("%s: nil %d/%g zero %d/%g explicit %d/%g", name, a.Nfev, a.Fun, b.Nfev, b.Fun, c.Nfev, c.Fun)
		}
	}
	a, _ := NelderMeadNash(p.f, p.x0, nil)
	b, _ := NelderMeadNash(p.f, p.x0, &NashOptions{})
	d := *def
	d.MaxIter = 500
	d.Alpha, d.Beta, d.Gamma = 1, 0.5, 2
	c, _ := NelderMeadNash(p.f, p.x0, &d)
	same("nm", a, b, c)
	a, _ = BFGSNash(p.f, p.grad, p.x0, nil)
	b, _ = BFGSNash(p.f, p.grad, p.x0, &NashOptions{})
	d = *def
	d.MaxIter = 100
	c, _ = BFGSNash(p.f, p.grad, p.x0, &d)
	same("bfgs", a, b, c)
	a, _ = CGNash(p.f, p.grad, p.x0, nil)
	b, _ = CGNash(p.f, p.grad, p.x0, &NashOptions{})
	d.Type = FletcherReeves
	c, _ = CGNash(p.f, p.grad, p.x0, &d)
	same("cg", a, b, c)
	// An absent AbsTol never stops the run, even when f is negative.
	neg := func(x []float64) float64 { return x[0]*x[0] - 5 }
	r, _ := NelderMeadNash(neg, []float64{1}, &NashOptions{RelTol: 1e-12, MaxIter: 2000})
	if math.Abs(r.Fun+5) > 1e-8 {
		t.Errorf("negative f stopped early: %+v", r)
	}
}

func TestNashNaNIsAWall(t *testing.T) {
	// NaN, like +Inf, is a very large value away from x0: the run stays on
	// the finite side and never reports a NaN.
	f := func(x []float64) float64 {
		if x[0] < -0.01 {
			return math.NaN()
		}
		return (x[0] + 1) * (x[0] + 1)
	}
	r, err := NelderMeadNash(f, []float64{0}, &NashOptions{RelTol: 1e-12})
	if err != nil || math.IsNaN(r.Fun) || r.X[0] < -0.01 || r.Fun > 1 || r.Fun > 1.0000001 {
		t.Errorf("%v %+v", err, r)
	}
	// A NaN-valued point that sits among the vertices must not be kept as
	// the best one.
	f2 := func(x []float64) float64 {
		if x[0] > 0.05 {
			return math.NaN()
		}
		return x[0]
	}
	r, _ = NelderMeadNash(f2, []float64{0}, &NashOptions{MaxIter: 200})
	if math.IsNaN(r.Fun) || math.IsNaN(r.X[0]) || r.X[0] > 0.05 {
		t.Errorf("%+v", r)
	}
}

func TestNashNaNVertexIsReplaced(t *testing.T) {
	// The first vertex (0.55) is NaN. Held as a very large value it is the
	// worst vertex and is replaced, so the run reaches the minimum at 0.3;
	// kept as NaN it would never be chosen and the run would stop at x0.
	f := func(x []float64) float64 {
		if x[0] > 0.52 {
			return math.NaN()
		}
		return (x[0] - 0.3) * (x[0] - 0.3)
	}
	r, err := NelderMeadNash(f, []float64{0.5}, &NashOptions{RelTol: 1e-12, MaxIter: 2000})
	if err != nil || r.Fun > 1e-8 {
		t.Errorf("%v %+v", err, r)
	}
}

// noPanic runs fn and turns a panic into an assertion, so that a guard
// removed from the code is caught by a stated expectation, not by a crash.
func noPanic(t *testing.T, name string, fn func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s panicked: %v", name, r)
		}
	}()
	fn()
}

func TestNashRefusalsAreAssertions(t *testing.T) {
	g := func(x, g []float64) {}
	noPanic(t, "nm", func() {
		if _, err := NelderMeadNash(nil, []float64{1}, nil); !errors.Is(err, ErrInput) {
			t.Errorf("nm nil f: %v", err)
		}
	})
	noPanic(t, "bfgs", func() {
		if _, err := BFGSNash(nil, g, []float64{1}, nil); !errors.Is(err, ErrInput) {
			t.Errorf("bfgs nil f: %v", err)
		}
	})
	noPanic(t, "cg", func() {
		if _, err := CGNash(nil, g, []float64{1}, nil); !errors.Is(err, ErrInput) {
			t.Errorf("cg nil f: %v", err)
		}
	})
	f := func(x []float64) float64 { return x[0] * x[0] }
	noPanic(t, "empty x0", func() {
		if _, err := NelderMeadNash(f, nil, &NashOptions{}); !errors.Is(err, ErrInput) {
			t.Errorf("empty x0: %v", err)
		}
	})
}

func TestNashNilOptionsAreTheDefaults(t *testing.T) {
	var o *NashOptions
	if o.relTol() != math.Sqrt(epsmch) || !math.IsInf(o.absTol(), -1) || o.maxIter(7) != 7 {
		t.Error("nil options are not the defaults")
	}
	z := &NashOptions{}
	if z.relTol() != math.Sqrt(epsmch) || !math.IsInf(z.absTol(), -1) || z.maxIter(7) != 7 {
		t.Error("zero options are not the defaults")
	}
	s := &NashOptions{RelTol: 1e-3, HasAbsTol: true, AbsTol: 0.5, MaxIter: 3}
	if s.relTol() != 1e-3 || s.absTol() != 0.5 || s.maxIter(7) != 3 {
		t.Error("set options are not honoured")
	}
}

func TestNashAnalyticGradientIsCalled(t *testing.T) {
	calls := 0
	f := func(x []float64) float64 { return x[0]*x[0] + x[1]*x[1] }
	g := func(x, g []float64) { calls++; g[0], g[1] = 2*x[0], 2*x[1] }
	r, err := BFGSNash(f, g, []float64{1, 1}, nil)
	if err != nil || calls == 0 || calls != r.Njev {
		t.Errorf("bfgs: %d gradient calls, Njev %d, %v", calls, r.Njev, err)
	}
	calls = 0
	r, err = CGNash(f, g, []float64{1, 1}, nil)
	if err != nil || calls == 0 || calls != r.Njev {
		t.Errorf("cg: %d gradient calls, Njev %d, %v", calls, r.Njev, err)
	}
}
