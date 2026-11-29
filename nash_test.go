package optimize

import (
	"errors"
	"math"
	"testing"
)

// nashBoundFor is the stated accuracy: with RelTol 1e-12 and an analytic
// gradient, |f - f*| <= bound*(1+|f*|) on the MGH set (Brown-Dennis f* is
// tabulated to 7 digits only). Powell singular converges only linearly (its
// Hessian is singular at the solution), so its bound is looser, and CG stops
// at 7e-3 there.
func nashBoundFor(name string, method string) float64 {
	switch {
	case name == "powell-singular" && method == "cg":
		return 1e-2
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
	r, _ = CGNash(p.f, p.grad, p.x0, &NashOptions{AbsTol: 1, HasAbsTol: true})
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
	f := func(x []float64) float64 {
		s := 1.0
		for _, v := range x {
			s = math.Sin(s*12.9898+v*78.233) * 43758.5453
			s -= math.Floor(s)
		}
		return s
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
