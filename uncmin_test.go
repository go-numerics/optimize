package optimize

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

type nlmRun struct {
	Problem    string   `json:"problem"`
	ID         string   `json:"id"`
	Par        []string `json:"par"`
	Value      []string `json:"value"`
	Iterations int      `json:"iterations"`
	Code       int      `json:"code"`
}

func loadNlm(t *testing.T) []nlmRun {
	t.Helper()
	b, err := os.ReadFile("testdata/rvectors/nlm.json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Runs []nlmRun `json:"runs"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	return d.Runs
}

// mghErr is |f - f*| / (1 + |f*|) against the problem's known minimum, taking
// the nearest of the admitted minima.
func mghErr(p *mghProblem, f float64) float64 {
	best := math.Abs(f-p.fStar) / (1 + math.Abs(p.fStar))
	for _, a := range p.fAlt {
		best = math.Min(best, math.Abs(f-a)/(1+math.Abs(a)))
	}
	return best
}

// TestUncminMGH logs every variant on the MGH set and enforces the stated
// bound (docs/uncmin.md).
func TestUncminMGH(t *testing.T) {
	for _, p := range mghProblems() {
		for _, m := range []UncminMethod{UncminLineSearch, UncminDogleg} {
			for _, h := range []UncminHessian{UncminSecant, UncminFiniteDiff} {
				for _, an := range []bool{true, false} {
					g := p.grad
					if !an {
						g = nil
					}
					res, err := Uncmin(p.f, g, p.x0, &UncminOptions{Method: m, Hessian: h, IterLim: 1000})
					if err != nil {
						t.Fatal(err)
					}
					e := mghErr(p, res.Fun)
					t.Logf("%-18s m=%d h=%d an=%-5v f=%.6g err=%.2e code=%d nit=%d nfev=%d", p.name, m, h, an, res.Fun, e, res.Status, res.Nit, res.Nfev)
					if !res.Success || !(e <= uncminBound) {
						t.Errorf("%s m=%d h=%d an=%v: err %g code %d, bound %g", p.name, m, h, an, e, res.Status, uncminBound)
					}
				}
			}
		}
	}
}

// uncminBound is the stated bound of docs/uncmin.md: |f-f*| <= 1e-6*(1+|f*|).
const uncminBound = 1e-6

// TestUncminAgainstR runs R's defaults on the 14 nlm runs of R 4.6.2: the
// optimum is within the bound on all 14 and the termination code equals R's
// on 10; iterates and iteration counts differ (another line search, another
// secant start). The other four end at code 1 where R ends at code 2.
func TestUncminAgainstR(t *testing.T) {
	same, runs := 0, 0
	for _, r := range loadNlm(t) {
		p := rProblem(t, r.Problem)
		g := p.grad
		if r.ID == "nlm_nograd" {
			g = nil
		}
		res, _ := Uncmin(p.f, g, p.x0, nil)
		rv := rFloat(t, r.Value[0])
		t.Logf("%-18s %-10s go f=%.4g code=%d nit=%d | R f=%.4g code=%d nit=%d", r.Problem, r.ID, res.Fun, res.Status, res.Nit, rv, r.Code, r.Iterations)
		if e := mghErr(p, res.Fun); !(e <= uncminBound) || !res.Success {
			t.Errorf("%s %s: err %g code %d", r.Problem, r.ID, e, res.Status)
		}
		if res.Status == r.Code {
			same++
		}
		runs++
	}
	t.Logf("termination code equals R's on %d of %d runs", same, runs)
	if same != 10 || runs != 14 {
		t.Errorf("code equals R's on %d of %d runs, expected 10 of 14", same, runs)
	}
}

func TestUncminInvalid(t *testing.T) {
	sq := func(x []float64) float64 { return x[0] * x[0] }
	one := func([]float64) float64 { return 1 }
	bad := []struct {
		name string
		f    func([]float64) float64
		x0   []float64
		o    *UncminOptions
		want error
	}{
		{"empty", sq, nil, nil, ErrInput},
		{"nil f", nil, []float64{1}, nil, ErrInput},
		{"typsize length", sq, []float64{1}, &UncminOptions{TypSize: []float64{1, 1}}, ErrDimension},
		{"typsize zero", sq, []float64{1}, &UncminOptions{TypSize: []float64{0}}, ErrInput},
		{"typsize inf", sq, []float64{1}, &UncminOptions{TypSize: []float64{math.Inf(1)}}, ErrInput},
		{"x0 nan", sq, []float64{math.NaN()}, nil, ErrInput},
		{"x0 inf", sq, []float64{math.Inf(1)}, nil, ErrInput},
		{"x0 nan, constant f", one, []float64{math.NaN()}, nil, ErrInput},
		{"x0 inf, constant f", one, []float64{math.Inf(-1)}, nil, ErrInput},
		{"typsize zero, constant f", one, []float64{1}, &UncminOptions{TypSize: []float64{0}}, ErrInput},
		{"typsize nan, constant f", one, []float64{1}, &UncminOptions{TypSize: []float64{math.NaN()}}, ErrInput},
		{"typsize inf, constant f", one, []float64{1}, &UncminOptions{TypSize: []float64{math.Inf(1)}}, ErrInput},
		{"f(x0) inf", func([]float64) float64 { return math.Inf(1) }, []float64{1}, nil, ErrInput},
	}
	for _, c := range bad {
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s: panic %v, want %v", c.name, r, c.want)
				}
			}()
			if _, err := Uncmin(c.f, nil, c.x0, c.o); err != c.want {
				t.Errorf("%s: err %v, want %v", c.name, err, c.want)
			}
		}()
	}
}

// TestUncminCodes reaches each termination code and the scaling options.
func TestUncminCodes(t *testing.T) {
	rosen := rProblem(t, "rosenbrock")
	for _, m := range []UncminMethod{UncminLineSearch, UncminDogleg} {
		// 4: iteration limit.
		r, _ := Uncmin(rosen.f, rosen.grad, rosen.x0, &UncminOptions{Method: m, IterLim: 2})
		if r.Status != UncminIterLim || r.Success || r.Nit != 2 || r.Message != "iteration limit exceeded" {
			t.Errorf("m=%d iterlim: %+v", m, r)
		}
		// 5: a linear function runs away at the step limit.
		lin := func(x []float64) float64 { return -x[0] }
		lg := func(x, g []float64) { g[0] = -1 }
		r, _ = Uncmin(lin, lg, []float64{0}, &UncminOptions{Method: m, StepMax: 1e-3})
		if r.Status != UncminStepMax || r.Nit != 5 {
			t.Errorf("m=%d stepmax: %+v", m, r)
		}
		// 3: a gradient of the wrong sign leaves no lower point.
		wrong := func(x, g []float64) { rosen.grad(x, g); g[0], g[1] = -g[0], -g[1] }
		r, _ = Uncmin(rosen.f, wrong, rosen.x0, &UncminOptions{Method: m})
		if r.Status != UncminNoStep || r.Success || r.Nit != 0 {
			t.Errorf("m=%d nostep: %+v", m, r)
		}
		// 1 at the start: the start is a stationary point.
		r, _ = Uncmin(rosen.f, rosen.grad, []float64{1, 1}, &UncminOptions{Method: m})
		if r.Status != UncminGradient || r.Nit != 0 || !r.Success {
			t.Errorf("m=%d at optimum: %+v", m, r)
		}
		// TypSize and FScale: the same optimum, with the result in x units.
		r, _ = Uncmin(rosen.f, rosen.grad, rosen.x0, &UncminOptions{Method: m, TypSize: []float64{2, 0.5}, FScale: 10, IterLim: 500, NDigit: 14})
		if !r.Success || math.Abs(r.X[0]-1) > 1e-4 || math.Abs(r.X[1]-1) > 1e-4 || len(r.Jac) != 2 {
			t.Errorf("m=%d scaled: %+v", m, r)
		}
	}
	// 2: a step tolerance coarser than the gradient test.
	r, _ := Uncmin(rosen.f, rosen.grad, rosen.x0, &UncminOptions{StepTol: 1e-2, GradTol: 1e-14, IterLim: 500})
	if r.Status != UncminStep || !r.Success {
		t.Errorf("steptol: %+v", r)
	}
}

// TestUncminNonFinite: an infinite value off the feasible region is
// backtracked away from, in both strategies.
func TestUncminNonFinite(t *testing.T) {
	f := func(x []float64) float64 {
		if x[0] < 0.5 {
			return math.Inf(1)
		}
		return (x[0]-0.6)*(x[0]-0.6) + 0.1*x[0]
	}
	for _, m := range []UncminMethod{UncminLineSearch, UncminDogleg} {
		r, err := Uncmin(f, nil, []float64{3}, &UncminOptions{Method: m})
		if err != nil || !r.Success || r.X[0] < 0.5 {
			t.Errorf("m=%d: %+v %v", m, r, err)
		}
	}
}
