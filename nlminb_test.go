package optimize

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"strings"
	"testing"
)

type nlminbRun struct {
	Problem     string   `json:"problem"`
	ID          string   `json:"id"`
	Value       []string `json:"value"`
	Iterations  int      `json:"iterations"`
	Convergence int      `json:"convergence"`
	Message     string   `json:"message"`
}

func loadNlminb(t *testing.T) []nlminbRun {
	t.Helper()
	b, err := os.ReadFile("testdata/rvectors/nlminb.json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Runs []nlminbRun `json:"runs"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	return d.Runs
}

// TestNLMinBAgainstR runs the 14 nlminb runs of R 4.6.2 with R's defaults and
// logs both sides. The optimum is within the bound of docs/nlminb.md whenever
// the run converges.
func TestNLMinBAgainstR(t *testing.T) {
	runs, within, same := 0, 0, 0
	for _, r := range loadNlminb(t) {
		p := rProblem(t, r.Problem)
		g := p.grad
		if r.ID == "nlminb_nogr" {
			g = nil
		}
		res, err := NLMinB(p.f, g, p.x0, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		e := mghErr(p, res.Fun)
		t.Logf("%-18s %-12s go f=%.4g err=%.1e st=%d nit=%d | R f=%s conv=%d %q nit=%d", r.Problem, r.ID, res.Fun, e, res.Status, res.Nit, r.Value[0], r.Convergence, r.Message, r.Iterations)
		runs++
		if e <= uncminBound {
			within++
		}
		if res.Success == (r.Convergence == 0) {
			same++
		}
	}
	t.Logf("within the bound on %d of %d runs; convergence flag equals R's on %d", within, runs, same)
	if runs != 14 || within != 14 || same != 12 {
		t.Errorf("within %d, same flag %d of %d runs; expected 14, 12 of 14", within, same, runs)
	}
}

// TestNLMinBBounds: active lower and upper bounds, with and without gradient.
func TestNLMinBBounds(t *testing.T) {
	quad := func(x []float64) float64 { return (x[0]-2)*(x[0]-2) + (x[1]+1)*(x[1]+1) }
	quad1 := func(x []float64) float64 { return quad(x) + 1 }
	qg := func(x, g []float64) { g[0], g[1] = 2*(x[0]-2), 2*(x[1]+1) }
	rosen := rProblem(t, "rosenbrock")
	cases := []struct {
		name   string
		f      func([]float64) float64
		g      func(x, g []float64)
		x0     []float64
		lo, hi []float64
		want   []float64
		fstar  float64
	}{
		{"box corner", quad, qg, []float64{0.5, 0.5}, []float64{0, 0}, []float64{1, 1}, []float64{1, 0}, 2},
		{"upper only", rosen.f, rosen.grad, []float64{-1.2, 1}, nil, []float64{0.5, math.Inf(1)}, []float64{0.5, 0.25}, 0.25},
		{"start on the upper bound", func(x []float64) float64 { return (x[0] - 2) * (x[0] - 2) }, nil, []float64{1}, []float64{-3}, []float64{1}, []float64{1}, 1},
		{"start outside", quad, qg, []float64{9, -9}, []float64{0, 0}, []float64{1, 1}, []float64{1, 0}, 2},
		// f* = 1, not 0: at an exact zero the relative-reduction test has nothing
		// to be relative to and the line search ends in false convergence on some
		// architectures (seen on loong64, ppc64le and s390x under qemu).
		{"fixed variable", quad1, qg, []float64{0.5, 0.5}, []float64{2, -3}, []float64{2, 3}, []float64{2, -1}, 1},
		{"lower only, free min", quad1, nil, []float64{0.5, 0.5}, []float64{-5, -5}, nil, []float64{2, -1}, 1},
	}
	for _, c := range cases {
		for _, fd := range []bool{false, true} {
			g := c.g
			if fd {
				g = nil
			}
			r, err := NLMinB(c.f, g, c.x0, c.lo, c.hi, nil)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			for i, w := range c.want {
				if math.Abs(r.X[i]-w) > 1e-6 {
					t.Errorf("%s fd=%v: x=%v, want %v", c.name, fd, r.X, c.want)
					break
				}
			}
			if !r.Success || math.Abs(r.Fun-c.fstar) > uncminBound*(1+c.fstar) {
				t.Errorf("%s fd=%v: %+v", c.name, fd, r)
			}
			for i := range r.X {
				if (c.lo != nil && r.X[i] < c.lo[i]) || (c.hi != nil && r.X[i] > c.hi[i]) {
					t.Errorf("%s fd=%v: x=%v leaves the box", c.name, fd, r.X)
				}
			}
		}
	}
}

// TestNLMinBCodes reaches every termination code.
func TestNLMinBCodes(t *testing.T) {
	rosen := rProblem(t, "rosenbrock")
	r, _ := NLMinB(rosen.f, rosen.grad, rosen.x0, nil, nil, &NLMinBOptions{IterMax: 2})
	if r.Status != NLMinBIterLimit || r.Success || r.Message != "iteration limit reached without convergence (10)" {
		t.Errorf("iter limit: %+v", r)
	}
	r, _ = NLMinB(rosen.f, rosen.grad, rosen.x0, nil, nil, &NLMinBOptions{EvalMax: 3})
	if r.Status != NLMinBEvalLimit || r.Success || r.Message != "function evaluation limit reached without convergence (9)" {
		t.Errorf("eval limit: %+v", r)
	}
	r, _ = NLMinB(rosen.f, rosen.grad, []float64{1, 1}, nil, nil, nil)
	if r.Status != NLMinBGradient || !r.Success || r.Message != "projected gradient below GradTol" {
		t.Errorf("gradient: %+v", r)
	}
	wrong := func(x, g []float64) { rosen.grad(x, g); g[0], g[1] = -g[0], -g[1] }
	r, _ = NLMinB(rosen.f, wrong, rosen.x0, nil, nil, nil)
	if r.Status != NLMinBFalse || r.Success || !strings.HasPrefix(r.Message, "false convergence (8)") {
		t.Errorf("false convergence: %+v", r)
	}
	// RelTol and GradTol are honoured: a loose RelTol stops sooner.
	tight, _ := NLMinB(rosen.f, rosen.grad, rosen.x0, nil, nil, nil)
	loose, _ := NLMinB(rosen.f, rosen.grad, rosen.x0, nil, nil, &NLMinBOptions{RelTol: 1e-3})
	if loose.Nit >= tight.Nit {
		t.Errorf("RelTol 1e-3 took %d iterations, default %d", loose.Nit, tight.Nit)
	}
}

func TestNLMinBInvalid(t *testing.T) {
	sq := func(x []float64) float64 { return x[0] * x[0] }
	nan, inf := math.NaN(), math.Inf(1)
	bad := []struct {
		name   string
		f      func([]float64) float64
		x0     []float64
		lo, hi []float64
		want   error
	}{
		{"nil f", nil, []float64{1}, nil, nil, ErrInput},
		{"empty", sq, nil, nil, nil, ErrInput},
		{"nan start", sq, []float64{nan}, nil, nil, ErrInput},
		{"inf start", sq, []float64{inf}, nil, nil, ErrInput},
		{"lower length", sq, []float64{1}, []float64{0, 0}, nil, ErrDimension},
		{"upper length", sq, []float64{1}, nil, []float64{0, 0}, ErrDimension},
		{"lower above upper", sq, []float64{1}, []float64{2}, []float64{1}, ErrBounds},
		{"nan lower", sq, []float64{1}, []float64{nan}, nil, ErrBounds},
		{"nan upper", sq, []float64{1}, nil, []float64{nan}, ErrBounds},
	}
	// A NaN objective is reported as false convergence, not as an error.
	if r, err := NLMinB(func([]float64) float64 { return nan }, nil, []float64{1}, nil, nil, nil); err != nil || r.Success || r.Status != NLMinBFalse {
		t.Errorf("NaN objective: %+v %v", r, err)
	}
	for _, c := range bad {
		r, err := NLMinB(c.f, nil, c.x0, c.lo, c.hi, nil)
		if !errors.Is(err, c.want) || r != nil {
			t.Errorf("%s: result %v, err %v, want %v", c.name, r, err, c.want)
		}
	}
	// The refusal of f == nil and of an empty start are NLMinB's own.
	for _, c := range bad[:2] {
		if _, err := NLMinB(c.f, nil, c.x0, nil, nil, nil); !strings.Contains(err.Error(), "NLMinB needs f and a start") {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}
