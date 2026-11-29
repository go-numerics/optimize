package optimize

import (
	"encoding/json"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

// Reference runs of R 4.6.2 used as a black box (testdata/rvectors/README).
type rRun struct {
	Problem string   `json:"problem"`
	ID      string   `json:"id"`
	Par     []string `json:"par"`
	Value   []string `json:"value"`
	Counts  struct {
		Function int  `json:"function"`
		Gradient *int `json:"gradient"`
	} `json:"counts"`
	Convergence int `json:"convergence"`
}

func loadRRuns(t *testing.T, method string) []rRun {
	t.Helper()
	b, err := os.ReadFile("testdata/rvectors/" + method + ".json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Runs []rRun `json:"runs"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	return d.Runs
}

func rProblem(t *testing.T, name string) *mghProblem {
	t.Helper()
	name = strings.ReplaceAll(name, "_", "-")
	if name == "helical-valley" {
		name = "helical"
	}
	for _, p := range mghProblems() {
		if p.name == name {
			return p
		}
	}
	t.Fatalf("no problem %q", name)
	return nil
}

func rFloat(t *testing.T, s string) float64 {
	t.Helper()
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// TestNashCGAgainstR runs CGNash with R's default controls (maxit 100) and
// compares value, gradient count and convergence code with R's.
func TestNashCGAgainstR(t *testing.T) {
	exact := 0
	for _, r := range loadRRuns(t, "cg") {
		p := rProblem(t, r.Problem)
		typ := map[string]CGType{"cg_type1": FletcherReeves, "cg_type2": PolakRibiere, "cg_type3": BealeSorenson}[r.ID]
		res, err := CGNash(p.f, p.grad, p.x0, &NashOptions{Type: typ})
		if err != nil {
			t.Fatal(err)
		}
		rv := rFloat(t, r.Value[0])
		t.Logf("%s %s: go f=%.10g njev=%d nfev=%d status=%d | R f=%.10g gr=%d fn=%d conv=%d",
			r.Problem, r.ID, res.Fun, res.Njev, res.Nfev, res.Status, rv, *r.Counts.Gradient, r.Counts.Function, r.Convergence)
		// The convergence code and the gradient count are R's on all 21 runs.
		if res.Status != r.Convergence || res.Njev != *r.Counts.Gradient {
			t.Errorf("%s %s: status %d njev %d, R %d %d", r.Problem, r.ID, res.Status, res.Njev, r.Convergence, *r.Counts.Gradient)
		}
		if res.Nfev == r.Counts.Function {
			exact++
			if math.Abs(res.Fun-rv) > 1e-3*(1+math.Abs(rv)) {
				t.Errorf("%s %s: f %g, R %g", r.Problem, r.ID, res.Fun, rv)
			}
		}
	}
	// 16 of the 21 runs also match R's function count; the other five (Polak-
	// Ribiere on Rosenbrock, helical valley, Brown-Dennis and Freudenstein-Roth,
	// Beale-Sorenson on Wood) drift by a few evaluations after dozens of
	// iterations: the problems here are summed in a different order from R's,
	// and a line search on these valleys amplifies the last bit.
	// 16 on the development machine (arm64, fused multiply-add); 15 on the
	// amd64 CI runners, where the last bit differs. The floor is 14.
	if exact < 14 {
		t.Errorf("only %d of 21 runs match R's function count", exact)
	}
}

// rClose reports whether a value agrees with R's: relative 1e-6 of the
// larger of |R| and 1e-8 (the runs end at values near zero, where R's own
// rounding decides the digits).
func rClose(got, want float64) bool {
	return math.Abs(got-want) <= 1e-6*math.Max(math.Abs(want), 1e-8)
}

// TestNashNMBFGSAgainstR: Nelder-Mead reproduces R's evaluation count,
// convergence code and value on all 7 problems; BFGS reproduces its gradient
// count and code on all 14 runs, and its evaluation count (to within one, in
// two runs) when the gradient is analytic (without one, R's fn excludes the
// finite-difference evaluations).
func TestNashNMBFGSAgainstR(t *testing.T) {
	for _, r := range loadRRuns(t, "neldermead") {
		p := rProblem(t, r.Problem)
		res, _ := NelderMeadNash(p.f, p.x0, nil)
		if res.Nfev != r.Counts.Function || res.Status != r.Convergence || !rClose(res.Fun, rFloat(t, r.Value[0])) {
			t.Errorf("nm %s: f %g nfev %d status %d; R %s %d %d", r.Problem, res.Fun, res.Nfev, res.Status, r.Value[0], r.Counts.Function, r.Convergence)
		}
	}
	for _, r := range loadRRuns(t, "bfgs") {
		p := rProblem(t, r.Problem)
		g := p.grad
		if r.ID == "bfgs_nogr" {
			g = nil
		}
		res, _ := BFGSNash(p.f, g, p.x0, nil)
		rv := rFloat(t, r.Value[0])
		bad := res.Njev != *r.Counts.Gradient || res.Status != r.Convergence ||
			math.Abs(res.Fun-rv) > 1e-9*(1+math.Abs(rv)) || (g != nil && (res.Nfev-r.Counts.Function > 1 || r.Counts.Function-res.Nfev > 1))
		if bad {
			t.Errorf("%s %s: f %g nfev %d njev %d status %d; R %s %d %d %d", r.ID, r.Problem, res.Fun, res.Nfev, res.Njev, res.Status, r.Value[0], r.Counts.Function, *r.Counts.Gradient, r.Convergence)
		}
	}
}
