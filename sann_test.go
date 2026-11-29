package optimize

import (
	"errors"
	"math"
	"testing"
)

// scriptRand replays fixed draws, so the Metropolis walk is exact.
type scriptRand struct {
	norm, unif []float64
	ni, ui     int
}

func (s *scriptRand) NormFloat64() float64 { v := s.norm[s.ni]; s.ni++; return v }
func (s *scriptRand) Float64() float64     { v := s.unif[s.ui]; s.ui++; return v }

func TestSANNTemperature(t *testing.T) {
	// Constant over a block of tmax evaluations, then temp/log(k*tmax + e).
	for tt := 1; tt <= 10; tt++ {
		if got := SANNTemperature(tt, 10, 10); got != 10 {
			t.Errorf("t=%d: %g, want 10", tt, got)
		}
	}
	want := 10 / math.Log(10+math.E)
	for tt := 11; tt <= 20; tt++ {
		if got := SANNTemperature(tt, 10, 10); got != want {
			t.Errorf("t=%d: %g, want %g", tt, got, want)
		}
	}
	if got, w := SANNTemperature(101, 10, 2), 2/math.Log(100+math.E); got != w {
		t.Errorf("t=101: %g, want %g", got, w)
	}
	if SANNTemperature(5, 1, 3) != 3/math.Log(4+math.E) {
		t.Error("tmax=1")
	}
}

func TestSANNScriptedWalk(t *testing.T) {
	f := func(x []float64) float64 { return x[0] * x[0] }
	// Iteration 1 (T=10): cand = 1 + 10*(-0.1) = 0, better, accepted, no uniform.
	// Iteration 2 (T=10): cand = 0 + 10*1 = 10, dy = 100, u = 0.5 > e^-10, rejected.
	// Iteration 3 (T=10): cand = 10 again, u = 0 < e^-10, accepted although worse.
	// Iteration 4 (T=10): cand = 10 + 10*(-1) = 0, accepted (f falls to 0 = best).
	r := &scriptRand{norm: []float64{-0.1, 1, 1, -1}, unif: []float64{0.5, 0}}
	res, err := SANN(f, []float64{1}, &SANNOptions{MaxIter: 5, Rand: r})
	// MaxIter 5 is the initial evaluation and 4 candidates.
	if err != nil || r.ni != 4 || r.ui != 2 {
		t.Fatalf("err %v, normals %d (want 4), uniforms %d (want 2)", err, r.ni, r.ui)
	}
	if res.Fun != 0 || res.X[0] != 0 || res.Nfev != 5 || res.Status != 0 || !res.Success {
		t.Errorf("%+v", res)
	}
}

func TestSANNReturnsBestNotLast(t *testing.T) {
	f := func(x []float64) float64 { return x[0] * x[0] }
	// The walk reaches 0 and is then dragged away by an accepted uphill move.
	r := &scriptRand{norm: []float64{-0.5, 1}, unif: []float64{0}}
	res, err := SANN(f, []float64{5}, &SANNOptions{MaxIter: 3, Rand: r})
	if err != nil || res.Fun != 0 || res.X[0] != 0 {
		t.Errorf("%v %+v", err, res)
	}
}

func TestSANNNonFiniteCandidateIsRejected(t *testing.T) {
	f := func(x []float64) float64 {
		if x[0] > 5 {
			return math.NaN()
		}
		return x[0] * x[0]
	}
	// u = 0 would accept any finite uphill move; a NaN one must still be refused.
	r := &scriptRand{norm: []float64{1, 1}, unif: []float64{0, 0}}
	res, err := SANN(f, []float64{1}, &SANNOptions{MaxIter: 2, Rand: r})
	if err != nil || res.X[0] != 1 || res.Fun != 1 {
		t.Errorf("%v %+v", err, res)
	}
}

func TestSANNSeededAndBound(t *testing.T) {
	// Stated bound: from (1, 1), Temp 1, Scale 0.1, 20000 evaluations, every
	// seed tried ends within 1e-2 of the minimum of the sphere.
	f := func(x []float64) float64 { return x[0]*x[0] + x[1]*x[1] }
	for seed := uint64(1); seed <= 5; seed++ {
		o := &SANNOptions{MaxIter: 20000, Temp: 1, Scale: 0.1, Seed: seed}
		a, err := SANN(f, []float64{1, 1}, o)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := SANN(f, []float64{1, 1}, o)
		if a.Fun != b.Fun || a.X[0] != b.X[0] || a.X[1] != b.X[1] {
			t.Errorf("seed %d is not reproducible", seed)
		}
		if a.Fun > 1e-2 {
			t.Errorf("seed %d: f = %g", seed, a.Fun)
		}
	}
	o1, _ := SANN(f, []float64{1, 1}, &SANNOptions{MaxIter: 50, Seed: 1})
	o2, _ := SANN(f, []float64{1, 1}, &SANNOptions{MaxIter: 50, Seed: 2})
	if o1.X[0] == o2.X[0] && o1.X[1] == o2.X[1] {
		t.Error("two seeds gave one walk")
	}
}

func TestSANNOptionsAndGuards(t *testing.T) {
	f := func(x []float64) float64 { return x[0] * x[0] }
	if _, err := SANN(f, nil, nil); !errors.Is(err, ErrInput) {
		t.Errorf("empty x0: %v", err)
	}
	if _, err := SANN(f, []float64{math.NaN()}, nil); !errors.Is(err, ErrInput) {
		t.Errorf("NaN x0: %v", err)
	}
	if _, err := SANN(func([]float64) float64 { return math.Inf(1) }, []float64{1}, nil); !errors.Is(err, ErrInput) {
		t.Errorf("infinite f(x0): %v", err)
	}
	// A custom kernel replaces the Gaussian one, and Scale multiplies the default.
	calls := 0
	k := func(x, cand []float64, temp float64, r SANNRand) { calls++; cand[0] = x[0] }
	res, err := SANN(f, []float64{2}, &SANNOptions{MaxIter: 7, Candidate: k, Seed: 1})
	if err != nil || calls != 6 || res.Fun != 4 {
		t.Errorf("kernel: %v calls %d %+v", err, calls, res)
	}
	g := func(x []float64) float64 { return (x[0] - 6) * (x[0] - 6) }
	r := &scriptRand{norm: []float64{1}}
	res, _ = SANN(g, []float64{0}, &SANNOptions{MaxIter: 2, Scale: 3, Temp: 2, Rand: r})
	// Candidate = 0 + Scale*T*1 = 3*2*1 = 6, the minimum of g.
	if res.X[0] != 6 || res.Fun != 0 {
		t.Errorf("scale: %+v", res)
	}
}

func TestSANNDefaultsAreApplied(t *testing.T) {
	f := func(x []float64) float64 { return x[0] * x[0] }
	res, err := SANN(f, []float64{1}, nil)
	if err != nil || res.Nfev != 10000 {
		t.Errorf("%v %+v", err, res)
	}
	// Defaults Temp 10, TMax 10, Scale 1: the first candidate is 5 + 10*z.
	r := &scriptRand{norm: []float64{-0.5}, unif: nil}
	res, err = SANN(f, []float64{5}, &SANNOptions{MaxIter: 2, Rand: r})
	if err != nil || res.X[0] != 0 {
		t.Errorf("%v %+v", err, res)
	}
	r = &scriptRand{norm: []float64{-0.5}, unif: nil}
	res, _ = SANN(f, []float64{5}, &SANNOptions{MaxIter: 2, Rand: r, Temp: -1, TMax: -1, Scale: -1})
	if res.X[0] != 0 {
		t.Errorf("negative options must select defaults: %+v", res)
	}
}
