package optimize

import (
	"math"
	"math/rand/v2"
)

// SANNRand is the random stream of SANN: uniform draws on [0, 1) for the
// acceptance test and standard normal draws for the default candidate
// kernel. A caller that must reproduce another system's stream plugs its own.
type SANNRand interface {
	Float64() float64
	NormFloat64() float64
}

// SANNOptions are the controls of SANN. The zero value selects the defaults
// noted on each field.
type SANNOptions struct {
	// MaxIter is the number of objective evaluations, the initial one
	// included (default 10000). SANN has no convergence test.
	MaxIter int
	// TMax is the number of evaluations at each temperature (default 10).
	TMax int
	// Temp is the starting temperature (default 10).
	Temp float64
	// Scale multiplies the standard deviation of the default Gaussian kernel,
	// which is the current temperature (default 1).
	Scale float64
	// Rand is the random stream; nil selects a PCG stream seeded by Seed.
	Rand SANNRand
	// Seed seeds the default stream (ignored when Rand is set).
	Seed uint64
	// Candidate generates the next candidate point cand from the current
	// point x at temperature temp, drawing from r. nil selects the Gaussian
	// Markov kernel cand[i] = x[i] + Scale*temp*N(0,1), drawn in index order.
	Candidate func(x, cand []float64, temp float64, r SANNRand)
}

// SANNTemperature is the logarithmic cooling schedule at iteration t >= 1
// (t = 1 is the first candidate): temp / log(((t-1) div tmax)*tmax + e),
// with integer division. It is constant over each block of tmax iterations.
func SANNTemperature(t, tmax int, temp float64) float64 {
	return temp / math.Log(float64((t-1)/tmax*tmax)+math.E)
}

// SANN minimises f from x0 by simulated annealing with Metropolis acceptance
// (Belisle 1992): a candidate is always accepted when it does not increase f,
// and otherwise with probability exp(-(f(cand)-f(x))/T) for the temperature T
// of SANNTemperature. It returns the best point visited, which need not be
// the last one. A non-finite f at a candidate rejects it; f must be finite at
// x0 (ErrInput otherwise). Nfev is MaxIter; Status is always 0, as there is no
// convergence criterion.
//
// Draws per iteration, in order: the candidate (n normals for the default
// kernel), then one uniform only when the candidate is worse.
func SANN(f func([]float64) float64, x0 []float64, o *SANNOptions) (*Result, error) {
	if err := nashCheck(f, x0); err != nil {
		return nil, err
	}
	var c SANNOptions
	if o != nil {
		c = *o
	}
	if c.MaxIter <= 0 {
		c.MaxIter = 10000
	}
	if c.TMax <= 0 {
		c.TMax = 10
	}
	if c.Temp <= 0 {
		c.Temp = 10
	}
	if c.Scale <= 0 {
		c.Scale = 1
	}
	if c.Rand == nil {
		c.Rand = pcgNormal{rand.New(rand.NewPCG(c.Seed, 0x9e3779b97f4a7c15))}
	}
	if c.Candidate == nil {
		scale := c.Scale
		c.Candidate = func(x, cand []float64, temp float64, r SANNRand) {
			for i := range x {
				cand[i] = x[i] + scale*temp*r.NormFloat64()
			}
		}
	}
	n := len(x0)
	x := clone(x0)
	y := f(x)
	if !finiteF(y) {
		return nil, ErrInput
	}
	best, ybest := clone(x), y
	cand := make([]float64, n)
	for t := 1; t < c.MaxIter; t++ {
		temp := SANNTemperature(t, c.TMax, c.Temp)
		c.Candidate(x, cand, temp, c.Rand)
		yc := f(cand)
		dy := yc - y
		if !finiteF(yc) {
			dy = math.Inf(1)
		}
		if dy <= 0 || c.Rand.Float64() < math.Exp(-dy/temp) {
			copy(x, cand)
			y = yc
			if y <= ybest {
				copy(best, x)
				ybest = y
			}
		}
	}
	return &Result{
		X: best, Fun: ybest, Nfev: c.MaxIter, Nit: c.MaxIter - 1,
		Success: true, Message: "completed MaxIter evaluations",
	}, nil
}

// pcgNormal adapts math/rand/v2 to SANNRand.
type pcgNormal struct{ *rand.Rand }
