package optimize

import (
	"fmt"
	"math"
	"strings"
)

// Termination codes of NLMinB, Result.Status. 4, 8, 9 and 10 carry the numbers
// of R's nlminb messages ("relative convergence (4)", "false convergence (8)",
// ...); NLMinBGradient has no R counterpart.
const (
	// NLMinBRelative: the relative reduction of f fell below RelTol.
	NLMinBRelative = 4
	// NLMinBFalse: the line search could not make progress, the point is
	// probably not a minimum.
	NLMinBFalse = 8
	// NLMinBEvalLimit: more than EvalMax evaluations.
	NLMinBEvalLimit = 9
	// NLMinBIterLimit: more than IterMax iterations.
	NLMinBIterLimit = 10
	// NLMinBGradient: the projected gradient is below GradTol.
	NLMinBGradient = 11
)

// NLMinBOptions are the options of NLMinB; zero values select R's defaults
// where there is one.
type NLMinBOptions struct {
	// EvalMax bounds the evaluations of f (R eval.max, 200); with a finite
	// difference gradient the extra evaluations of the gradient are not counted.
	EvalMax int
	// IterMax bounds the iterations (R iter.max, 150).
	IterMax int
	// RelTol is the relative reduction of f below which the run has converged
	// (R rel.tol, 1e-10).
	RelTol float64
	// GradTol stops the run when the largest component of the projected
	// gradient falls below it (1e-12). R has no such test.
	GradTol float64
}

// NLMinB minimises f(x) subject to lower <= x <= upper, the counterpart of R's
// nlminb. lower and upper may be nil (free) or hold one value per variable,
// with +-Inf for a missing side. grad may be nil: a forward finite difference
// (turned backward at an upper bound) then supplies it. A start outside the
// box is moved onto it. The algorithm is a limited-memory quasi-Newton method
// with projected search (L-BFGS-B), not PORT: it finds the same optimum within
// the bound of docs/nlminb.md, with another path.
//
// Failure to converge is not an error: Result.Status holds the code, Message
// the text and Success tells whether the run converged (4 or 11).
func NLMinB(f func([]float64) float64, grad func(x, g []float64), x0, lower, upper []float64, o *NLMinBOptions) (*Result, error) {
	n := len(x0)
	if f == nil || n == 0 {
		return nil, fmt.Errorf("%w: NLMinB needs f and a start", ErrInput)
	}
	for _, v := range x0 {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("%w: non-finite start", ErrInput)
		}
	}
	var opt NLMinBOptions
	if o != nil {
		opt = *o
	}
	if opt.EvalMax <= 0 {
		opt.EvalMax = 200
	}
	if opt.IterMax <= 0 {
		opt.IterMax = 150
	}
	if opt.RelTol <= 0 {
		opt.RelTol = 1e-10
	}
	if opt.GradTol <= 0 {
		opt.GradTol = 1e-12
	}
	lo, hi := lower, upper
	if lo == nil {
		lo = fill(n, math.Inf(-1))
	}
	if hi == nil {
		hi = fill(n, math.Inf(1))
	}
	if len(lo) != n || len(hi) != n {
		return nil, ErrDimension
	}
	bounds := make([]Bound, n)
	x := make([]float64, n)
	for i := range bounds {
		// An inconsistent box (NaN, lower above upper) is refused by Minimize.
		bounds[i] = Bound{lo[i], hi[i]}
		x[i] = math.Min(math.Max(x0[i], lo[i]), hi[i])
	}
	fdEvals := 0
	g := grad
	if g == nil {
		g = func(z, gz []float64) {
			f0 := f(z)
			w := append([]float64(nil), z...)
			for i := range z {
				h := 1.4901161193847656e-8 * math.Max(1, math.Abs(z[i]))
				if z[i]+h > hi[i] {
					h = -h
				}
				w[i] = z[i] + h
				gz[i] = (f(w) - f0) / h
				w[i] = z[i]
			}
			fdEvals += n + 1
		}
	}
	res, err := Minimize(Problem{Func: f, Grad: g}, x, LBFGSB, &Options{
		Bounds: bounds, Ftol: opt.RelTol, Gtol: opt.GradTol,
		MaxIter: opt.IterMax, MaxFev: opt.EvalMax,
	})
	if err == nil {
		finishNLMinB(res, fdEvals)
	}
	return res, err
}

// finishNLMinB adds the finite-difference evaluations and renames the
// L-BFGS-B outcome to nlminb's.
func finishNLMinB(res *Result, fdEvals int) {
	res.Nfev += fdEvals
	switch {
	case res.Message == lbMsgConvF:
		res.Status, res.Success, res.Message = NLMinBRelative, true, "relative convergence (4)"
	case res.Message == lbMsgConvGrad:
		res.Status, res.Success, res.Message = NLMinBGradient, true, "projected gradient below GradTol"
	case res.Message == lbMsgMaxFun:
		res.Status, res.Success, res.Message = NLMinBEvalLimit, false, "function evaluation limit reached without convergence (9)"
	case res.Message == lbMsgMaxIter:
		res.Status, res.Success, res.Message = NLMinBIterLimit, false, "iteration limit reached without convergence (10)"
	default:
		res.Status, res.Success, res.Message = NLMinBFalse, false, "false convergence (8): "+strings.TrimPrefix(res.Message, lbMsgAbnormal)
	}
}

func fill(n int, v float64) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = v
	}
	return s
}
