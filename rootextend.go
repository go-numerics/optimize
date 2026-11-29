package optimize

import (
	"fmt"
	"math"
)

// ExtendInt selects how BrentqExtend reacts when f has no sign change on the
// starting interval, with the semantics documented for the extendInt
// argument of R's uniroot (help page text only).
type ExtendInt string

const (
	// ExtendNo never extends: a missing sign change is ErrBracket.
	ExtendNo ExtendInt = "no"
	// ExtendYes extends the interval on both sides until f changes sign.
	ExtendYes ExtendInt = "yes"
	// ExtendDownX assumes f is monotone decreasing in x and extends only
	// the side that is needed.
	ExtendDownX ExtendInt = "downX"
	// ExtendUpX assumes f is monotone increasing in x and extends only the
	// side that is needed.
	ExtendUpX ExtendInt = "upX"
)

// maxExtend bounds the number of interval-doubling steps.
const maxExtend = 1000

// BrentqExtend is Brentq with an extendInt option. When f(a) and f(b) have
// the same sign the interval is widened, doubling the step each time, until
// a sign change is found (never beyond ±MaxFloat64: the search then fails
// with ErrBracket), and Brentq runs on the widened bracket. With ExtendUpX
// (ExtendDownX) f is assumed increasing (decreasing), so only the lower end
// moves when f(a) has the wrong sign for a root to its right, and only the
// upper end moves otherwise; contradictory end values are ErrBracket. The
// returned FunctionCalls include the extension evaluations.
//
// The expansion schedule (start step b−a, doubled each time) is this
// package's own; R's exact steps are not reproduced, so only the root, not
// the iterates, is comparable with uniroot(extendInt=...).
func BrentqExtend(f func(float64) float64, a, b float64, ext ExtendInt, o *BracketOptions) (*RootScalarResult, error) {
	switch ext {
	case "", ExtendNo:
		return Brentq(f, a, b, o)
	case ExtendYes, ExtendDownX, ExtendUpX:
	default:
		return nil, fmt.Errorf("%w: unknown extendInt %q", ErrInput, string(ext))
	}
	if !(a < b) || math.IsInf(a, 0) || math.IsInf(b, 0) {
		return nil, fmt.Errorf("%w: need finite a < b", ErrInput)
	}
	calls := 0
	g := func(x float64) float64 { calls++; return f(x) }
	fa, fb := g(a), g(b)
	if math.IsNaN(fa) || math.IsNaN(fb) {
		return nil, fmt.Errorf("%w: f is NaN at an end point", ErrInput)
	}
	if fa == 0 || fb == 0 || !sameSign(fa, fb) {
		r, err := Brentq(g, a, b, o)
		return addCalls(r, calls), err
	}
	// Which side(s) may move.
	var left, right bool
	switch ext {
	case ExtendYes:
		left, right = true, true
	case ExtendUpX:
		// increasing: positive at both ends -> root is left of a.
		left, right = fa > 0, fa < 0
	case ExtendDownX:
		left, right = fa < 0, fa > 0
	}
	step := b - a
	lo, hi := a, b
	for i := 0; i < maxExtend; i++ {
		if left {
			lo -= step
			fl := g(lo)
			if math.IsNaN(fl) || math.IsInf(lo, 0) {
				return nil, ErrBracket
			}
			if fl == 0 || !sameSign(fl, fa) {
				r, err := Brentq(g, lo, a, o)
				return addCalls(r, calls), err
			}
			a, fa = lo, fl
		}
		if right {
			hi += step
			fh := g(hi)
			if math.IsNaN(fh) || math.IsInf(hi, 0) {
				return nil, ErrBracket
			}
			if fh == 0 || !sameSign(fh, fb) {
				r, err := Brentq(g, b, hi, o)
				return addCalls(r, calls), err
			}
			b, fb = hi, fh
		}
		step *= 2
	}
	return nil, ErrBracket
}

// addCalls sets r's evaluation count to n, the true total including the
// extension steps (every evaluation goes through the counting wrapper).
func addCalls(r *RootScalarResult, n int) *RootScalarResult {
	if r != nil {
		r.FunctionCalls = n
	}
	return r
}
