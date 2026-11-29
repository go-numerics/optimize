package optimize

import (
	"math"
)

// Nash's compact algorithms (J. C. Nash, Compact Numerical Methods for
// Computers, 2nd ed., Adam Hilger 1990 / CRC 2018, algorithms 19, 21 and 22):
// Nelder-Mead, variable metric (BFGS) and conjugate gradients. They are
// separate from the SciPy-style methods of Minimize: a different simplex
// initialisation, a backtracking line search with the acceptable-point test
// f <= f0 + AccTol*step*g.t, and a convergence test on the relative change of
// f only. The book itself is paywalled and was not opened; the algorithms are
// implemented from their published description (Nelder & Mead 1965, Fletcher
// 1970 for the update, Fletcher & Reeves 1964, Polak & Ribiere 1969, Beale
// 1972 / Sorenson 1969 for the beta formulas), so the iterates are expected to
// agree with other implementations of the same algorithms only where the
// documented parameters coincide; see docs/nash.md.

// CGType selects the beta formula of CGNash.
type CGType int

const (
	// FletcherReeves is beta = g.g / g0.g0.
	FletcherReeves CGType = 1
	// PolakRibiere is beta = g.(g-g0) / g0.g0.
	PolakRibiere CGType = 2
	// BealeSorenson is beta = g.(g-g0) / t.(g-g0), t the previous direction.
	BealeSorenson CGType = 3
)

// NashOptions are the controls of NelderMeadNash, BFGSNash and CGNash. The
// zero value selects the defaults noted on each field.
type NashOptions struct {
	// AbsTol stops the run when f <= AbsTol; only used when HasAbsTol is set.
	AbsTol    float64
	HasAbsTol bool
	// RelTol is the relative convergence tolerance on f (default
	// sqrt(machine epsilon) = 1.49e-8).
	RelTol float64
	// MaxIter bounds function evaluations (Nelder-Mead; default 500) or
	// gradient evaluations (BFGS, CG; default 100).
	MaxIter int
	// Alpha, Beta, Gamma are the reflection, contraction and expansion
	// factors of Nelder-Mead (defaults 1, 0.5, 2).
	Alpha, Beta, Gamma float64
	// Type is the CG beta formula (default FletcherReeves).
	Type CGType
	// NDEps is the central-difference step used when no gradient is given
	// (default 1e-3, per coordinate, unscaled).
	NDEps float64
	// Refined makes CGNash depart from R's observed iterates where R is
	// slow or stops early: the accepted step is fitted by the quadratic
	// through f(0), the slope and f(step) (R's iterates move to half the
	// accepted step), convergence tests the gradient norm alone, and a
	// negative Polak-Ribiere or Beale-Sorenson beta restarts the search (R
	// tests the beta numerator itself). The default reproduces R.
	Refined bool
}

const (
	nashAccTol   = 1e-4
	nashStepRedn = 0.2
	nashSetStep  = 1.7
	nashBig      = 1e35
)

func (o *NashOptions) relTol() float64 {
	if o == nil || o.RelTol <= 0 {
		return math.Sqrt(epsmch)
	}
	return o.RelTol
}

func (o *NashOptions) absTol() float64 {
	if o == nil || !o.HasAbsTol {
		return math.Inf(-1)
	}
	return o.AbsTol
}

func (o *NashOptions) maxIter(def int) int {
	if o == nil || o.MaxIter <= 0 {
		return def
	}
	return o.MaxIter
}

// nashGrad returns the gradient routine: the caller's, or central differences.
func nashGrad(f func([]float64) float64, grad func(x, g []float64), o *NashOptions, n int) (func(x, g []float64), *int) {
	extra := new(int)
	if grad != nil {
		return grad, extra
	}
	h := 1e-3
	if o != nil && o.NDEps > 0 {
		h = o.NDEps
	}
	return func(x, g []float64) {
		for i := 0; i < n; i++ {
			xi := x[i]
			x[i] = xi + h
			fp := f(x)
			x[i] = xi - h
			fm := f(x)
			x[i] = xi
			g[i] = (fp - fm) / (2 * h)
			*extra += 2
		}
	}, extra
}

// finiteF reports whether v is neither NaN nor infinite (v-v is 0 only then).
func finiteF(v float64) bool { return v-v == 0 }

func nashCheck(f func([]float64) float64, x0 []float64) error {
	if f == nil || len(x0) == 0 {
		return ErrInput
	}
	for _, v := range x0 {
		if !finiteF(v) {
			return ErrInput
		}
	}
	return nil
}

// NelderMeadNash minimises f from x0 by Nash's Nelder-Mead (algorithm 19).
// The objective must be finite at x0 (ErrInput otherwise); a non-finite value
// elsewhere is treated as a very large one. Status 0 is convergence (the
// simplex values agree to RelTol or f <= AbsTol), 1 the evaluation limit, 10 a
// degenerate simplex. Nfev counts evaluations.
func NelderMeadNash(f func([]float64) float64, x0 []float64, o *NashOptions) (*Result, error) {
	if err := nashCheck(f, x0); err != nil {
		return nil, err
	}
	n := len(x0)
	alpha, bet, gamm := 1.0, 0.5, 2.0
	if o != nil {
		if o.Alpha > 0 {
			alpha = o.Alpha
		}
		if o.Beta > 0 {
			bet = o.Beta
		}
		if o.Gamma > 0 {
			gamm = o.Gamma
		}
	}
	intol, abstol, maxit := o.relTol(), o.absTol(), o.maxIter(500)
	nfev := 0
	eval := func(x []float64) float64 {
		v := f(x)
		nfev++
		if !finiteF(v) {
			return nashBig
		}
		return v
	}
	f0 := f(x0)
	nfev++
	if !finiteF(f0) {
		return nil, ErrInput
	}
	convtol := intol * (math.Abs(f0) + intol)
	n1 := n + 1
	pt := make([][]float64, n1) // vertices
	fv := make([]float64, n1)   // values
	for j := range pt {
		pt[j] = clone(x0)
	}
	fv[0] = f0
	step := 0.0
	for _, v := range x0 {
		if 0.1*math.Abs(v) > step {
			step = 0.1 * math.Abs(v)
		}
	}
	if step == 0 {
		step = 0.1
	}
	size := 0.0
	for j := 1; j < n1; j++ {
		trystep := step
		for pt[j][j-1] == x0[j-1] && trystep < nashBig {
			pt[j][j-1] = x0[j-1] + trystep
			trystep *= 10
		}
		size += trystep
	}
	oldsize := size
	calcvert := true
	L := 0
	status, msg := 1, "evaluation limit reached"
	cen := make([]float64, n)
	b := make([]float64, n)
	for nfev <= maxit {
		if calcvert {
			for j := 0; j < n1; j++ {
				if j != L {
					fv[j] = eval(pt[j])
				}
			}
			calcvert = false
		}
		VL := fv[L]
		VH, H := VL, L
		for j := 0; j < n1; j++ {
			if j == L {
				continue
			}
			if fv[j] < VL {
				L, VL = j, fv[j]
			}
			if fv[j] > VH {
				H, VH = j, fv[j]
			}
		}
		if VH <= VL+convtol || VL <= abstol {
			status, msg = 0, "converged"
			break
		}
		for i := 0; i < n; i++ {
			t := -pt[H][i]
			for j := 0; j < n1; j++ {
				t += pt[j][i]
			}
			cen[i] = t / float64(n)
		}
		for i := range b {
			b[i] = (1+alpha)*cen[i] - alpha*pt[H][i]
		}
		VR := eval(b)
		if VR < VL {
			// expansion
			for i := range b {
				cen[i], b[i] = b[i], gamm*b[i]+(1-gamm)*cen[i]
			}
			fe := eval(b)
			if fe < VR {
				copy(pt[H], b)
				fv[H] = fe
			} else {
				copy(pt[H], cen) // cen now holds the reflected point
				fv[H] = VR
			}
			continue
		}
		if VR < VH {
			copy(pt[H], b)
			fv[H] = VR
		}
		for i := range b {
			b[i] = (1-bet)*pt[H][i] + bet*cen[i]
		}
		fc := eval(b)
		if fc < fv[H] {
			copy(pt[H], b)
			fv[H] = fc
		} else if VR >= VH {
			calcvert = true
			size = 0
			for j := 0; j < n1; j++ {
				if j == L {
					continue
				}
				for i := 0; i < n; i++ {
					pt[j][i] = bet*(pt[j][i]-pt[L][i]) + pt[L][i]
					size += math.Abs(pt[j][i] - pt[L][i])
				}
			}
			if size < oldsize {
				oldsize = size
			} else {
				status, msg = 10, "degenerate simplex"
				break
			}
		}
	}
	return &Result{
		X: clone(pt[L]), Fun: fv[L], Nfev: nfev, Nit: nfev,
		Status: status, Success: status == 0, Message: msg,
	}, nil
}

// BFGSNash minimises f from x0 by Nash's variable metric method (algorithm
// 21): an inverse-Hessian BFGS update with a backtracking line search from
// step 1. grad may be nil, in which case central differences of step NDEps are
// used (their evaluations are added to Nfev). Nit and Njev count gradient
// evaluations (MaxIter, default 100, bounds them). Status 0 is convergence, 1
// the iteration limit.
func BFGSNash(f func([]float64) float64, grad func(x, g []float64), x0 []float64, o *NashOptions) (*Result, error) {
	if err := nashCheck(f, x0); err != nil {
		return nil, err
	}
	n := len(x0)
	abstol, reltol, maxit := o.absTol(), o.relTol(), o.maxIter(100)
	gfn, extra := nashGrad(f, grad, o, n)
	b := clone(x0)
	g := make([]float64, n)
	t := make([]float64, n)
	X := make([]float64, n)
	c := make([]float64, n)
	B := make([]float64, n*n)
	fv := f(b)
	if !finiteF(fv) {
		return nil, ErrInput
	}
	funcount, gradcount, iter := 1, 1, 1
	fmin := fv
	gfn(b, g)
	ilast := gradcount
	count := 0
	status, msg := 0, "converged"
	for {
		if ilast == gradcount {
			for i := range B {
				B[i] = 0
			}
			for i := 0; i < n; i++ {
				B[i*n+i] = 1
			}
		}
		copy(X, b)
		copy(c, g)
		gradproj := 0.0
		for i := 0; i < n; i++ {
			s := 0.0
			for j := 0; j < n; j++ {
				s -= B[i*n+j] * g[j]
			}
			t[i] = s
			gradproj += s * g[i]
		}
		if gradproj < 0 {
			steplength := 1.0
			accpoint := false
			for {
				count = 0
				for i := 0; i < n; i++ {
					b[i] = X[i] + steplength*t[i]
					if 1+X[i] == 1+b[i] {
						count++
					}
				}
				if count < n {
					fv = f(b)
					funcount++
					accpoint = finiteF(fv) && fv <= fmin+gradproj*steplength*nashAccTol
					if !accpoint {
						steplength *= nashStepRedn
					}
				}
				if count == n || accpoint {
					break
				}
			}
			enough := fv > abstol && math.Abs(fv-fmin) > reltol*(math.Abs(fmin)+reltol)
			if !enough {
				count = n
				fmin = fv
			}
			if count < n {
				fmin = fv
				gfn(b, g)
				gradcount++
				iter++
				d1 := 0.0
				for i := 0; i < n; i++ {
					t[i] *= steplength
					c[i] = g[i] - c[i]
					d1 += t[i] * c[i]
				}
				if d1 > 0 {
					d2 := 0.0
					for i := 0; i < n; i++ {
						s := 0.0
						for j := 0; j < n; j++ {
							s += B[i*n+j] * c[j]
						}
						X[i] = s
						d2 += s * c[i]
					}
					d2 = 1 + d2/d1
					for i := 0; i < n; i++ {
						for j := 0; j < n; j++ {
							B[i*n+j] += (d2*t[i]*t[j] - X[i]*t[j] - t[i]*X[j]) / d1
						}
					}
				} else {
					ilast = gradcount
				}
			} else if ilast < gradcount {
				count = 0
				ilast = gradcount
			}
		} else {
			count = 0
			if ilast == gradcount {
				count = n
			} else {
				ilast = gradcount
			}
		}
		if iter >= maxit {
			status, msg = 1, "iteration limit reached"
			break
		}
		if gradcount-ilast > 2*n {
			ilast = gradcount
		}
		if count == n && ilast == gradcount {
			break
		}
	}
	gout := make([]float64, n)
	copy(gout, g)
	return &Result{
		X: b, Fun: fmin, Jac: gout, Nfev: funcount + *extra, Njev: gradcount, Nit: iter,
		Status: status, Success: status == 0, Message: msg,
	}, nil
}

// CGNash minimises f from x0 by Nash's conjugate gradients (algorithm 22)
// with the beta formula o.Type (Fletcher-Reeves by default), restarts every n
// directions, and a line search that backtracks from the previous step and
// then interpolates quadratically. grad may be nil as in BFGSNash. MaxIter
// (default 100) bounds gradient evaluations. Status 0 is convergence, 1 the
// iteration limit.
func CGNash(f func([]float64) float64, grad func(x, g []float64), x0 []float64, o *NashOptions) (*Result, error) {
	if err := nashCheck(f, x0); err != nil {
		return nil, err
	}
	n := len(x0)
	abstol, intol, maxit := o.absTol(), o.relTol(), o.maxIter(100)
	typ := FletcherReeves
	if o != nil && o.Type != 0 {
		typ = o.Type
	}
	if typ < FletcherReeves || typ > BealeSorenson {
		return nil, ErrInput
	}
	refined := o != nil && o.Refined
	gfn, extra := nashGrad(f, grad, o, n)
	b := clone(x0)
	g := make([]float64, n)
	t := make([]float64, n)
	X := make([]float64, n)
	c := make([]float64, n)
	fv := f(b)
	if !finiteF(fv) {
		return nil, ErrInput
	}
	funcount, gradcount := 1, 0
	fmin := fv
	tol := intol * float64(n) * math.Sqrt(intol)
	status, msg := 0, "converged"
	cyclimit := n
	for done := false; !done; {
		for i := range t {
			t[i] = 0
			c[i] = 0
		}
		cycle, oldstep, count := 0, 1.0, 0
		g1 := 0.0
		for {
			cycle++
			count++
			gradcount++
			if gradcount > maxit {
				status, msg = 1, "iteration limit reached"
				done = true
				break
			}
			gfn(b, g)
			// g1 is the squared gradient norm and alone decides
			// convergence; the beta numerator bn of Polak-Ribiere and
			// Beale-Sorenson can be zero or negative far from the
			// optimum, which must restart the search, not stop it.
			g1 = 0
			bn := 0.0
			g2 := 0.0
			for i := 0; i < n; i++ {
				X[i] = b[i]
				g1 += g[i] * g[i]
				switch typ {
				case FletcherReeves:
					bn += g[i] * g[i]
					g2 += c[i] * c[i]
				case PolakRibiere:
					bn += g[i] * (g[i] - c[i])
					g2 += c[i] * c[i]
				case BealeSorenson:
					bn += g[i] * (g[i] - c[i])
					g2 += t[i] * (g[i] - c[i])
				}
				c[i] = g[i]
			}
			if !refined {
				g1 = bn
			}
			if g1 > tol {
				g3 := 1.0
				if g2 > 0 {
					g3 = bn / g2
					if refined {
						g3 = math.Max(g3, 0)
					}
				}
				gradproj := 0.0
				for i := 0; i < n; i++ {
					t[i] = t[i]*g3 - g[i]
					gradproj += t[i] * g[i]
				}
				steplength := oldstep
				accpoint := false
				for {
					count = 0
					for i := 0; i < n; i++ {
						b[i] = X[i] + steplength*t[i]
						if 1+X[i] == 1+b[i] {
							count++
						}
					}
					if count < n {
						fv = f(b)
						funcount++
						accpoint = finiteF(fv) && fv <= fmin+gradproj*steplength*nashAccTol
						if !accpoint {
							steplength *= nashStepRedn
						}
					}
					if count == n || accpoint {
						break
					}
				}
				if count < n {
					// R's iterates show the interpolation base already equal
					// to the accepted value (the step is always halved);
					// the textbook quadratic fit uses the previous minimum.
					base := fv
					if o != nil && refined {
						base = fmin
					}
					newstep := 2 * (fv - base - gradproj*steplength)
					if newstep > 0 {
						newstep = -(gradproj * steplength * steplength / newstep)
						for i := 0; i < n; i++ {
							b[i] = X[i] + newstep*t[i]
						}
						fmin = fv
						fv = f(b)
						funcount++
						if fv < fmin {
							fmin = fv
						} else {
							for i := 0; i < n; i++ {
								b[i] = X[i] + steplength*t[i]
							}
						}
					} else {
						fmin = fv
					}
				}
				oldstep = math.Min(1, nashSetStep*steplength)
			}
			if !(count != n && g1 > tol && cycle != cyclimit) {
				break
			}
		}
		if done {
			break
		}
		if !(cycle != 1 || (count != n && g1 > tol && fmin > abstol)) {
			break
		}
	}
	gout := make([]float64, n)
	copy(gout, g)
	return &Result{
		X: b, Fun: fmin, Jac: gout, Nfev: funcount + *extra, Njev: gradcount, Nit: gradcount,
		Status: status, Success: status == 0, Message: msg,
	}, nil
}
