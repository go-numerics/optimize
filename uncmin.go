package optimize

import (
	"math"
)

// Uncmin: an unconstrained minimiser in the style of Dennis & Schnabel's
// "Numerical Methods for Unconstrained Optimization and Nonlinear Equations"
// (the algorithm family behind R's nlm; Schnabel, Koontz & Weiss, "A modular
// system of algorithms for unconstrained minimization", ACM TOMS 11(4), 1985):
// a Newton-type step from a positive definite model Hessian (BFGS secant
// update or finite differences), globalised by a backtracking line search or
// a dogleg trust region, in variables scaled by TypSize. Written from the
// published description of the method, not from any implementation: the
// iterates are expected to differ from R's (docs/uncmin.md). The return codes
// are the documented meanings of nlm's codes 1 to 5.

// UncminMethod selects the globalisation strategy of Uncmin.
type UncminMethod int

const (
	// UncminLineSearch backtracks along the Newton step (quadratic then
	// cubic interpolation). R's nlm uses this one.
	UncminLineSearch UncminMethod = iota
	// UncminDogleg takes the dogleg step of a trust region.
	UncminDogleg
)

// UncminHessian selects how Uncmin forms its model Hessian.
type UncminHessian int

const (
	// UncminSecant keeps a BFGS approximation, started at
	// max(|f|, FScale)*I in scaled variables.
	UncminSecant UncminHessian = iota
	// UncminFiniteDiff rebuilds the Hessian at every iterate by forward
	// differences of the gradient.
	UncminFiniteDiff
)

// Termination codes of Uncmin (Result.Status), the documented meanings of
// nlm's `code`.
const (
	// UncminGradient: the relative gradient is close to zero.
	UncminGradient = 1
	// UncminStep: successive iterates are within StepTol.
	UncminStep = 2
	// UncminNoStep: the last global step found no lower point; the iterate
	// may be a local minimum or StepTol is too small.
	UncminNoStep = 3
	// UncminIterLim: the iteration limit was reached.
	UncminIterLim = 4
	// UncminStepMax: StepMax was exceeded five consecutive times.
	UncminStepMax = 5
)

// UncminOptions are the controls of Uncmin, named after nlm's arguments. The
// zero value selects the defaults noted on each field.
type UncminOptions struct {
	// Method is the global strategy (default UncminLineSearch).
	Method UncminMethod
	// Hessian is the model Hessian (default UncminSecant).
	Hessian UncminHessian
	// TypSize is the typical size of each parameter at the optimum
	// (default 1 each); the variables are x/TypSize inside the method.
	TypSize []float64
	// FScale is the typical size of f at the optimum (default 1).
	FScale float64
	// NDigit is the number of reliable digits of f, which sets the
	// finite-difference steps (default 12).
	NDigit int
	// GradTol stops on a small relative gradient (default 1e-6).
	GradTol float64
	// StepMax is the largest scaled step (default
	// max(1000*||x0/TypSize||, 1000)).
	StepMax float64
	// StepTol stops on a small relative step (default 1e-6).
	StepTol float64
	// IterLim is the iteration limit (default 100).
	IterLim int
}

var uncminMessages = [...]string{
	UncminGradient: "relative gradient is close to zero",
	UncminStep:     "successive iterates are within the step tolerance",
	UncminNoStep:   "last global step failed to locate a lower point",
	UncminIterLim:  "iteration limit exceeded",
	UncminStepMax:  "maximum step size exceeded 5 consecutive times",
}

type uncminState struct {
	n          int
	typ        []float64
	f          func([]float64) float64
	grad       func(x, g []float64)
	nfev, njev int
	nhev       int
	eta        float64
	central    bool
	xs, zt     []float64
}

// F evaluates f at the scaled point z.
func (s *uncminState) F(z []float64) float64 {
	for i, v := range z {
		s.xs[i] = v * s.typ[i]
	}
	s.nfev++
	return s.f(s.xs)
}

// G fills gz with the scaled gradient at z, where f(z) = fz.
func (s *uncminState) G(z, gz []float64, fz float64) {
	s.njev++
	if s.grad != nil {
		for i, v := range z {
			s.xs[i] = v * s.typ[i]
		}
		s.grad(s.xs, gz)
		for i := range gz {
			gz[i] *= s.typ[i]
		}
		return
	}
	copy(s.zt, z)
	for i, zi := range z {
		sc := math.Max(math.Abs(zi), 1)
		if s.central {
			h := math.Cbrt(s.eta) * sc
			s.zt[i] = zi + h
			fp := s.F(s.zt)
			s.zt[i] = zi - h
			gz[i] = (fp - s.F(s.zt)) / (2 * h)
		} else {
			h := math.Sqrt(s.eta) * sc
			s.zt[i] = zi + h
			h = s.zt[i] - zi
			gz[i] = (s.F(s.zt) - fz) / h
		}
		s.zt[i] = zi
	}
}

// fdHess fills h with the symmetrised forward difference of the gradient at z.
func (s *uncminState) fdHess(z, g, h []float64) {
	n := s.n
	zp := clone(z)
	gp := make([]float64, n)
	for j := 0; j < n; j++ {
		step := math.Sqrt(s.eta) * math.Max(math.Abs(z[j]), 1)
		zp[j] = z[j] + step
		step = zp[j] - z[j]
		s.nhev++
		fp := 0.0
		if s.grad == nil {
			fp = s.F(zp)
		}
		s.G(zp, gp, fp)
		for i := 0; i < n; i++ {
			h[i*n+j] = (gp[i] - g[i]) / step
		}
		zp[j] = z[j]
	}
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			m := (h[i*n+j] + h[j*n+i]) / 2
			h[i*n+j], h[j*n+i] = m, m
		}
	}
}

// Uncmin minimises f from x0. grad, when non-nil, fills g with the gradient
// of f at x; otherwise forward differences are used, switched to central
// differences once when a global step fails. Result.Status is the nlm-style
// code (UncminGradient ... UncminStepMax), Success is true for codes 1 and
// 2, Nit counts iterations, Nfev includes the evaluations spent on finite
// differences and Nhev the gradient evaluations of the finite-difference
// Hessian. Result.Jac is the gradient at X.
func Uncmin(f func([]float64) float64, grad func(x, g []float64), x0 []float64, o *UncminOptions) (*Result, error) {
	n := len(x0)
	if n == 0 || f == nil {
		return nil, ErrInput
	}
	var op UncminOptions
	if o != nil {
		op = *o
	}
	typ := make([]float64, n)
	if op.TypSize != nil && len(op.TypSize) != n {
		return nil, ErrDimension
	}
	for i := range typ {
		typ[i] = 1
		if op.TypSize != nil {
			typ[i] = math.Abs(op.TypSize[i])
		}
		if !(typ[i] > 0) || math.IsInf(typ[i], 0) || math.IsNaN(x0[i]) || math.IsInf(x0[i], 0) {
			return nil, ErrInput
		}
	}
	fscale, gradtol, steptol, iterlim := op.FScale, op.GradTol, op.StepTol, op.IterLim
	if fscale == 0 {
		fscale = 1
	}
	if gradtol == 0 {
		gradtol = 1e-6
	}
	if steptol == 0 {
		steptol = 1e-6
	}
	if iterlim == 0 {
		iterlim = 100
	}
	ndigit := op.NDigit
	if ndigit == 0 {
		ndigit = 12
	}
	s := &uncminState{n: n, typ: typ, f: f, grad: grad, xs: make([]float64, n), zt: make([]float64, n)}
	s.eta = math.Max(math.Pow(10, -float64(ndigit)), epsmch)
	z := make([]float64, n)
	for i := range z {
		z[i] = x0[i] / typ[i]
	}
	stepmax := op.StepMax
	if stepmax == 0 {
		stepmax = math.Max(1000*norm(z, 2), 1000)
	}
	fz := s.F(z)
	if math.IsNaN(fz) || math.IsInf(fz, 0) {
		return nil, ErrInput
	}
	g := make([]float64, n)
	s.G(z, g, fz)
	B := make([]float64, n*n)
	L := make([]float64, n*n)
	secant := op.Hessian == UncminSecant
	if secant {
		for i := 0; i < n; i++ {
			B[i*n+i] = math.Max(math.Abs(fz), fscale)
		}
	} else {
		s.fdHess(z, g, B)
	}
	relgrad := func() float64 {
		m := 0.0
		for i, gi := range g {
			m = math.Max(m, math.Abs(gi)*math.Max(math.Abs(z[i]), 1))
		}
		return m / math.Max(math.Abs(fz), fscale)
	}
	it, cnt, code := 0, 0, 0
	delta := -1.0
	if relgrad() <= gradtol {
		code = UncminGradient
	}
	for code == 0 {
		if it >= iterlim {
			code = UncminIterLim
			break
		}
		pdFactor(B, n, L)
		pn := make([]float64, n)
		cholSolve(L, n, g, pn)
		for i := range pn {
			pn[i] = -pn[i]
		}
		var zn []float64
		var fn float64
		var p []float64
		var ok bool
		if op.Method == UncminDogleg {
			zn, fn, p, ok = s.dogleg(z, fz, g, pn, L, steptol, stepmax, &delta)
		} else {
			zn, fn, p, ok = s.lineSearch(z, fz, g, pn, steptol, stepmax)
		}
		if !ok {
			if grad == nil && !s.central {
				s.central = true
				s.G(z, g, fz)
				continue
			}
			code = UncminNoStep
			break
		}
		it++
		gn := make([]float64, n)
		s.G(zn, gn, fn)
		if secant {
			sv := make([]float64, n)
			yv := make([]float64, n)
			for i := range sv {
				sv[i], yv[i] = zn[i]-z[i], gn[i]-g[i]
			}
			bfgsUpdate(B, n, sv, yv)
		} else {
			s.fdHess(zn, gn, B)
		}
		rs := 0.0
		for i := range p {
			rs = math.Max(rs, math.Abs(zn[i]-z[i])/math.Max(math.Abs(zn[i]), 1))
		}
		z, fz, g = zn, fn, gn
		if norm(p, 2) >= 0.99*stepmax {
			cnt++
		} else {
			cnt = 0
		}
		switch {
		case relgrad() <= gradtol:
			code = UncminGradient
		case rs <= steptol:
			code = UncminStep
		case cnt >= 5:
			code = UncminStepMax
		}
	}
	x := make([]float64, n)
	jac := make([]float64, n)
	for i := range x {
		x[i], jac[i] = z[i]*typ[i], g[i]/typ[i]
	}
	return &Result{X: x, Fun: fz, Jac: jac, Nit: it, Nfev: s.nfev, Njev: s.njev, Nhev: s.nhev,
		Status: code, Success: code == UncminGradient || code == UncminStep, Message: uncminMessages[code]}, nil
}

// clampStep limits an interpolated step to [0.1, 0.5] of the last one; a NaN
// or an infinity from a failed interpolation lands on a bound.
func clampStep(v, last float64) float64 {
	if !(v >= 0.1*last) {
		return 0.1 * last
	}
	return math.Min(v, 0.5*last)
}

// lineSearch backtracks along the Newton step pn (Dennis & Schnabel's
// quadratic-then-cubic scheme with the acceptance test
// f(x+lp) <= f(x) + 1e-4*l*g.p). It returns the new point, its value and the
// step taken; ok is false when no acceptable point exists above the minimum
// relative step.
func (s *uncminState) lineSearch(z []float64, fz float64, g, pn []float64, steptol, stepmax float64) (zn []float64, fn float64, p []float64, ok bool) {
	n := s.n
	p = clone(pn)
	if nn := norm(p, 2); nn > stepmax {
		for i := range p {
			p[i] *= stepmax / nn
		}
	}
	slope := dot(g, p)
	rl := 0.0
	for i := range p {
		rl = math.Max(rl, math.Abs(p[i])/math.Max(math.Abs(z[i]), 1))
	}
	rlmin := steptol / rl
	zn = make([]float64, n)
	lam, lamPrev, fPrev := 1.0, 0.0, 0.0
	for first := true; ; first = false {
		for i := range zn {
			zn[i] = z[i] + lam*p[i]
		}
		fn = s.F(zn)
		if fn <= fz+1e-4*lam*slope {
			ok = true
			break
		}
		if !(lam >= rlmin) {
			copy(zn, z)
			fn = fz
			break
		}
		var tmp float64
		t1 := fn - fz - lam*slope
		if first {
			tmp = -lam * lam * slope / (2 * t1)
		} else {
			t2 := fPrev - fz - lamPrev*slope
			d := lam - lamPrev
			a := (t1/(lam*lam) - t2/(lamPrev*lamPrev)) / d
			b := (-lamPrev*t1/(lam*lam) + lam*t2/(lamPrev*lamPrev)) / d
			tmp = (-b + math.Sqrt(b*b-3*a*slope)) / (3 * a)
		}
		lamPrev, fPrev = lam, fn
		lam = clampStep(tmp, lam)
	}
	for i := range p {
		p[i] *= lam
	}
	return zn, fn, p, ok
}

// dogleg takes a dogleg step inside the trust radius *delta (Powell 1970), in
// the metric of the model Hessian L*L'; a rejected step shrinks the radius by
// quadratic interpolation clamped to [0.1, 0.5], an accepted one resizes it by
// the ratio of actual to predicted reduction (below 1/4 shrink, above 3/4 on
// the boundary double).
func (s *uncminState) dogleg(z []float64, fz float64, g, pn, L []float64, steptol, stepmax float64, delta *float64) (zn []float64, fn float64, p []float64, ok bool) {
	n := s.n
	gg := dot(g, g)
	w := make([]float64, n)
	ltMul(L, n, g, w)
	gBg := dot(w, w)
	gn := math.Sqrt(gg)
	if *delta <= 0 {
		*delta = math.Min(gg*gn/gBg, stepmax)
	}
	nn := norm(pn, 2)
	t := gg / gBg
	zn = make([]float64, n)
	p = make([]float64, n)
	for {
		d := *delta
		switch {
		case nn <= d:
			copy(p, pn)
		case t*gn >= d:
			for i := range p {
				p[i] = -d / gn * g[i]
			}
		default:
			var a, b, c float64
			for i := range p {
				pc := -t * g[i]
				v := pn[i] - pc
				a += v * v
				b += 2 * pc * v
				c += pc * pc
			}
			c -= d * d
			sg := (-b + math.Sqrt(b*b-4*a*c)) / (2 * a)
			for i := range p {
				pc := -t * g[i]
				p[i] = pc + sg*(pn[i]-pc)
			}
		}
		for i := range zn {
			zn[i] = z[i] + p[i]
		}
		fn = s.F(zn)
		slope := dot(g, p)
		pnorm := norm(p, 2)
		if !(fn <= fz+1e-4*slope) {
			rl := 0.0
			for i := range p {
				rl = math.Max(rl, math.Abs(p[i])/math.Max(math.Abs(z[i]), 1))
			}
			if rl <= steptol {
				copy(zn, z)
				return zn, fz, p, false
			}
			*delta = clampStep(-slope*pnorm/(2*(fn-fz-slope)), pnorm)
			continue
		}
		ltMul(L, n, p, w)
		rho := (fn - fz) / (slope + 0.5*dot(w, w))
		switch {
		case rho < 0.25:
			*delta = 0.25 * pnorm
		case rho > 0.75 && pnorm >= 0.99*d:
			*delta = math.Min(2*d, stepmax)
		}
		return zn, fn, p, true
	}
}

// bfgsUpdate applies the BFGS update to the Hessian approximation B (n*n,
// row-major) with the step s and gradient change y; the update is skipped when
// the curvature s'y is not safely positive.
func bfgsUpdate(B []float64, n int, s, y []float64) {
	sy := dot(s, y)
	bs := make([]float64, n)
	for i := 0; i < n; i++ {
		bs[i] = dot(B[i*n:(i+1)*n], s)
	}
	sbs := dot(s, bs)
	if sy <= math.Sqrt(epsmch)*norm(s, 2)*norm(y, 2) || !(sbs > 0) {
		return
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			B[i*n+j] += y[i]*y[j]/sy - bs[i]*bs[j]/sbs
		}
	}
}

// cholLower factors the symmetric positive definite a (n*n, lower triangle
// read) as l*l'; it reports false when a is not positive definite.
func cholLower(a []float64, n int, l []float64) bool {
	for j := 0; j < n; j++ {
		sum := a[j*n+j]
		for k := 0; k < j; k++ {
			sum -= l[j*n+k] * l[j*n+k]
		}
		if !(sum > 0) {
			return false
		}
		d := math.Sqrt(sum)
		l[j*n+j] = d
		for i := j + 1; i < n; i++ {
			t := a[i*n+j]
			for k := 0; k < j; k++ {
				t -= l[i*n+k] * l[j*n+k]
			}
			l[i*n+j] = t / d
		}
	}
	return true
}

// pdFactor factors a, or a + mu*I for the smallest tried power of ten mu that
// makes it positive definite; a matrix that no shift repairs (NaN, Inf)
// yields the identity.
func pdFactor(a []float64, n int, l []float64) {
	if cholLower(a, n, l) {
		return
	}
	maxd := 0.0
	for i := 0; i < n; i++ {
		maxd = math.Max(maxd, math.Abs(a[i*n+i]))
	}
	mu := 1e-8 * math.Max(maxd, 1e-8)
	w := clone(a)
	for ; mu < 1e300; mu *= 10 {
		copy(w, a)
		for i := 0; i < n; i++ {
			w[i*n+i] += mu
		}
		if cholLower(w, n, l) {
			return
		}
	}
	for i := range l {
		l[i] = 0
	}
	for i := 0; i < n; i++ {
		l[i*n+i] = 1
	}
}

// cholSolve solves l*l'*x = b.
func cholSolve(l []float64, n int, b, x []float64) {
	for i := 0; i < n; i++ {
		v := b[i]
		for k := 0; k < i; k++ {
			v -= l[i*n+k] * x[k]
		}
		x[i] = v / l[i*n+i]
	}
	for i := n - 1; i >= 0; i-- {
		v := x[i]
		for k := i + 1; k < n; k++ {
			v -= l[k*n+i] * x[k]
		}
		x[i] = v / l[i*n+i]
	}
}

// ltMul sets w = l'*v for the lower triangle l.
func ltMul(l []float64, n int, v, w []float64) {
	for i := 0; i < n; i++ {
		sum := 0.0
		for k := i; k < n; k++ {
			sum += l[k*n+i] * v[k]
		}
		w[i] = sum
	}
}
