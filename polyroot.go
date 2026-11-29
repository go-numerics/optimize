package optimize

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"sort"
)

// ErrNoConvergence reports an iteration that ran out of sweeps; the result
// returned with it is the best iterate.
var ErrNoConvergence = errors.New("optimize: no convergence")

// Polyroot returns the complex roots of the polynomial
//
//	coef[0] + coef[1]·z + … + coef[n]·zⁿ
//
// (coefficients in increasing order, as R's polyroot takes them), by the
// Ehrlich–Aberth simultaneous iteration (Ehrlich 1967, Aberth 1973) started
// on Bini's circle of radius from the Cauchy-type bound, with the
// reversed-polynomial evaluation for |z| > 1 so that high degrees do not
// overflow. Leading zero coefficients lower the degree and a zero constant
// term gives exact zero roots. The roots are returned by increasing modulus
// (ties by argument), the order R's polyroot lists them in for well separated
// moduli; this is a different algorithm from R's Jenkins–Traub, so equality
// is within the stated bound, not bit for bit:
// for a simple root z of condition number κ the error is a few ulp·κ·|z|.
//
// An all-zero or empty coefficient slice is an ErrInput; non-finite
// coefficients too. A failure to converge in 500 sweeps (multiple or
// clustered roots at the limit of the precision) returns the best iterate
// together with ErrNoConvergence.
func Polyroot(coef []complex128) ([]complex128, error) {
	for _, c := range coef {
		if cmplx.IsNaN(c) || cmplx.IsInf(c) {
			return nil, fmt.Errorf("%w: non-finite coefficient", ErrInput)
		}
	}
	n := len(coef)
	for n > 0 && coef[n-1] == 0 {
		n--
	}
	if n == 0 {
		return nil, fmt.Errorf("%w: zero polynomial", ErrInput)
	}
	c := append([]complex128(nil), coef[:n]...)
	// Exact zero roots.
	nz := 0
	for nz < len(c)-1 && c[nz] == 0 {
		nz++
	}
	c = c[nz:]
	deg := len(c) - 1
	roots := make([]complex128, 0, deg+nz)
	for range nz {
		roots = append(roots, 0)
	}
	z, err := aberth(c) // no roots for a constant: deg == 0 gives an empty z
	roots = append(roots, z...)
	sort.SliceStable(roots, func(i, j int) bool {
		ai, aj := cmplx.Abs(roots[i]), cmplx.Abs(roots[j])
		if math.Abs(ai-aj) > 1e-12*math.Max(ai, aj) {
			return ai < aj
		}
		return cmplx.Phase(roots[i]) < cmplx.Phase(roots[j])
	})
	return roots, err
}

// aberth solves a polynomial with c[0] != 0 and c[deg] != 0, deg >= 1.
func aberth(c []complex128) ([]complex128, error) {
	deg := len(c) - 1
	if deg == 1 {
		return []complex128{-c[0] / c[1]}, nil
	}
	// Starting points: a circle whose radius is the geometric mean bound
	// |c0/cn|^(1/n), with an irrational angular offset so that no start is
	// symmetric with a root.
	r := math.Pow(cmplx.Abs(c[0]/c[deg]), 1/float64(deg))
	// Cauchy-type safeguard for polynomials with a dominant middle term.
	var maxRatio float64
	for k := 1; k <= deg; k++ {
		if c[deg-k] != 0 {
			maxRatio = math.Max(maxRatio, math.Pow(cmplx.Abs(c[deg-k]/c[deg]), 1/float64(k)))
		}
	}
	if maxRatio > 0 && r < maxRatio/2 {
		r = maxRatio / 2
	}
	z := make([]complex128, deg)
	for i := range z {
		z[i] = cmplx.Rect(r, 2*math.Pi*float64(i)/float64(deg)+0.4)
	}
	done := make([]bool, deg)
	for sweep := 0; sweep < 500; sweep++ {
		all := true
		for i := range z {
			if done[i] {
				continue
			}
			ratio, settled := newtonRatio(c, z[i]) // p/p'
			var s complex128
			for j := range z {
				if j != i {
					s += 1 / (z[i] - z[j])
				}
			}
			w := ratio / (1 - ratio*s)
			if cmplx.IsNaN(w) || cmplx.IsInf(w) {
				// A coincident iterate: nudge it and carry on.
				z[i] += complex(1e-8*(1+cmplx.Abs(z[i])), 1e-8)
				all = false
				continue
			}
			z[i] -= w
			// One last step is taken from a settled iterate, then it rests.
			if settled || cmplx.Abs(w) <= 2*epsmch*cmplx.Abs(z[i]) || ratio == 0 {
				done[i] = true
			} else {
				all = false
			}
		}
		if all {
			return z, nil
		}
	}
	return z, ErrNoConvergence
}

// newtonRatio returns p(z)/p'(z) (0 when p(z) == 0), evaluating the reversed
// polynomial when |z| > 1 to avoid overflow.
//
// settled is true when |p(z)| is below the rounding noise of its own
// evaluation (a running bound, Σ|c_k||z|^k times 4·n·eps), so that no
// further step can improve z: ill-conditioned polynomials stop there
// instead of exhausting the sweeps.
func newtonRatio(c []complex128, z complex128) (ratio complex128, settled bool) {
	n := len(c) - 1
	noise := 4 * float64(n) * epsmch
	var p, dp complex128
	if cmplx.Abs(z) <= 1 {
		az := cmplx.Abs(z)
		p = c[n]
		a := cmplx.Abs(c[n])
		for k := n - 1; k >= 0; k-- {
			dp = dp*z + p
			p = p*z + c[k]
			a = a*az + cmplx.Abs(c[k])
		}
		if p == 0 {
			return 0, true
		}
		return p / dp, cmplx.Abs(p) <= noise*a
	}
	t := 1 / z
	at := cmplx.Abs(t)
	// q(t) = Σ c[k] t^(n-k): Horner over increasing k.
	q := c[0]
	a := cmplx.Abs(c[0])
	var dq complex128
	for k := 1; k <= n; k++ {
		dq = dq*t + q
		q = q*t + c[k]
		a = a*at + cmplx.Abs(c[k])
	}
	if q == 0 {
		return 0, true
	}
	// p/p' = z / (n - t q'/q)
	return z / (complex(float64(n), 0) - t*dq/q), cmplx.Abs(q) <= noise*a
}
