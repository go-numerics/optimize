package optimize

import "math"

// Moré, Garbow & Hillstrom (1981) least-squares test problems as sum-of-squares
// objectives with analytic gradients, shared by the Nash / uncmin / PORT tests.

type mghProblem struct {
	name  string
	x0    []float64
	fStar float64 // known minimum value
	// fAlt lists other minima a method may legitimately reach.
	fAlt  []float64
	xStar []float64
	m     int
	res   func(x, r []float64)           // residuals
	jac   func(x []float64, j []float64) // m x n row-major
}

func (p *mghProblem) f(x []float64) float64 {
	r := make([]float64, p.m)
	p.res(x, r)
	s := 0.0
	for _, v := range r {
		s += float64(v * v)
	}
	return s
}

func (p *mghProblem) grad(x, g []float64) {
	n := len(x)
	r := make([]float64, p.m)
	j := make([]float64, p.m*n)
	p.res(x, r)
	p.jac(x, j)
	for k := 0; k < n; k++ {
		s := 0.0
		for i := 0; i < p.m; i++ {
			s += r[i] * j[i*n+k]
		}
		g[k] = 2 * s
	}
}

func mghProblems() []*mghProblem {
	rosen := &mghProblem{name: "rosenbrock", x0: []float64{-1.2, 1}, xStar: []float64{1, 1}, m: 2,
		res: func(x, r []float64) { r[0] = 10 * (x[1] - x[0]*x[0]); r[1] = 1 - x[0] },
		jac: func(x, j []float64) { j[0], j[1], j[2], j[3] = -20*x[0], 10, -1, 0 }}
	beale := &mghProblem{name: "beale", x0: []float64{1, 1}, xStar: []float64{3, 0.5}, m: 3,
		res: func(x, r []float64) {
			for i := 0; i < 3; i++ {
				c := []float64{1.5, 2.25, 2.625}[i]
				r[i] = c - x[0]*(1-math.Pow(x[1], float64(i+1)))
			}
		},
		jac: func(x, j []float64) {
			for i := 0; i < 3; i++ {
				p := float64(i + 1)
				j[i*2] = -(1 - math.Pow(x[1], p))
				j[i*2+1] = x[0] * p * math.Pow(x[1], p-1)
			}
		}}
	helical := &mghProblem{name: "helical", x0: []float64{-1, 0, 0}, xStar: []float64{1, 0, 0}, m: 3,
		res: func(x, r []float64) {
			th := math.Atan(x[1]/x[0]) / (2 * math.Pi)
			if x[0] < 0 {
				th += 0.5
			}
			r[0] = 10 * (x[2] - 10*th)
			r[1] = 10 * (math.Hypot(x[0], x[1]) - 1)
			r[2] = x[2]
		},
		jac: func(x, j []float64) {
			rho2 := x[0]*x[0] + x[1]*x[1]
			rho := math.Sqrt(rho2)
			for i := range j {
				j[i] = 0
			}
			j[0] = 100 * x[1] / (2 * math.Pi * rho2)
			j[1] = -100 * x[0] / (2 * math.Pi * rho2)
			j[2] = 10
			j[3] = 10 * x[0] / rho
			j[4] = 10 * x[1] / rho
			j[8] = 1
		}}
	wood := &mghProblem{name: "wood", x0: []float64{-3, -1, -3, -1}, xStar: []float64{1, 1, 1, 1}, m: 6,
		res: func(x, r []float64) {
			s10, s90, s19 := math.Sqrt(10), math.Sqrt(90), 1/math.Sqrt(10)
			r[0] = 10 * (x[1] - x[0]*x[0])
			r[1] = 1 - x[0]
			r[2] = s90 * (x[3] - x[2]*x[2])
			r[3] = 1 - x[2]
			r[4] = s10 * (x[1] + x[3] - 2)
			r[5] = s19 * (x[1] - x[3])
		},
		jac: func(x, j []float64) {
			for i := range j {
				j[i] = 0
			}
			s10, s90, s19 := math.Sqrt(10), math.Sqrt(90), 1/math.Sqrt(10)
			j[0], j[1] = -20*x[0], 10
			j[4] = -1
			j[2*4+2], j[2*4+3] = -2*s90*x[2], s90
			j[3*4+2] = -1
			j[4*4+1], j[4*4+3] = s10, s10
			j[5*4+1], j[5*4+3] = s19, -s19
		}}
	powell := &mghProblem{name: "powell-singular", x0: []float64{3, -1, 0, 1}, xStar: []float64{0, 0, 0, 0}, m: 4,
		res: func(x, r []float64) {
			r[0] = x[0] + 10*x[1]
			r[1] = math.Sqrt(5) * (x[2] - x[3])
			r[2] = (x[1] - 2*x[2]) * (x[1] - 2*x[2])
			r[3] = math.Sqrt(10) * (x[0] - x[3]) * (x[0] - x[3])
		},
		jac: func(x, j []float64) {
			for i := range j {
				j[i] = 0
			}
			j[0], j[1] = 1, 10
			j[4+2], j[4+3] = math.Sqrt(5), -math.Sqrt(5)
			t := 2 * (x[1] - 2*x[2])
			j[8+1], j[8+2] = t, -2*t
			u := 2 * math.Sqrt(10) * (x[0] - x[3])
			j[12], j[12+3] = u, -u
		}}
	fr := &mghProblem{name: "freudenstein-roth", x0: []float64{0.5, -2}, fStar: 48.98425367, fAlt: []float64{0}, xStar: []float64{11.41277899, -0.8968052538}, m: 2,
		res: func(x, r []float64) {
			r[0] = -13 + x[0] + ((5-x[1])*x[1]-2)*x[1]
			r[1] = -29 + x[0] + ((x[1]+1)*x[1]-14)*x[1]
		},
		jac: func(x, j []float64) {
			j[0], j[1] = 1, 10*x[1]-3*x[1]*x[1]-2
			j[2], j[3] = 1, 3*x[1]*x[1]+2*x[1]-14
		}}
	bd := &mghProblem{name: "brown-dennis", x0: []float64{25, 5, -5, -1}, fStar: 85822.2, m: 20,
		res: func(x, r []float64) {
			for i := 0; i < 20; i++ {
				t := float64(i+1) / 5
				a := x[0] + t*x[1] - math.Exp(t)
				b := x[2] + x[3]*math.Sin(t) - math.Cos(t)
				r[i] = a*a + b*b
			}
		},
		jac: func(x, j []float64) {
			for i := 0; i < 20; i++ {
				t := float64(i+1) / 5
				a := x[0] + t*x[1] - math.Exp(t)
				b := x[2] + x[3]*math.Sin(t) - math.Cos(t)
				j[i*4], j[i*4+1] = 2*a, 2*a*t
				j[i*4+2], j[i*4+3] = 2*b, 2*b*math.Sin(t)
			}
		}}
	return []*mghProblem{rosen, beale, helical, wood, powell, fr, bd}
}
