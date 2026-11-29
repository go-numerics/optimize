package optimize

import (
	"math"
	"testing"
)

func TestPdFactor(t *testing.T) {
	l := make([]float64, 4)
	pdFactor([]float64{1, 2, 2, 1}, 2, l) // indefinite: shifted
	if !(l[0] > 0) || !(l[3] > 0) {
		t.Errorf("indefinite: %v", l)
	}
	pdFactor([]float64{0, 0, 0, 0}, 2, l) // zero: shifted
	if !(l[0] > 0) {
		t.Errorf("zero: %v", l)
	}
	pdFactor([]float64{4, 2, 2, 3}, 2, l) // positive definite: factored as is, no shift
	if l[0] != 2 || l[2] != 1 || l[3] != math.Sqrt(2) {
		t.Errorf("positive definite: %v", l)
	}
	pdFactor([]float64{math.NaN(), 0, 0, 1}, 2, l) // unrepairable: identity
	if l[0] != 1 || l[1] != 0 || l[3] != 1 {
		t.Errorf("nan: %v", l)
	}
}

func TestBFGSUpdateSkips(t *testing.T) {
	b := []float64{1, 0, 0, 1}
	bfgsUpdate(b, 2, []float64{1, 0}, []float64{-1, 0}) // negative curvature
	if b[0] != 1 || b[1] != 0 || b[3] != 1 {
		t.Errorf("update not skipped: %v", b)
	}
	bfgsUpdate(b, 2, []float64{1, 0}, []float64{2, 0}) // secant: B s = y
	if math.Abs(b[0]-2) > 1e-12 {
		t.Errorf("secant condition: %v", b)
	}
}
