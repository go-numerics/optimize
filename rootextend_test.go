package optimize

import (
	"errors"
	"math"
	"testing"
)

func TestBrentqExtend(t *testing.T) {
	up := func(x float64) float64 { return x - 1000 }            // increasing, root 1000
	down := func(x float64) float64 { return 1000 - x }          // decreasing, root 1000
	upL := func(x float64) float64 { return x + 5000 }           // increasing, root -5000
	cube := func(x float64) float64 { return math.Pow(x-37, 3) } // root 37
	cases := []struct {
		name string
		f    func(float64) float64
		ext  ExtendInt
		want float64
	}{
		{"yes up right", up, ExtendYes, 1000},
		{"yes down right", down, ExtendYes, 1000},
		{"upX right", up, ExtendUpX, 1000},
		{"downX right", down, ExtendDownX, 1000},
		{"upX left", upL, ExtendUpX, -5000},
		{"yes left", upL, ExtendYes, -5000},
		{"yes odd", cube, ExtendYes, 37},
		{"upX odd", cube, ExtendUpX, 37},
	}
	for _, c := range cases {
		r, err := BrentqExtend(c.f, 0, 1, c.ext, nil)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if math.Abs(r.Root-c.want) > 1e-6*math.Max(1, math.Abs(c.want)) {
			t.Errorf("%s: root %v want %v", c.name, r.Root, c.want)
		}
		// A triple root (cube) is flat: Brentq may exhaust MaxIter there.
		if (!r.Converged && c.name != "yes odd" && c.name != "upX odd") || r.FunctionCalls < 3 {
			t.Errorf("%s: converged=%v calls=%d", c.name, r.Converged, r.FunctionCalls)
		}
	}
}

func TestBrentqExtendNoAndErrors(t *testing.T) {
	f := func(x float64) float64 { return x - 1000 }
	if _, err := BrentqExtend(f, 0, 1, ExtendNo, nil); !errors.Is(err, ErrBracket) {
		t.Errorf("no: %v", err)
	}
	if _, err := BrentqExtend(f, 0, 1, "", nil); !errors.Is(err, ErrBracket) {
		t.Errorf("empty: %v", err)
	}
	// Wrong monotone declaration: downX on an increasing f with no root on
	// the side it extends never changes sign.
	if _, err := BrentqExtend(f, 0, 1, ExtendDownX, nil); !errors.Is(err, ErrBracket) {
		t.Errorf("downX wrong: %v", err)
	}
	// No root at all.
	if _, err := BrentqExtend(func(x float64) float64 { return 1 + x*x }, 0, 1, ExtendYes, nil); !errors.Is(err, ErrBracket) {
		t.Errorf("no root: %v", err)
	}
	if _, err := BrentqExtend(f, 0, 1, "sideways", nil); !errors.Is(err, ErrInput) {
		t.Errorf("bad ext: %v", err)
	}
	if _, err := BrentqExtend(f, 1, 0, ExtendYes, nil); !errors.Is(err, ErrInput) {
		t.Errorf("bad interval: %v", err)
	}
	if _, err := BrentqExtend(func(float64) float64 { return math.NaN() }, 0, 1, ExtendYes, nil); !errors.Is(err, ErrInput) {
		t.Errorf("nan: %v", err)
	}
	// NaN met while extending to the left and to the right.
	nanL := func(x float64) float64 {
		if x < -10 {
			return math.NaN()
		}
		return x + 5000
	}
	if _, err := BrentqExtend(nanL, 0, 1, ExtendYes, nil); !errors.Is(err, ErrBracket) {
		t.Errorf("nan left: %v", err)
	}
	// (negative values, so a NaN read as "positive" would fake a sign change)
	nanLneg := func(x float64) float64 {
		if x < -10 {
			return math.NaN()
		}
		return -1 - x*x
	}
	if _, err := BrentqExtend(nanLneg, 0, 1, ExtendYes, nil); !errors.Is(err, ErrBracket) {
		t.Errorf("nan left neg: %v", err)
	}
	nanR := func(x float64) float64 {
		if x > 10 {
			return math.NaN()
		}
		return x - 5000
	}
	if _, err := BrentqExtend(nanR, 0, 1, ExtendYes, nil); !errors.Is(err, ErrBracket) {
		t.Errorf("nan right: %v", err)
	}
	// A valid bracket is untouched and matches Brentq exactly.
	g := func(x float64) float64 { return x*x - 2 }
	a, _ := BrentqExtend(g, 0, 2, ExtendYes, nil)
	b, _ := Brentq(g, 0, 2, nil)
	// (the two end values are evaluated once more before Brentq starts)
	if a.Root != b.Root || a.Iterations != b.Iterations || a.FunctionCalls != b.FunctionCalls+2 {
		t.Errorf("valid bracket differs: %+v %+v", a, b)
	}
	// Root at an end point after extension is found exactly.
	h := func(x float64) float64 { return x - 2 }
	r, err := BrentqExtend(h, 0, 1, ExtendYes, nil)
	if err != nil || r.Root != 2 {
		t.Errorf("end-point root: %+v %v", r, err)
	}
}
