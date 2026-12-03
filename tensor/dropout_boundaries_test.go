package tensor

import (
	"math"
	"testing"
)

func TestDropoutBoundaryCases(t *testing.T) {
	x := New(2, 2)
	x.ReqGrad = true
	for i := range x.Data {
		x.Data[i] = float64(i + 1)
	}
	for _, p := range []float64{0, 1} {
		y := Dropout(x, p, true)
		if !y.ReqGrad {
			t.Fatal("lost gradient flag")
		}
		for i, v := range y.Data {
			if p == 1 && v != 0 {
				t.Fatalf("p=1 value %g", v)
			}
			if p == 0 && v != x.Data[i] {
				t.Fatalf("p=0 value %g", v)
			}
		}
	}
	if y := Dropout(x, 0.8, false); y.Data[0] != x.Data[0] {
		t.Fatal("inference changed value")
	}
}

func TestDropoutRejectsInvalidProbability(t *testing.T) {
	for _, p := range []float64{-0.1, 1.1, math.NaN(), math.Inf(1)} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("accepted probability %g", p)
				}
			}()
			Dropout(New(1), p, false)
		}()
	}
}
