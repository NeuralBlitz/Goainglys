package tensor

import "testing"

func TestTransposePreservesGradientAndFlag(t *testing.T) {
	x := New(2, 3)
	x.ReqGrad = true
	for i := range x.Data {
		x.Data[i] = float64(i + 1)
		x.Grad[i] = float64(10 + i)
	}
	y := x.Transpose()
	if !y.ReqGrad || y.Shape[0] != 3 || y.Shape[1] != 2 {
		t.Fatalf("transpose shape/flag: %#v", y)
	}
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			if y.Get(j, i) != x.Get(i, j) || y.Grad[y.Index(j, i)] != x.Grad[x.Index(i, j)] {
				t.Fatalf("transpose missed (%d,%d)", i, j)
			}
		}
	}
	if y.Grad[0] != 10 {
		t.Fatal("missing gradient")
	}
}
