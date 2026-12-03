package tensor

import (
	"math"
	"testing"
)

func TestSoftmaxWorksAcrossDimensions(t *testing.T) {
	x := New(3)
	x.Data = []float64{1000, 1001, 1002}
	x.ReqGrad = true
	y := Softmax(x, 0)
	total := 0.0
	for _, v := range y.Data {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatal("nonfinite softmax")
		}
		total += v
	}
	if math.Abs(total-1) > 1e-12 || !y.ReqGrad || !(y.Data[0] < y.Data[1] && y.Data[1] < y.Data[2]) {
		t.Fatalf("bad 1D softmax: %v", y.Data)
	}
	z := New(2, 3, 4)
	for i := range z.Data {
		z.Data[i] = float64(i % 7)
	}
	out := Softmax(z, 1)
	for batch := 0; batch < 2; batch++ {
		for col := 0; col < 4; col++ {
			sum := 0.0
			for row := 0; row < 3; row++ {
				sum += out.Get(batch, row, col)
			}
			if math.Abs(sum-1) > 1e-12 {
				t.Fatalf("3D softmax sum %g", sum)
			}
		}
	}
}

func TestSoftmaxRejectsInvalidAxisOrNonfiniteInput(t *testing.T) {
	for _, test := range []struct {
		x    *Tensor
		axis int
	}{
		{New(2), 1},
		{New(0), 0},
		{&Tensor{Data: []float64{math.NaN()}, Shape: []int{1}}, 0},
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatal("expected softmax panic")
				}
			}()
			Softmax(test.x, test.axis)
		}()
	}
}
