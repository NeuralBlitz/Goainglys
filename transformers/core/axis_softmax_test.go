package core

import (
	"math"
	"testing"
)

func TestSoftmaxEveryLane(t *testing.T) {
	x := NewTensorWithData([]float32{1, 3, 2, 4}, []int{2, 2})
	y := Softmax(x, 0)
	for j := 0; j < 2; j++ {
		if math.Abs(float64(y.Data[j]+y.Data[j+2])-1) > 1e-6 {
			t.Fatalf("lane %d: %v", j, y.Data)
		}
	}
}

func TestLogSoftmaxExtremeFinite(t *testing.T) {
	x := NewTensorWithData([]float32{0, -1000}, []int{2})
	y := LogSoftmax(x, 0)
	if y.Data[0] != 0 || y.Data[1] != -1000 {
		t.Fatal(y.Data)
	}
}
