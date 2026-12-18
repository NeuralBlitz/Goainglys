package losses

import (
	"math"
	"testing"
)

func TestSoftTargetCrossEntropy(t *testing.T) {
	got := CrossEntropyWithSoftmax([]float32{0, 0, 0, 0}, []float32{1, 0, 0.5, 0.5}, 2)
	if math.Abs(got-math.Log(2)) > 1e-12 {
		t.Fatal(got)
	}
}

func TestExtremeBinaryLoss(t *testing.T) {
	if got := BinaryCrossEntropy([]float32{1000}, []float32{0}); got != 1000 {
		t.Fatal(got)
	}
	if MSE(nil, nil) != 0 || BinaryCrossEntropy(nil, nil) != 0 {
		t.Fatal("empty loss must be zero")
	}
}

func TestMalformedCrossEntropy(t *testing.T) {
	if !math.IsNaN(CrossEntropy([]float32{1}, []int{0}, 2)) {
		t.Fatal("expected invalid shape signal")
	}
}
