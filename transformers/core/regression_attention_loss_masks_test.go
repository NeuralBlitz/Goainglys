package core

import (
	"math"
	"testing"
)

func TestClassificationCrossEntropy(t *testing.T) {
	logits := NewTensorWithData([]float32{0, 0, 0, 0, 0, 0}, []int{2, 3})
	targets := NewTensorWithData([]float32{1, 2}, []int{2})
	if got := CrossEntropyLoss(logits, targets, -100); math.Abs(float64(got)-math.Log(3)) > 1e-6 {
		t.Fatal(got)
	}
}

func TestFullyMaskedAttentionReturnsZero(t *testing.T) {
	q := TensorOnes(2, 2)
	out := ScaledDotProductAttention(q, q, q, TensorZeros(2, 2), 1)
	for _, v := range out.Data {
		if v != 0 {
			t.Fatal(out.Data)
		}
	}
}
