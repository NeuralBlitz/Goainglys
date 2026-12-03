package core

import (
	"math"
	"testing"
)

func TestQuantizationIntegerLevels(t *testing.T) {
	x := NewTensorWithData([]float32{0, 0.123, 1}, []int{3})
	q, err := QuantizeTensor(x, NewQuantizationConfig(4, true, false))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range q.Data {
		if float64(v) != math.Round(float64(v)) {
			t.Fatal(q.Data)
		}
	}
}

func TestAsymmetricConstantTensor(t *testing.T) {
	x := NewTensorWithData([]float32{3, 3}, []int{2})
	c := NewQuantizationConfig(8, false, false)
	q, err := QuantizeTensor(x, c)
	if err != nil {
		t.Fatal(err)
	}
	y, err := DequantizeTensor(q, c)
	if err != nil || math.Abs(float64(y.Data[0])-3) > 1e-5 {
		t.Fatal(y, err)
	}
}
