package gpt

import (
	"math"
	"testing"

	"transformers/core"
)

func TestSinusoidalOddDimension(t *testing.T) {
	p := NewPositionalEncoding(3, 2, 0)
	y := p.Forward(core.TensorZeros(2, 3))
	want := math.Sin(math.Pow(10000, -2.0/3))
	if math.Abs(float64(y.Data[5])-want) > 1e-6 || y.Data[1] != 1 {
		t.Fatal(y.Data)
	}
}

func TestALiBiSlopesNotIdentical(t *testing.T) {
	p := NewALiBiPositionalEncoding(4)
	if p.GetSlope(0) == p.GetSlope(3) {
		t.Fatal("identical slopes")
	}
}
