package optimizers

import (
	"math"
	"testing"
)

func TestAdamFirstStep(t *testing.T) {
	a := NewAdam(0.1, 0.9, 0.999, 1e-8)
	x := &Tensor{Data: []float32{1}, Shape: []int{1}}
	a.AddParams([]*Tensor{x})
	a.parameters[0].Grad = []float32{2}
	a.Step()
	if math.Abs(float64(x.Data[0])-0.9) > 1e-6 {
		t.Fatal(x.Data)
	}
}

func TestLionUsesSignAndSecondBeta(t *testing.T) {
	l := NewLion(0.1, 0.9, 0.99)
	x := &Tensor{Data: []float32{1}, Shape: []int{1}}
	l.AddParams([]*Tensor{x})
	l.parameters[0].Grad = []float32{5}
	l.Step()
	if math.Abs(float64(x.Data[0])-0.9) > 1e-6 || math.Abs(float64(l.parameters[0].ExpAvg[0])-0.05) > 1e-6 {
		t.Fatal(x.Data, l.parameters[0].ExpAvg)
	}
}
