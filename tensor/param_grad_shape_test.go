package tensor

import "testing"

func TestParameterGradShapeValidation(t *testing.T) {
	p := NewParam(2, 3)
	good := New(2, 3)
	for i := range good.Data {
		good.Data[i] = float64(i + 1)
	}
	p.SetGrad(good)
	p.AddGrad(good)
	if p.Grad.Data[0] != 2 || p.Grad.Data[5] != 12 {
		t.Fatal("gradient accumulation failed")
	}
	for _, bad := range []*Tensor{New(3, 2), New(6), New(2, 2), nil} {
		for _, action := range []func(){func() { p.SetGrad(bad) }, func() { p.AddGrad(bad) }} {
			func() {
				defer func() {
					if recover() == nil {
						t.Errorf("accepted incorrect gradient %#v", bad)
					}
				}()
				action()
			}()
		}
	}
}
