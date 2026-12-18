package core

import "testing"

func TestTensorShapeOwnership(t *testing.T) {
	shape := []int{2, 3}
	x := NewTensor(shape...)
	shape[0] = 99
	if x.Shape[0] != 2 {
		t.Fatal(x.Shape)
	}
	x.Device = "test"
	y := x.Copy()
	y.Shape[0] = 1
	if x.Shape[0] != 2 || y.Device != x.Device {
		t.Fatal(x.Shape, y.Device)
	}
}

func TestTensorDataMismatch(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected shape mismatch panic")
		}
	}()
	NewTensorWithData([]float32{1}, []int{2})
}
