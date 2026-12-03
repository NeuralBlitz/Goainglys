package core

import (
	"math"
	"path/filepath"
	"testing"
)

func TestBinaryFloatRoundtrip(t *testing.T) {
	values := []float32{-1.25, 0.125, 1.75, math.SmallestNonzeroFloat32}
	path := filepath.Join(t.TempDir(), "weights.bin")
	if err := SaveModelBinary(map[string]*Tensor{"w": NewTensorWithData(values, []int{4})}, path); err != nil {
		t.Fatal(err)
	}
	model, err := LoadModelBinary(path)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range values {
		if math.Float32bits(model["w"].Data[i]) != math.Float32bits(want) {
			t.Fatal(model["w"].Data)
		}
	}
}
