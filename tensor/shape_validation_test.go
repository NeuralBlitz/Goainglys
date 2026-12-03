package tensor

import "testing"

func TestNewTensorOwnsShape(t *testing.T) {
	dims := []int{2, 3}
	x := New(dims...)
	dims[0] = 99
	if x.Shape[0] != 2 || x.Size() != 6 || len(x.Data) != 6 {
		t.Fatalf("constructor must own shape: %#v", x)
	}
	if scalar := New(); scalar.Size() != 1 {
		t.Fatalf("rank-zero scalar size=%d", scalar.Size())
	}
	if empty := New(0, 3); empty.Size() != 0 {
		t.Fatalf("empty shape size=%d", empty.Size())
	}
}

func TestTensorRejectsInvalidAndOverflowDimensions(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	for _, tc := range [][]int{{-1}, {maxInt, 2}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("expected panic for %v", tc)
				}
			}()
			New(tc...)
		}()
	}
	x := New(2, 3)
	for _, tc := range [][]int{{-2, -3}, {maxInt, 2}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("expected reshape panic for %v", tc)
				}
			}()
			x.Reshape(tc...)
		}()
	}
}

func TestNewParamRejectsEmptyLeadingDimension(t *testing.T) {
	for _, tc := range [][]int{{}, {0, 2}, {-1, 2}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("expected parameter panic for %v", tc)
				}
			}()
			NewParam(tc...)
		}()
	}
}
