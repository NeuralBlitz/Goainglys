package tensor

import (
	"math"
	"testing"
)

func layerNormTestTensor(shape []int, values []float64) *Tensor {
	t := New(shape...)
	if len(t.Data) != len(values) {
		panic("test data length mismatch")
	}
	copy(t.Data, values)
	return t
}

func layerNormAffineLoss(x, gamma, beta, upstream *Tensor, eps float64) float64 {
	normalized := LayerNorm(x, eps)
	features := gamma.Size()
	loss := 0.0
	for i := range normalized.Data {
		j := i % features
		loss += upstream.Data[i] * (normalized.Data[i]*gamma.Data[j] + beta.Data[j])
	}
	return loss
}

func TestLayerNormBackwardFiniteDifferences(t *testing.T) {
	tests := []struct {
		name     string
		shape    []int
		x        []float64
		upstream []float64
		gamma    []float64
		beta     []float64
	}{
		{
			name:     "one dimensional",
			shape:    []int{4},
			x:        []float64{0.4, -1.2, 2.3, 0.6},
			upstream: []float64{0.2, -0.6, 1.1, 0.5},
			gamma:    []float64{0.8, -1.3, 0.4, 1.7},
			beta:     []float64{-0.5, 0.2, 0.3, 0.9},
		},
		{
			name:     "two dimensional",
			shape:    []int{2, 3},
			x:        []float64{1, -2, 3, 0.7, 1.3, -0.5},
			upstream: []float64{0.5, -1, 2, 1.2, 0.3, -0.8},
			gamma:    []float64{1.3, -0.7, 0.5},
			beta:     []float64{0.2, 0.8, -0.3},
		},
		{
			name:     "three dimensional",
			shape:    []int{2, 2, 3},
			x:        []float64{1, -2, 3, 0.7, 1.3, -0.5, -1, 2, 0.4, 5, 3, -1},
			upstream: []float64{0.5, -1, 2, 1.2, 0.3, -0.8, 0.7, 1, -0.2, -0.3, 0.6, -1},
			gamma:    []float64{1.3, -0.7, 0.5},
			beta:     []float64{0.2, 0.8, -0.3},
		},
	}
	const eps = 1e-5
	const step = 1e-6
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			x := layerNormTestTensor(tc.shape, tc.x)
			upstream := layerNormTestTensor(tc.shape, tc.upstream)
			gamma := layerNormTestTensor([]int{len(tc.gamma)}, tc.gamma)
			beta := layerNormTestTensor([]int{len(tc.beta)}, tc.beta)
			dx, dgamma, dbeta := BackwardLayerNorm(x, gamma, beta, upstream, eps)

			params := []struct {
				name       string
				parameter  *Tensor
				derivative *Tensor
			}{
				{"input", x, dx},
				{"gamma", gamma, dgamma},
				{"beta", beta, dbeta},
			}
			for _, p := range params {
				for i := range p.parameter.Data {
					original := p.parameter.Data[i]
					p.parameter.Data[i] = original + step
					plus := layerNormAffineLoss(x, gamma, beta, upstream, eps)
					p.parameter.Data[i] = original - step
					minus := layerNormAffineLoss(x, gamma, beta, upstream, eps)
					p.parameter.Data[i] = original

					want := (plus - minus) / (2 * step)
					got := p.derivative.Data[i]
					if math.IsNaN(got) || math.IsInf(got, 0) ||
						math.Abs(got-want) > 2e-5*(1+math.Abs(want)) {
						t.Errorf("%s gradient[%d] = %.10g, finite difference = %.10g", p.name, i, got, want)
					}
				}
			}
		})
	}
}

func TestLayerNormForwardNormalizesLastDimension(t *testing.T) {
	x := layerNormTestTensor([]int{2, 2, 3}, []float64{
		1, 2, 3,
		4, 5, 6,
		-3, -2, -1,
		10, 11, 12,
	})
	const eps = 1e-5
	y := LayerNorm(x, eps)
	expected := 1 / math.Sqrt(2.0/3.0+eps)
	for row := 0; row < 4; row++ {
		for j, want := range []float64{-expected, 0, expected} {
			got := y.Data[row*3+j]
			if math.Abs(got-want) > 1e-10 {
				t.Fatalf("row %d feature %d: got %.12g, want %.12g", row, j, got, want)
			}
		}
	}
}

func TestLayerNormBackwardConstantRowFinite(t *testing.T) {
	x := layerNormTestTensor([]int{1, 3}, []float64{2, 2, 2})
	gamma := layerNormTestTensor([]int{3}, []float64{1, 2, 3})
	beta := New(3)
	upstream := layerNormTestTensor([]int{1, 3}, []float64{0.2, 0.4, -1.2})
	dx, dgamma, dbeta := BackwardLayerNorm(x, gamma, beta, upstream, 1e-5)
	sumDX := 0.0
	for _, value := range dx.Data {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			t.Fatalf("nonfinite input gradient: %v", value)
		}
		sumDX += value
	}
	if math.Abs(sumDX) > 1e-10 {
		t.Fatalf("constant row gradient sum = %g, want 0", sumDX)
	}
	for j := range dgamma.Data {
		if dgamma.Data[j] != 0 || dbeta.Data[j] != upstream.Data[j] {
			t.Fatalf("unexpected affine gradients at %d", j)
		}
	}
}

func TestLayerNormRejectsInvalidShapesAndEpsilon(t *testing.T) {
	x := New(2, 3)
	gamma, beta, grad := New(3), New(3), New(2, 3)
	tests := []struct {
		name string
		run  func()
	}{
		{"invalid gamma", func() { BackwardLayerNorm(x, New(4), beta, grad, 1e-5) }},
		{"invalid beta", func() { BackwardLayerNorm(x, gamma, New(4), grad, 1e-5) }},
		{"invalid upstream shape", func() { BackwardLayerNorm(x, gamma, beta, New(3, 2), 1e-5) }},
		{"zero epsilon", func() { BackwardLayerNorm(x, gamma, beta, grad, 0) }},
		{"negative epsilon", func() { LayerNorm(x, -1) }},
		{"zero feature dimension", func() { LayerNorm(New(2, 0), 1e-5) }},
		{"scalar input", func() { LayerNorm(New(), 1e-5) }},
		{"nil input", func() { BackwardLayerNorm(nil, gamma, beta, grad, 1e-5) }},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("expected a panic for invalid input")
				}
			}()
			tc.run()
		})
	}
}
