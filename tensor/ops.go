package tensor

import (
	"math"
	"math/rand"
)

func MatMul(a, b *Tensor) *Tensor {
	if len(a.Shape) != 2 || len(b.Shape) != 2 {
		panic("MatMul requires 2D tensors")
	}
	if a.Shape[1] != b.Shape[0] {
		panic("MatMul dimension mismatch")
	}
	result := New(a.Shape[0], b.Shape[1])
	for i := 0; i < a.Shape[0]; i++ {
		for j := 0; j < b.Shape[1]; j++ {
			sum := 0.0
			for k := 0; k < a.Shape[1]; k++ {
				sum += a.Get(i, k) * b.Get(k, j)
			}
			result.Set(sum, i, j)
		}
	}
	return result
}

func Add(a, b *Tensor) *Tensor {
	if a.Size() != b.Size() {
		panic("Add dimension mismatch")
	}
	result := New(a.Shape...)
	for i := 0; i < a.Size(); i++ {
		result.Data[i] = a.Data[i] + b.Data[i]
	}
	return result
}

func Sub(a, b *Tensor) *Tensor {
	if a.Size() != b.Size() {
		panic("Sub dimension mismatch")
	}
	result := New(a.Shape...)
	for i := 0; i < a.Size(); i++ {
		result.Data[i] = a.Data[i] - b.Data[i]
	}
	return result
}

func Mul(a, b *Tensor) *Tensor {
	if a.Size() != b.Size() {
		panic("Mul dimension mismatch")
	}
	result := New(a.Shape...)
	for i := 0; i < a.Size(); i++ {
		result.Data[i] = a.Data[i] * b.Data[i]
	}
	return result
}

func Scale(a *Tensor, s float64) *Tensor {
	result := New(a.Shape...)
	for i := 0; i < a.Size(); i++ {
		result.Data[i] = a.Data[i] * s
	}
	return result
}

func AddScalar(a *Tensor, s float64) *Tensor {
	result := New(a.Shape...)
	for i := 0; i < a.Size(); i++ {
		result.Data[i] = a.Data[i] + s
	}
	return result
}

func ReLU(x *Tensor) *Tensor {
	result := New(x.Shape...)
	for i := 0; i < x.Size(); i++ {
		if x.Data[i] > 0 {
			result.Data[i] = x.Data[i]
		}
	}
	return result
}

func ReLUGrad(x, grad *Tensor) *Tensor {
	result := New(x.Shape...)
	for i := 0; i < x.Size(); i++ {
		if x.Data[i] > 0 {
			result.Data[i] = grad.Data[i]
		}
	}
	return result
}

// BackwardMatMul computes gradients for matrix multiplication
func BackwardMatMul(a, b, grad *Tensor) (*Tensor, *Tensor) {
	// grad shape: (a.Shape[0], b.Shape[1])
	// dL/da = grad * b.T
	da := New(a.Shape...)
	for i := 0; i < a.Shape[0]; i++ {
		for j := 0; j < a.Shape[1]; j++ {
			sum := 0.0
			for k := 0; k < b.Shape[1]; k++ {
				sum += grad.Get(i, k) * b.Get(j, k)
			}
			da.Set(sum, i, j)
		}
	}

	// dL/db = a.T * grad
	db := New(b.Shape...)
	for i := 0; i < b.Shape[0]; i++ {
		for j := 0; j < b.Shape[1]; j++ {
			sum := 0.0
			for k := 0; k < a.Shape[0]; k++ {
				sum += a.Get(k, i) * grad.Get(k, j)
			}
			db.Set(sum, i, j)
		}
	}

	return da, db
}

// BackwardAdd computes gradients for addition
func BackwardAdd(a, b, grad *Tensor) (*Tensor, *Tensor) {
	return grad, grad
}

// BackwardSub computes gradients for subtraction
func BackwardSub(a, b, grad *Tensor) (*Tensor, *Tensor) {
	return grad, Scale(grad, -1)
}

// BackwardMul computes gradients for element-wise multiplication
func BackwardMul(a, b, grad *Tensor) (*Tensor, *Tensor) {
	da := New(a.Shape...)
	db := New(b.Shape...)
	for i := 0; i < a.Size(); i++ {
		da.Data[i] = grad.Data[i] * b.Data[i]
		db.Data[i] = grad.Data[i] * a.Data[i]
	}
	return da, db
}

// BackwardSoftmax computes gradients for softmax
func BackwardSoftmax(x, grad *Tensor, axis int) *Tensor {
	// For softmax, the gradient is more complex
	// grad_i = sum_j (grad_j * y_j * (delta_ij - y_j))
	// where y is the softmax output
	result := New(x.Shape...)

	// First compute softmax output
	y := Softmax(x, axis)

	// For each position, compute the gradient
	dims := len(x.Shape)
	if axis < 0 {
		axis = dims + axis
	}

	// For simplicity, handle 2D case with axis=-1
	if dims == 2 && axis == 1 {
		for i := 0; i < x.Shape[0]; i++ {
			// Compute sum of grad * y for this row
			sum := 0.0
			for j := 0; j < x.Shape[1]; j++ {
				idx := i*x.Shape[1] + j
				sum += grad.Data[idx] * y.Data[idx]
			}
			// Compute gradient for each element
			for j := 0; j < x.Shape[1]; j++ {
				idx := i*x.Shape[1] + j
				result.Data[idx] = y.Data[idx] * (grad.Data[idx] - sum)
			}
		}
	} else {
		// Fallback: just pass through (shouldn't happen in our case)
		copy(result.Data, grad.Data)
	}

	return result
}

// BackwardLayerNorm computes gradients for layer normalization
// BackwardLayerNorm computes gradients of affine layer normalization along the
// final tensor dimension: y = gamma * (x - mean) / sqrt(variance + eps) + beta.
// gamma and beta have shape [features] and are shared across all leading axes.
func BackwardLayerNorm(x, gamma, beta, grad *Tensor, eps float64) (*Tensor, *Tensor, *Tensor) {
	if x == nil || gamma == nil || beta == nil || grad == nil {
		panic("BackwardLayerNorm: nil tensor")
	}
	if len(x.Shape) == 0 || x.Shape[len(x.Shape)-1] <= 0 {
		panic("BackwardLayerNorm: invalid feature dimension")
	}
	if !(eps > 0) || math.IsInf(eps, 0) {
		panic("BackwardLayerNorm: eps must be finite and positive")
	}

	features := x.Shape[len(x.Shape)-1]
	if len(gamma.Shape) != 1 || gamma.Shape[0] != features ||
		len(beta.Shape) != 1 || beta.Shape[0] != features {
		panic("BackwardLayerNorm: gamma and beta must match the final dimension")
	}
	if len(grad.Shape) != len(x.Shape) {
		panic("BackwardLayerNorm: gradient shape mismatch")
	}
	for i := range x.Shape {
		if grad.Shape[i] != x.Shape[i] {
			panic("BackwardLayerNorm: gradient shape mismatch")
		}
	}

	dx := New(x.Shape...)
	dgamma := New(gamma.Shape...)
	dbeta := New(beta.Shape...)
	n := float64(features)

	for row := 0; row < x.Size()/features; row++ {
		base := row * features
		mean := 0.0
		for j := 0; j < features; j++ {
			mean += x.Data[base+j]
		}
		mean /= n

		variance := 0.0
		for j := 0; j < features; j++ {
			diff := x.Data[base+j] - mean
			variance += diff * diff
		}
		variance /= n
		invStd := 1 / math.Sqrt(variance+eps)

		sumWeighted := 0.0
		sumWeightedNorm := 0.0
		for j := 0; j < features; j++ {
			normalized := (x.Data[base+j] - mean) * invStd
			dy := grad.Data[base+j]
			weighted := dy * gamma.Data[j]
			dbeta.Data[j] += dy
			dgamma.Data[j] += dy * normalized
			sumWeighted += weighted
			sumWeightedNorm += weighted * normalized
		}

		meanWeighted := sumWeighted / n
		meanWeightedNorm := sumWeightedNorm / n
		for j := 0; j < features; j++ {
			normalized := (x.Data[base+j] - mean) * invStd
			weighted := grad.Data[base+j] * gamma.Data[j]
			dx.Data[base+j] = invStd * (weighted - meanWeighted - normalized*meanWeightedNorm)
		}
	}
	return dx, dgamma, dbeta
}

func Softmax(x *Tensor, axis int) *Tensor {
	if axis < 0 || axis >= len(x.Shape) {
		panic("invalid axis for softmax")
	}
	width := x.Shape[axis]
	if width <= 0 {
		panic("softmax axis must be nonempty")
	}
	inner := 1
	for _, dim := range x.Shape[axis+1:] {
		inner *= dim
	}
	outer := 1
	for _, dim := range x.Shape[:axis] {
		outer *= dim
	}
	result := New(x.Shape...)
	result.ReqGrad = x.ReqGrad
	for outerIdx := 0; outerIdx < outer; outerIdx++ {
		for innerIdx := 0; innerIdx < inner; innerIdx++ {
			base := outerIdx*width*inner + innerIdx
			maxVal := math.Inf(-1)
			for j := 0; j < width; j++ {
				value := x.Data[base+j*inner]
				if math.IsNaN(value) || math.IsInf(value, 0) {
					panic("softmax input must be finite")
				}
				if value > maxVal {
					maxVal = value
				}
			}
			sum := 0.0
			for j := 0; j < width; j++ {
				value := math.Exp(x.Data[base+j*inner] - maxVal)
				result.Data[base+j*inner] = value
				sum += value
			}
			for j := 0; j < width; j++ {
				result.Data[base+j*inner] /= sum
			}
		}
	}
	return result
}

// LayerNorm normalizes each vector along the final tensor dimension without
// learned affine parameters. It supports tensors of any positive rank.
func LayerNorm(x *Tensor, eps float64) *Tensor {
	if x == nil || len(x.Shape) == 0 || x.Shape[len(x.Shape)-1] <= 0 {
		panic("LayerNorm: invalid feature dimension")
	}
	if !(eps > 0) || math.IsInf(eps, 0) {
		panic("LayerNorm: eps must be finite and positive")
	}

	result := New(x.Shape...)
	features := x.Shape[len(x.Shape)-1]
	n := float64(features)
	for row := 0; row < x.Size()/features; row++ {
		base := row * features
		mean := 0.0
		for j := 0; j < features; j++ {
			mean += x.Data[base+j]
		}
		mean /= n
		variance := 0.0
		for j := 0; j < features; j++ {
			diff := x.Data[base+j] - mean
			variance += diff * diff
		}
		variance /= n
		invStd := 1 / math.Sqrt(variance+eps)
		for j := 0; j < features; j++ {
			result.Data[base+j] = (x.Data[base+j] - mean) * invStd
		}
	}
	return result
}

func Dropout(x *Tensor, p float64, train bool) *Tensor {
	if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 || p > 1 {
		panic("dropout probability must be in [0,1]")
	}
	if !train || p == 0 {
		return x.Clone()
	}
	result := x.Clone()
	if p == 1 {
		for i := range result.Data {
			result.Data[i] = 0
		}
		return result
	}
	mask := New(x.Shape...)
	for i := 0; i < x.Size(); i++ {
		if rand.Float64() > p {
			mask.Data[i] = 1.0 / (1.0 - p)
			result.Data[i] *= mask.Data[i]
		} else {
			mask.Data[i] = 0
			result.Data[i] = 0
		}
	}
	return result
}

func Slice3D(t *Tensor, start, end, dim int) *Tensor {
	if dim < 0 || dim >= 3 {
		panic("invalid dimension")
	}
	if start < 0 || end > t.Shape[dim] || start >= end {
		panic("invalid slice range")
	}

	var newShape []int
	switch dim {
	case 0:
		newShape = []int{end - start, t.Shape[1], t.Shape[2]}
	case 1:
		newShape = []int{t.Shape[0], end - start, t.Shape[2]}
	case 2:
		newShape = []int{t.Shape[0], t.Shape[1], end - start}
	}

	result := New(newShape...)

	for i := 0; i < newShape[0]; i++ {
		for j := 0; j < newShape[1]; j++ {
			for k := 0; k < newShape[2]; k++ {
				var srcI, srcJ, srcK int
				switch dim {
				case 0:
					srcI, srcJ, srcK = i+start, j, k
				case 1:
					srcI, srcJ, srcK = i, j+start, k
				case 2:
					srcI, srcJ, srcK = i, j, k+start
				}
				result.Set(t.Get(srcI, srcJ, srcK), i, j, k)
			}
		}
	}
	return result
}

func Transpose3D(t *Tensor) *Tensor {
	if len(t.Shape) != 3 {
		panic("expected 3D tensor")
	}
	result := New(t.Shape[2], t.Shape[1], t.Shape[0])
	for i := 0; i < t.Shape[0]; i++ {
		for j := 0; j < t.Shape[1]; j++ {
			for k := 0; k < t.Shape[2]; k++ {
				result.Set(t.Get(i, j, k), k, j, i)
			}
		}
	}
	return result
}
