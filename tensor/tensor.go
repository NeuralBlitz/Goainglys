package tensor

import (
	"math"
	"math/rand"
)

type Tensor struct {
	Data    []float64
	Shape   []int
	Grad    []float64
	ReqGrad bool
}

// tensorSize rejects negative dimensions and integer multiplication overflow.
// Zero-sized tensors remain supported; a rank-zero shape is a scalar.
func tensorSize(shape []int) int {
	size := 1
	for _, d := range shape {
		if d < 0 {
			panic("tensor dimensions must be nonnegative")
		}
		if d != 0 && size > int(^uint(0)>>1)/d {
			panic("tensor shape size overflow")
		}
		size *= d
	}
	return size
}

func New(shape ...int) *Tensor {
	size := tensorSize(shape)
	return &Tensor{
		Data:  make([]float64, size),
		Shape: append([]int(nil), shape...),
		Grad:  make([]float64, size),
	}
}

func (t *Tensor) Dim(i int) int {
	if i < 0 || i >= len(t.Shape) {
		return 0
	}
	return t.Shape[i]
}

func (t *Tensor) Size() int {
	size := 1
	for _, d := range t.Shape {
		size *= d
	}
	return size
}

func (t *Tensor) Index(indices ...int) int {
	if len(indices) != len(t.Shape) {
		panic("indices dimension mismatch")
	}
	idx := 0
	multiplier := 1
	for i := len(indices) - 1; i >= 0; i-- {
		if indices[i] < 0 || indices[i] >= t.Shape[i] {
			panic("tensor index out of bounds")
		}
		idx += indices[i] * multiplier
		multiplier *= t.Shape[i]
	}
	return idx
}

func (t *Tensor) Get(indices ...int) float64 {
	return t.Data[t.Index(indices...)]
}

func (t *Tensor) Set(v float64, indices ...int) {
	t.Data[t.Index(indices...)] = v
}

func (t *Tensor) Reshape(shape ...int) *Tensor {
	newSize := tensorSize(shape)
	if newSize != t.Size() {
		panic("cannot reshape: size mismatch")
	}
	newShape := append([]int(nil), shape...)
	return &Tensor{
		Data:    t.Data,
		Shape:   newShape,
		Grad:    t.Grad,
		ReqGrad: t.ReqGrad,
	}
}

func (t *Tensor) Transpose() *Tensor {
	if len(t.Shape) != 2 {
		panic("transpose only supports 2D tensors")
	}
	result := New(t.Shape[1], t.Shape[0])
	result.ReqGrad = t.ReqGrad
	for i := 0; i < t.Shape[0]; i++ {
		for j := 0; j < t.Shape[1]; j++ {
			dst := result.Index(j, i)
			src := t.Index(i, j)
			result.Data[dst] = t.Data[src]
			result.Grad[dst] = t.Grad[src]
		}
	}
	return result
}

func (t *Tensor) Clone() *Tensor {
	data := make([]float64, t.Size())
	grad := make([]float64, t.Size())
	copy(data, t.Data)
	copy(grad, t.Grad)
	shape := make([]int, len(t.Shape))
	copy(shape, t.Shape)
	return &Tensor{
		Data:    data,
		Shape:   shape,
		Grad:    grad,
		ReqGrad: t.ReqGrad,
	}
}

func (t *Tensor) ZeroGrad() {
	for i := range t.Grad {
		t.Grad[i] = 0
	}
}

type Param struct {
	Data *Tensor
	Grad *Tensor
}

func NewParam(shape ...int) *Param {
	if len(shape) == 0 || shape[0] <= 0 {
		panic("parameter requires a positive leading dimension")
	}
	data := New(shape...)
	data.ReqGrad = true
	for i := range data.Data {
		scale := math.Sqrt(2.0 / float64(shape[0]))
		data.Data[i] = rand.NormFloat64() * scale
	}
	return &Param{
		Data: data,
		Grad: New(shape...),
	}
}

func (p *Param) ZeroGrad() {
	p.Grad.ZeroGrad()
}

// checkGradShape refuses silent gradient truncation and mismatched axes.
func (p *Param) checkGradShape(d *Tensor) {
	if p == nil || p.Grad == nil || d == nil ||
		len(p.Grad.Shape) != len(d.Shape) ||
		len(p.Grad.Data) != len(d.Data) {
		panic("parameter gradient shape mismatch")
	}
	for i := range p.Grad.Shape {
		if p.Grad.Shape[i] != d.Shape[i] {
			panic("parameter gradient shape mismatch")
		}
	}
}

func (p *Param) SetGrad(d *Tensor) {
	p.checkGradShape(d)
	copy(p.Grad.Data, d.Data)
}

func (p *Param) AddGrad(d *Tensor) {
	p.checkGradShape(d)
	for i := range p.Grad.Data {
		p.Grad.Data[i] += d.Data[i]
	}
}
