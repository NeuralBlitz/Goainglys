package losses

import (
	"math"
)

func CrossEntropy(logits []float32, targets []int, vocabSize int) float64 {
	if len(logits) == 0 || len(targets) == 0 {
		return 0
	}

	if vocabSize <= 0 || len(logits)%vocabSize != 0 || len(logits)/vocabSize != len(targets) {
		return math.NaN()
	}
	seqLen := len(targets)
	loss := 0.0
	count := 0

	for i := 0; i < seqLen; i++ {
		targetIdx := targets[i]
		if targetIdx < 0 || targetIdx >= vocabSize {
			continue
		}

		maxLogit := float32(-math.MaxFloat32)
		offset := i * vocabSize
		for j := 0; j < vocabSize; j++ {
			if logits[offset+j] > maxLogit {
				maxLogit = logits[offset+j]
			}
		}

		sum := float32(0)
		for j := 0; j < vocabSize; j++ {
			sum += float32(math.Exp(float64(logits[offset+j] - maxLogit)))
		}

		logProb := float64(logits[offset+targetIdx]-maxLogit) - math.Log(float64(sum))
		loss -= logProb
		count++
	}

	if count > 0 {
		loss /= float64(count)
	}

	return loss
}

// CrossEntropyWithSoftmax expects one target distribution per vocabulary-sized row.
func CrossEntropyWithSoftmax(logits []float32, targets []float32, vocabSize int) float64 {
	if len(logits) == 0 && len(targets) == 0 {
		return 0
	}
	if vocabSize <= 0 || len(logits) != len(targets) || len(logits)%vocabSize != 0 {
		return math.NaN()
	}
	loss := 0.0
	for offset := 0; offset < len(logits); offset += vocabSize {
		maxLogit := float64(logits[offset])
		for j := 1; j < vocabSize; j++ {
			maxLogit = math.Max(maxLogit, float64(logits[offset+j]))
		}
		sum := 0.0
		for j := 0; j < vocabSize; j++ {
			sum += math.Exp(float64(logits[offset+j]) - maxLogit)
		}
		for j := 0; j < vocabSize; j++ {
			target := float64(targets[offset+j])
			if target < 0 || math.IsNaN(target) || math.IsInf(target, 0) {
				return math.NaN()
			}
			if target != 0 {
				loss += target * (math.Log(sum) - (float64(logits[offset+j]) - maxLogit))
			}
		}
	}
	return loss / float64(len(logits)/vocabSize)
}

func MSE(predictions, targets []float32) float64 {
	if len(predictions) != len(targets) || len(predictions) == 0 {
		return 0
	}

	sum := 0.0
	for i := range predictions {
		diff := float64(predictions[i]) - float64(targets[i])
		sum += diff * diff
	}

	return sum / float64(len(predictions))
}

func BinaryCrossEntropy(logits, targets []float32) float64 {
	if len(logits) != len(targets) || len(logits) == 0 {
		return 0
	}

	loss := 0.0

	for i := range logits {
		x := float64(logits[i])
		t := float64(targets[i])
		loss += math.Max(x, 0) - x*t + math.Log1p(math.Exp(-math.Abs(x)))
	}

	return loss / float64(len(logits))
}

type LossFunction func([]float32, []int, int) float64

var RegisteredLosses = map[string]LossFunction{
	"cross_entropy": CrossEntropy,
}

func GetLoss(name string) LossFunction {
	if loss, ok := RegisteredLosses[name]; ok {
		return loss
	}
	return CrossEntropy
}
