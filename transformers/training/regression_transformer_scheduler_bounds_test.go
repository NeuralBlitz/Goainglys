package training

import "testing"

type schedulerTestOptimizer struct{ lr float32 }

func (o *schedulerTestOptimizer) Step()                     {}
func (o *schedulerTestOptimizer) ZeroGrad()                 {}
func (o *schedulerTestOptimizer) SetLearningRate(v float32) { o.lr = v }

func TestSchedulerClampsAfterHorizon(t *testing.T) {
	for _, kind := range []SchedulerType{SchedulerLinear, SchedulerCosine} {
		o := &schedulerTestOptimizer{}
		s := NewScheduler(o, kind, 1, 3, 0.1)
		for i := 0; i < 10; i++ {
			s.Step()
		}
		if o.lr != 0 {
			t.Fatal(kind, o.lr)
		}
	}
}
