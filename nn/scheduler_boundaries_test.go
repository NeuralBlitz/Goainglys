package nn

import (
	"math"
	"testing"
)

type schedulerTestOptimizer struct{ rate float64 }

func (*schedulerTestOptimizer) Step()                        {}
func (*schedulerTestOptimizer) ZeroGrad()                    {}
func (s *schedulerTestOptimizer) SetLearningRate(lr float64) { s.rate = lr }

func TestSchedulerWholeHorizonWarmupRemainsFinite(t *testing.T) {
	o := &schedulerTestOptimizer{}
	s := NewScheduler(o, SchedulerWarmupCosine, 5, 5, 0.001)
	for i := 0; i < 9; i++ {
		s.Step()
		if math.IsNaN(o.rate) || math.IsInf(o.rate, 0) {
			t.Fatalf("step %d lr=%g", i, o.rate)
		}
	}
}
func TestSchedulerRejectsInvalidConfigurations(t *testing.T) {
	o := &schedulerTestOptimizer{}
	cases := []struct {
		warm, total int
		lr          float64
	}{
		{0, 0, 1}, {-1, 5, 1}, {6, 5, 1}, {0, 5, math.NaN()}, {0, 5, -1},
	}
	for _, c := range cases {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("accepted invalid config %#v", c)
				}
			}()
			NewScheduler(o, SchedulerLinear, c.warm, c.total, c.lr)
		}()
	}
	for _, w := range []int{-1, 0} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("accepted warmup=%d", w)
				}
			}()
			NewWarmupScheduler(o, 128, w, 0.001)
		}()
	}
}
func TestSchedulerLinearReachesZero(t *testing.T) {
	o := &schedulerTestOptimizer{}
	s := NewScheduler(o, SchedulerLinear, 0, 2, 1)
	s.Step()
	if o.rate != 0.5 {
		t.Fatalf("step1=%g", o.rate)
	}
	s.Step()
	if o.rate != 0 {
		t.Fatalf("step2=%g", o.rate)
	}
	s.Step()
	if o.rate != 0 {
		t.Fatalf("after end=%g", o.rate)
	}
}
