package meta_learner

import (
	"testing"

	"self_improving_agents/core"
)

func TestFiveCycleHistoryDoesNotPanic(t *testing.T) {
	l := NewLearner()
	l.Update(make([]core.ImprovementCycle, 5))
}

func TestStrategyTiesDeterministic(t *testing.T) {
	l := NewLearner()
	l.state.EffectiveStrategies["z"] = 1
	l.state.EffectiveStrategies["a"] = 1
	l.updateCurrentFocus()
	if l.state.CurrentFocus != "a" {
		t.Fatal(l.state.CurrentFocus)
	}
}
