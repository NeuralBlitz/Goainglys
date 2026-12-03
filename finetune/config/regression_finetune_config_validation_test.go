package config

import (
	"math"
	"testing"
)

func TestDefaultConfigValid(t *testing.T) {
	if err := DefaultConfig().Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestInvalidTrainingConfig(t *testing.T) {
	c := DefaultConfig()
	c.Training.LearningRate = math.NaN()
	if c.Validate() == nil {
		t.Fatal("accepted NaN")
	}
	c = DefaultConfig()
	c.Model.NumHeads = 7
	if c.Validate() == nil {
		t.Fatal("accepted indivisible head dimension")
	}
}
