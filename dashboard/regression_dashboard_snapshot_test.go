package main

import (
	"math"
	"testing"
)

func TestDashboardSnapshotIndependent(t *testing.T) {
	c := NewMetricsCollector(5)
	c.AddMetric(TrainingMetrics{Loss: 2})
	data := c.GetDashboardData()
	data.Metrics[0].Loss = 99
	if c.GetDashboardData().CurrentLoss != 2 {
		t.Fatal("snapshot aliases collector")
	}
}

func TestDashboardRejectsNonFiniteMetrics(t *testing.T) {
	c := NewMetricsCollector(5)
	c.AddMetric(TrainingMetrics{Loss: math.NaN()})
	if len(c.GetMetrics()) != 0 {
		t.Fatal("accepted invalid sample")
	}
}
