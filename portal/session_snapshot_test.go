package main

import (
	"testing"
	"time"
)

func TestSessionSnapshotOwnership(t *testing.T) {
	now := time.Now()
	s := &TrainingSession{ID: "test", Metrics: []SessionMetric{{Step: 1}}, CompletedAt: &now}
	cp := s.snapshot()
	cp.Metrics[0].Step = 99
	*cp.CompletedAt = time.Time{}
	if s.Metrics[0].Step != 1 || s.CompletedAt.IsZero() {
		t.Fatal("snapshot aliases live session state")
	}
	if cp.ID != s.ID {
		t.Fatal("snapshot lost session ID")
	}
}
