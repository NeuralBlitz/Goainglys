package core

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestMockLLMCancellation(t *testing.T) {
	m := NewMockLLM()
	m.SetDelay(time.Hour)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := m.Generate(ctx, "hello")
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestMockResponseReset(t *testing.T) {
	m := NewMockLLM()
	m.SetDelay(0)
	m.AddResponse("p", "a", "b")
	m.Generate(context.Background(), "p")
	m.AddResponse("p", "c", "d")
	r, err := m.Generate(context.Background(), "p")
	if err != nil || r.Content != "c" {
		t.Fatal(r, err)
	}
}
