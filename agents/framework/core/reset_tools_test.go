package core

import (
	"context"
	"testing"
)

func TestResetPreservesRegisteredTools(t *testing.T) {
	a := &BaseAgent{}
	tool := NewFunctionTool("test", "", func(context.Context, map[string]any) (*ToolResult, error) {
		return &ToolResult{Success: true}, nil
	})
	a.Init([]Tool{tool})
	a.Ctx.AddMessage(Message{Content: "old"})
	a.Reset()
	if a.Ctx.Tools["test"] != tool || len(a.Ctx.Messages) != 0 {
		t.Fatal("reset lost tools or retained messages")
	}
}
