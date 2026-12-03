package mcp

import (
	"context"
	"testing"
)

func TestDiscoveryPreservesToolSchema(t *testing.T) {
	s := NewMCPServer("test", "1")
	handler := func(context.Context, map[string]any) (*ToolCallResult, error) {
		return &ToolCallResult{}, nil
	}
	schema := map[string]any{"type": "object"}
	s.RegisterTool("z", "last", nil, handler)
	s.RegisterTool("a", "first", schema, handler)
	schema["type"] = "string"
	tools, err := s.ListTools(context.Background())
	if err != nil || len(tools) != 2 || tools[0].Name != "a" || tools[0].Description != "first" || tools[0].InputSchema["type"] != "object" {
		t.Fatal(tools, err)
	}
	tools[0].InputSchema["type"] = "number"
	again, _ := s.ListTools(context.Background())
	if again[0].InputSchema["type"] != "object" {
		t.Fatal("schema aliases internal state")
	}
}
