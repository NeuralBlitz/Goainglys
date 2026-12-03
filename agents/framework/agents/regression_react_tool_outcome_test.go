package agents

import "testing"

func TestAdjacentToolCallsPreserved(t *testing.T) {
	calls, ok := parseToolCalls("Action: first\nAction Input: a\nAction: second\nAction Input: b")
	if !ok || len(calls) != 2 || calls[0].Name != "first" || calls[1].Name != "second" {
		t.Fatal(calls, ok)
	}
}

func TestNoneDoesNotReusePreviousTool(t *testing.T) {
	calls, _ := parseToolCalls("Action: first\nAction Input: a\nAction: None\nAction Input: b")
	if len(calls) != 1 || calls[0].Args["input"] != "a" {
		t.Fatal(calls)
	}
}
