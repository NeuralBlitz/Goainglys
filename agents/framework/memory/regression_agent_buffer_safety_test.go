package memory

import (
	"sync"
	"testing"

	"agents/framework/core"
)

func TestConcurrentBufferedMemory(t *testing.T) {
	m := NewBufferedMemory(7)
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			m.Add(core.Message{Content: "test"})
			m.GetBufferedMessages()
		}()
	}
	wg.Wait()
	m.Flush()
	if m.Count() != 100 {
		t.Fatal(m.Count())
	}
}

func TestVectorSummaryCount(t *testing.T) {
	m := NewVectorMemory(10)
	m.Add(MemoryEntry{Content: "test"})
	if m.Summary() != "Vector memory with 1 entries" {
		t.Fatal(m.Summary())
	}
}
