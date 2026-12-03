package main

import (
	"fmt"
	"sync"
	"testing"
)

func assertHNSWNoDanglingNeighbors(t *testing.T, index *HNSWIndex) {
	t.Helper()
	index.lock.RLock()
	defer index.lock.RUnlock()
	for id, node := range index.nodes {
		if node.ID != id {
			t.Fatalf("node map key %q contains node %q", id, node.ID)
		}
		for layer, neighbors := range node.Neighbors {
			for _, neighbor := range neighbors {
				if index.nodes[neighbor.ID] != neighbor {
					t.Fatalf("node %q layer %d has stale neighbor %q", id, layer, neighbor.ID)
				}
			}
		}
	}
}

func TestHNSWFirstNodeIsRegisteredAndDeletable(t *testing.T) {
	index := NewHNSWIndex(2, EuclideanDistance)
	index.Add("first", []float64{1, 0})
	if len(index.nodes) != 1 || index.nodes["first"] == nil {
		t.Fatalf("first node not registered: %#v", index.nodes)
	}
	results, err := index.Search([]float64{1, 0}, 1, EuclideanDistance)
	if err != nil || len(results) != 1 || results[0].ID != "first" {
		t.Fatalf("initial search = %v, err = %v", results, err)
	}
	index.Delete("first")
	if len(index.nodes) != 0 || index.enterNode != nil {
		t.Fatalf("deleting last node left index nonempty")
	}
	results, err = index.Search([]float64{1, 0}, 1, EuclideanDistance)
	if err != nil || len(results) != 0 {
		t.Fatalf("deleted node remains searchable: %v, err = %v", results, err)
	}
	index.Add("replacement", []float64{0, 1})
	if len(index.nodes) != 1 || index.nodes["replacement"] == nil {
		t.Fatal("index did not recover after removing entry node")
	}
}

func TestHNSWDeleteEntryAndReplaceExistingID(t *testing.T) {
	index := NewHNSWIndex(2, EuclideanDistance)
	index.Add("a", []float64{0, 0})
	index.Add("b", []float64{1, 0})
	index.Add("c", []float64{2, 0})
	index.Delete("a")
	if index.enterNode == nil || len(index.nodes) != 2 {
		t.Fatal("deleting entry node left an invalid graph")
	}
	assertHNSWNoDanglingNeighbors(t, index)

	index.Add("b", []float64{9, 9})
	if len(index.nodes) != 2 || index.nodes["b"] == nil {
		t.Fatalf("duplicate Add must replace rather than grow: %d nodes", len(index.nodes))
	}
	assertHNSWNoDanglingNeighbors(t, index)
	index.Update("b", []float64{4, 3})
	if len(index.nodes) != 2 || index.nodes["b"] == nil || index.nodes["b"].Vector[0] != 4 {
		t.Fatal("Update failed to replace existing node")
	}
	assertHNSWNoDanglingNeighbors(t, index)
}

func TestHNSWSearchValidatesQueryAndK(t *testing.T) {
	index := NewHNSWIndex(2, CosineSimilarity)
	index.Add("a", []float64{1, 0})
	if _, err := index.Search([]float64{1}, 1, CosineSimilarity); err == nil {
		t.Fatal("dimension mismatch should return an error")
	}
	if _, err := index.Search([]float64{1, 0}, -1, CosineSimilarity); err == nil {
		t.Fatal("negative k should return an error")
	}
	results, err := index.Search([]float64{1, 0}, 0, CosineSimilarity)
	if err != nil || len(results) != 0 {
		t.Fatalf("zero k should return no results: %v, %v", results, err)
	}
}

func TestHNSWConcurrentUpdatesAndSearches(t *testing.T) {
	index := NewHNSWIndex(2, EuclideanDistance)
	for i := 0; i < 12; i++ {
		index.Add(fmt.Sprintf("v%d", i), []float64{float64(i), 1})
	}
	var wg sync.WaitGroup
	for worker := 0; worker < 4; worker++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 25; i++ {
				index.Update(fmt.Sprintf("v%d", id), []float64{float64(i), float64(id)})
			}
		}(worker)
	}
	for worker := 0; worker < 4; worker++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 25; i++ {
				_, _ = index.Search([]float64{1, 1}, 3, EuclideanDistance)
			}
		}()
	}
	wg.Wait()
	if len(index.nodes) != 12 {
		t.Fatalf("concurrent updates changed node count: %d", len(index.nodes))
	}
	assertHNSWNoDanglingNeighbors(t, index)
}
