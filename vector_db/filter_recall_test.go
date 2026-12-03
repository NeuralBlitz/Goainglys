package main

import (
	"fmt"
	"math"
	"testing"
)

func TestSearchWithFilterFindsMatchesOutsideUnfilteredTopK(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	for i := 0; i < 30; i++ {
		err := db.Insert(fmt.Sprintf("near-%02d", i), []float64{float64(i), 0},
			map[string]interface{}{"category": "irrelevant"})
		if err != nil {
			t.Fatal(err)
		}
	}
	if err := db.Insert("distant-match", []float64{100, 0},
		map[string]interface{}{"category": "wanted"}); err != nil {
		t.Fatal(err)
	}

	results, err := db.SearchWithFilter([]float64{0, 0}, 1, func(meta map[string]interface{}) bool {
		return meta["category"] == "wanted"
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 1 || results[0].ID != "distant-match" {
		t.Fatalf("selective filter lost the eligible vector: %#v", results)
	}
}

func TestSearchWithFilterOrdersEligibleVectorsByDistance(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	for _, tc := range []struct {
		id string
		x  float64
	}{
		{"far", 8},
		{"near-b", 2},
		{"near-a", -2},
		{"closest", 1},
	} {
		if err := db.Insert(tc.id, []float64{tc.x, 0}, map[string]interface{}{"keep": true}); err != nil {
			t.Fatal(err)
		}
	}
	got, err := db.SearchWithFilter([]float64{0, 0}, 3, func(meta map[string]interface{}) bool {
		return meta["keep"] == true
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"closest", "near-a", "near-b"}
	if len(got) != len(want) {
		t.Fatalf("got %d results; want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].ID != want[i] {
			t.Errorf("rank %d: got %s, want %s", i, got[i].ID, want[i])
		}
	}
}

func TestSearchWithFilterNilPredicateIncludesMissingMetadata(t *testing.T) {
	db := NewVectorDB(2, DotProduct)
	if err := db.Insert("no-meta", []float64{3, 0}, nil); err != nil {
		t.Fatal(err)
	}
	if err := db.Insert("with-meta", []float64{1, 0}, map[string]interface{}{"tag": "x"}); err != nil {
		t.Fatal(err)
	}
	got, err := db.SearchWithFilter([]float64{1, 0}, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].ID != "no-meta" || got[1].ID != "with-meta" {
		t.Fatalf("nil predicate should include all vectors, ranked by score: %#v", got)
	}
	if got[0].Metadata != nil || got[1].Metadata["tag"] != "x" {
		t.Fatalf("metadata not preserved: %#v", got)
	}
}

func TestSearchWithFilterRejectsInvalidQueries(t *testing.T) {
	db := NewVectorDB(2, CosineSimilarity)
	if _, err := db.SearchWithFilter([]float64{1}, 1, nil); err == nil {
		t.Fatal("expected query dimension error")
	}
	if _, err := db.SearchWithFilter([]float64{1, 0}, -1, nil); err == nil {
		t.Fatal("expected negative k error")
	}
	if _, err := db.SearchWithFilter([]float64{math.NaN(), 0}, 1, nil); err == nil {
		t.Fatal("expected nonfinite query error")
	}
	if _, err := db.SearchWithFilter([]float64{math.Inf(1), 0}, 1, nil); err == nil {
		t.Fatal("expected infinite query error")
	}
	items, err := db.SearchWithFilter([]float64{1, 0}, 0, nil)
	if err != nil || len(items) != 0 {
		t.Fatalf("k=0 should return zero results: items=%v err=%v", items, err)
	}
}

func TestSearchWithFilterEmptyResult(t *testing.T) {
	db := NewVectorDB(2, CosineSimilarity)
	if err := db.Insert("x", []float64{1, 0}, nil); err != nil {
		t.Fatal(err)
	}
	got, err := db.SearchWithFilter([]float64{1, 0}, 10, func(map[string]interface{}) bool {
		return false
	})
	if err != nil || len(got) != 0 {
		t.Fatalf("no matches expected: got=%v err=%v", got, err)
	}
}
