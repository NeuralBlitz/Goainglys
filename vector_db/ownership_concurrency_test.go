package main

import (
	"fmt"
	"math"
	"sync"
	"testing"
	"time"
)

func TestVectorDBOwnsInputAndOutputMemory(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	vector := []float64{2, 3}
	metadata := map[string]interface{}{
		"nested": map[string]interface{}{
			"tags": []interface{}{"original", float64(4)},
		},
		"numbers": []float64{1, 2},
	}
	if err := db.Insert("x", vector, metadata); err != nil {
		t.Fatal(err)
	}
	vector[0] = 999
	metadata["nested"].(map[string]interface{})["tags"].([]interface{})[0] = "modified"
	metadata["numbers"].([]float64)[0] = 999

	gotVector, gotMeta, err := db.Get("x")
	if err != nil {
		t.Fatal(err)
	}
	if gotVector[0] != 2 ||
		gotMeta["nested"].(map[string]interface{})["tags"].([]interface{})[0] != "original" ||
		gotMeta["numbers"].([]float64)[0] != 1 {
		t.Fatalf("caller mutated DB-owned state: %v, %#v", gotVector, gotMeta)
	}

	gotVector[0] = 888
	gotMeta["nested"].(map[string]interface{})["tags"].([]interface{})[0] = "returned"
	gotMeta["numbers"].([]float64)[1] = 888

	result, err := db.Search([]float64{2, 3}, 1)
	if err != nil || len(result) != 1 {
		t.Fatalf("Search returned %v, %v", result, err)
	}
	result[0].Vector[0] = 777
	result[0].Metadata["numbers"].([]float64)[0] = 777

	filtered, err := db.SearchWithFilter([]float64{2, 3}, 1,
		func(meta map[string]interface{}) bool {
			meta["numbers"].([]float64)[0] = 555
			return true
		})
	if err != nil || len(filtered) != 1 {
		t.Fatalf("SearchWithFilter returned %v, %v", filtered, err)
	}
	filtered[0].Vector[0] = 444
	filtered[0].Metadata["numbers"].([]float64)[0] = 444

	second, secondMeta, err := db.Get("x")
	if err != nil || second[0] != 2 ||
		secondMeta["nested"].(map[string]interface{})["tags"].([]interface{})[0] != "original" ||
		secondMeta["numbers"].([]float64)[0] != 1 ||
		secondMeta["numbers"].([]float64)[1] != 2 {
		t.Fatalf("output or callback modified DB state: %v, %#v, %v", second, secondMeta, err)
	}

	newVector := []float64{5, 6}
	newMeta := map[string]interface{}{"tag": []string{"updated"}}
	if err := db.Update("x", newVector, newMeta); err != nil {
		t.Fatal(err)
	}
	newVector[0] = 101
	newMeta["tag"].([]string)[0] = "mutated"
	finalVector, finalMeta, err := db.Get("x")
	if err != nil || finalVector[0] != 5 || finalMeta["tag"].([]string)[0] != "updated" {
		t.Fatalf("Update retained caller-owned input: %v, %#v, %v", finalVector, finalMeta, err)
	}
}

func TestVectorDBRejectsUnsafeMetadataAndNonfiniteVectors(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	pointer := 4
	cases := []struct {
		name string
		vec  []float64
		meta map[string]interface{}
	}{
		{"pointer metadata", []float64{1, 2}, map[string]interface{}{"value": &pointer}},
		{"non-string map keys", []float64{1, 2}, map[string]interface{}{"map": map[int]string{1: "x"}}},
		{"NaN vector", []float64{math.NaN(), 2}, nil},
		{"infinite vector", []float64{math.Inf(1), 2}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := db.Insert(tc.name, tc.vec, tc.meta); err == nil {
				t.Fatal("expected invalid input to be rejected")
			}
		})
	}
	cycle := map[string]interface{}{}
	cycle["self"] = cycle
	if err := db.Insert("cycle", []float64{1, 2}, cycle); err == nil {
		t.Fatal("cyclic metadata must not be accepted")
	}
	if count := db.Count(); count != 0 {
		t.Fatalf("rejected inserts changed DB size: %d", count)
	}
}

func TestVectorDBFilterCallbackRunsOutsideDatabaseLock(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	if err := db.Insert("a", []float64{1, 2}, nil); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		_, err := db.SearchWithFilter([]float64{1, 2}, 1, func(map[string]interface{}) bool {
			if db.Count() != 1 {
				return false
			}
			return db.Insert("b", []float64{3, 4}, nil) == nil
		})
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil || db.Count() != 2 {
			t.Fatalf("filter callback failed: %v, count=%d", err, db.Count())
		}
	case <-time.After(3 * time.Second):
		t.Fatal("SearchWithFilter deadlocked while invoking filter callback")
	}
}

func TestVectorDBConcurrentCRUDAndSearch(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	var wg sync.WaitGroup
	for worker := 0; worker < 5; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 25; i++ {
				id := fmt.Sprintf("worker-%d-item-%d", worker, i)
				if err := db.Insert(id, []float64{float64(worker), float64(i)},
					map[string]interface{}{"worker": worker, "tags": []string{"a", "b"}}); err != nil {
					t.Errorf("insert: %v", err)
					return
				}
				_, _ = db.Search([]float64{1, 1}, 4)
				_, _ = db.SearchWithFilter([]float64{1, 1}, 3,
					func(meta map[string]interface{}) bool { return meta != nil })
				_, _, _ = db.Get(id)
				_ = db.Count()
				if err := db.Update(id, []float64{float64(worker + 1), float64(i)}, nil); err != nil {
					t.Errorf("update: %v", err)
					return
				}
				if err := db.Delete(id); err != nil {
					t.Errorf("delete: %v", err)
					return
				}
			}
		}(worker)
	}
	wg.Wait()
	if got := db.Count(); got != 0 {
		t.Fatalf("expected no remaining vectors, found %d", got)
	}
}

func TestVectorDBConcurrentSnapshotsAndWrites(t *testing.T) {
	dir := t.TempDir()
	db, err := NewPersistentVectorDB(2, EuclideanDistance, dir)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 16; i++ {
			if err := db.Insert(fmt.Sprintf("v-%d", i), []float64{float64(i), 1}, nil); err != nil {
				t.Errorf("insert: %v", err)
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 3; i++ {
			if _, err := db.Snapshot(); err != nil {
				t.Errorf("snapshot: %v", err)
				return
			}
		}
	}()
	wg.Wait()
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	reopened, err := NewPersistentVectorDB(2, EuclideanDistance, dir)
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()
	if count := reopened.Count(); count != 16 {
		t.Fatalf("recovered vector count = %d, want 16", count)
	}
}
