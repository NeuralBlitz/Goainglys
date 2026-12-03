package main

import "testing"

func TestWALFailureLeavesInMemoryUnchanged(t *testing.T) {
	t.Run("insert", func(t *testing.T) {
		db := NewVectorDB(2, EuclideanDistance)
		db.store = &PersistentStore{} // WAL intentionally unopened.
		if err := db.Insert("new", []float64{2, 3}, map[string]interface{}{"tag": "x"}); err == nil {
			t.Fatal("expected WAL append failure")
		}
		if db.Count() != 0 || db.index.enterNode != nil {
			t.Fatal("failed insert mutated memory or index")
		}
	})

	t.Run("update", func(t *testing.T) {
		db := NewVectorDB(2, EuclideanDistance)
		if err := db.Insert("keep", []float64{1, 2}, map[string]interface{}{"tag": "original"}); err != nil {
			t.Fatal(err)
		}
		db.store = &PersistentStore{} // WAL intentionally unopened.
		if err := db.Update("keep", []float64{9, 9}, map[string]interface{}{"tag": "new"}); err == nil {
			t.Fatal("expected WAL append failure")
		}
		vec, meta, err := db.Get("keep")
		if err != nil || vec[0] != 1 || vec[1] != 2 || meta["tag"] != "original" {
			t.Fatalf("failed update mutated value: %v %v %v", vec, meta, err)
		}
		if db.index.enterNode == nil || db.index.enterNode.Vector[0] != 1 {
			t.Fatal("failed update mutated index")
		}
	})

	t.Run("delete", func(t *testing.T) {
		db := NewVectorDB(2, EuclideanDistance)
		if err := db.Insert("keep", []float64{1, 2}, nil); err != nil {
			t.Fatal(err)
		}
		db.store = &PersistentStore{} // WAL intentionally unopened.
		if err := db.Delete("keep"); err == nil {
			t.Fatal("expected WAL append failure")
		}
		if _, _, err := db.Get("keep"); err != nil || db.Count() != 1 || db.index.enterNode == nil {
			t.Fatalf("failed delete removed record: count=%d err=%v", db.Count(), err)
		}
	})
}

func TestWALAppendFailureDoesNotAdvanceSequence(t *testing.T) {
	store := &PersistentStore{seqNum: 42} // WAL intentionally unopened.
	if err := store.WALAppendInsert("a", []float64{1}, nil); err == nil {
		t.Fatal("expected append insert failure")
	}
	if err := store.WALAppendUpdate("a", []float64{2}, nil); err == nil {
		t.Fatal("expected append update failure")
	}
	if err := store.WALAppendDelete("a"); err == nil {
		t.Fatal("expected append delete failure")
	}
	if store.seqNum != 42 {
		t.Fatalf("failed WAL writes advanced sequence to %d", store.seqNum)
	}
}

func TestBulkInsertRejectsBadDimensionsBeforeAnyMutation(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	items := []VectorItem{
		{ID: "first", Vector: []float64{1, 2}},
		{ID: "invalid", Vector: []float64{3}},
	}
	if err := db.BulkInsert(items); err == nil {
		t.Fatal("expected dimension error")
	}
	if db.Count() != 0 || db.index.enterNode != nil {
		t.Fatal("invalid bulk payload caused partial insertion")
	}
}

func TestInsertWithoutMetadataClearsOldMetadata(t *testing.T) {
	db := NewVectorDB(2, EuclideanDistance)
	if err := db.Insert("a", []float64{1, 2}, map[string]interface{}{"old": true}); err != nil {
		t.Fatal(err)
	}
	if err := db.Insert("a", []float64{2, 3}, nil); err != nil {
		t.Fatal(err)
	}
	_, meta, err := db.Get("a")
	if err != nil || meta != nil {
		t.Fatalf("metadata not cleared after replacement: %v err=%v", meta, err)
	}
}
