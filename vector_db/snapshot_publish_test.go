package main

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSaveSnapshotPublishesOnlyCompletedFile(t *testing.T) {
	store, err := NewPersistentStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	db := NewVectorDB(2, EuclideanDistance)
	if err := db.Insert("alpha", []float64{1, 2}, map[string]interface{}{"label": "ready"}); err != nil {
		t.Fatal(err)
	}
	store.seqNum = 4
	snapshotPath, err := store.SaveSnapshot(db)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(snapshotPath); err != nil {
		t.Fatal(err)
	}
	files, err := os.ReadDir(store.snapDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 1 || strings.HasPrefix(files[0].Name(), ".snapshot-") {
		t.Fatalf("snapshot publish left temporary files: %v", files)
	}
	restored := NewVectorDB(2, EuclideanDistance)
	sequence, err := (&PersistentStore{}).LoadSnapshot(restored, snapshotPath)
	if err != nil || sequence != 4 || restored.Count() != 1 {
		t.Fatalf("published snapshot is not readable: seq=%d count=%d err=%v",
			sequence, restored.Count(), err)
	}
}

func TestSaveSnapshotRejectsInvalidDataWithoutDamagingPreviousSnapshot(t *testing.T) {
	store, err := NewPersistentStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	db := NewVectorDB(2, EuclideanDistance)
	if err := db.Insert("good", []float64{1, 2}, nil); err != nil {
		t.Fatal(err)
	}
	existing, err := store.SaveSnapshot(db)
	if err != nil {
		t.Fatal(err)
	}
	previousBytes, err := os.ReadFile(existing)
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name    string
		invalid func()
		restore func()
	}{
		{
			name:    "nonfinite vector",
			invalid: func() { db.vectors["good"][0] = math.NaN() },
			restore: func() { db.vectors["good"][0] = 1 },
		},
		{
			name:    "empty ID",
			invalid: func() { db.vectors[""] = []float64{3, 4} },
			restore: func() { delete(db.vectors, "") },
		},
		{
			name:    "vector dimension mismatch",
			invalid: func() { db.vectors["good"] = []float64{3} },
			restore: func() { db.vectors["good"] = []float64{1, 2} },
		},
		{
			name: "metadata length not representable",
			invalid: func() {
				db.metadata["good"] = map[string]interface{}{"huge": strings.Repeat("x", 65536)}
			},
			restore: func() { delete(db.metadata, "good") },
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tc.invalid()
			_, err := store.SaveSnapshot(db)
			tc.restore()
			if err == nil {
				t.Fatal("invalid data was published")
			}
			currentBytes, err := os.ReadFile(existing)
			if err != nil || !bytes.Equal(previousBytes, currentBytes) {
				t.Fatalf("existing good snapshot changed after failed save: err=%v", err)
			}
			files, err := os.ReadDir(store.snapDir)
			if err != nil || len(files) != 1 {
				t.Fatalf("failed save left extra files: %v err=%v", files, err)
			}
		})
	}
}

func TestSaveSnapshotDirectoryCreationFailure(t *testing.T) {
	root := t.TempDir()
	store, err := NewPersistentStore(root)
	if err != nil {
		t.Fatal(err)
	}
	db := NewVectorDB(2, EuclideanDistance)
	if err := db.Insert("x", []float64{1, 1}, nil); err != nil {
		t.Fatal(err)
	}
	store.snapDir = filepath.Join(root, "missing", "snapshots")
	if _, err := store.SaveSnapshot(db); err == nil {
		t.Fatal("expected temporary snapshot creation failure")
	}
}
