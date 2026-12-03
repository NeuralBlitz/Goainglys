package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestFindLatestSnapshotSelectsHighestSequence(t *testing.T) {
	store := &PersistentStore{snapDir: t.TempDir()}
	files := []string{
		"snapshot_100_5.bin",
		"snapshot_200_10.bin",
		"snapshot_300_9.bin",
		"snapshot_400_10.bin",
		"snapshot_invalid.bin",
		"snapshot_300_abc.bin",
		"snapshot_-1_999.bin",
		".snapshot-incomplete.tmp",
	}
	for _, name := range files {
		if err := os.WriteFile(filepath.Join(store.snapDir, name), []byte("fixture"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	path, sequence, err := store.FindLatestSnapshot()
	if err != nil {
		t.Fatal(err)
	}
	if sequence != 10 || filepath.Base(path) != "snapshot_400_10.bin" {
		t.Fatalf("selected wrong snapshot: path=%q sequence=%d", path, sequence)
	}
}

func TestFindLatestSnapshotEmptyAndMissingDirectory(t *testing.T) {
	for _, path := range []string{
		t.TempDir(),
		filepath.Join(t.TempDir(), "does-not-exist"),
	} {
		store := &PersistentStore{snapDir: path}
		name, sequence, err := store.FindLatestSnapshot()
		if err != nil || name != "" || sequence != 0 {
			t.Fatalf("unexpected empty snapshot result: path=%q sequence=%d err=%v", name, sequence, err)
		}
	}
}

func TestFindLatestSnapshotIgnoresDirectories(t *testing.T) {
	store := &PersistentStore{snapDir: t.TempDir()}
	if err := os.Mkdir(filepath.Join(store.snapDir, "snapshot_999_999.bin"), 0700); err != nil {
		t.Fatal(err)
	}
	name, sequence, err := store.FindLatestSnapshot()
	if err != nil || name != "" || sequence != 0 {
		t.Fatalf("directory selected as snapshot: %q %d %v", name, sequence, err)
	}
}
