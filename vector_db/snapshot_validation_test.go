package main

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type snapshotTestRecord struct {
	id       string
	vector   []float64
	metadata []byte
}

func buildSnapshotTestBytes(t *testing.T, dim, metric, version uint32, seq uint64, records []snapshotTestRecord) []byte {
	t.Helper()
	var b bytes.Buffer
	must := func(err error) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if _, err := b.WriteString("VDBS"); err != nil {
		t.Fatal(err)
	}
	for _, value := range []uint32{version, dim, metric} {
		must(binary.Write(&b, binary.LittleEndian, value))
	}
	must(binary.Write(&b, binary.LittleEndian, seq))
	must(binary.Write(&b, binary.LittleEndian, uint32(len(records))))
	for _, record := range records {
		must(binary.Write(&b, binary.LittleEndian, uint32(len(record.id))))
		if _, err := b.WriteString(record.id); err != nil {
			t.Fatal(err)
		}
		for _, value := range record.vector {
			must(binary.Write(&b, binary.LittleEndian, value))
		}
		must(binary.Write(&b, binary.LittleEndian, uint32(len(record.metadata))))
		if _, err := b.Write(record.metadata); err != nil {
			t.Fatal(err)
		}
	}
	return b.Bytes()
}

func TestLoadSnapshotValidatesWithoutPublishingPartialRecords(t *testing.T) {
	valid := buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 1, 5, []snapshotTestRecord{
		{id: "alpha", vector: []float64{1, 2}, metadata: serializeMetadata(map[string]interface{}{"tag": "ok"})},
		{id: "beta", vector: []float64{3, 4}},
	})
	const fixedHeader = 4 + 4 + 4 + 4 + 8 + 4
	cases := []struct {
		name string
		data []byte
	}{
		{"empty", nil},
		{"truncated magic", valid[:2]},
		{"truncated header", valid[:fixedHeader-1]},
		{"truncated ID length", valid[:fixedHeader+2]},
		{"truncated vector", valid[:fixedHeader+4+len("alpha")+3]},
		{"truncated final record", valid[:len(valid)-1]},
		{"bad magic", append([]byte("FAIL"), valid[4:]...)},
		{"duplicate ID", buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 1, 5,
			[]snapshotTestRecord{{id: "a", vector: []float64{1, 2}}, {id: "a", vector: []float64{3, 4}}})},
		{"wrong version", buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 3, 5,
			[]snapshotTestRecord{{id: "a", vector: []float64{1, 2}}})},
		{"wrong dimension", buildSnapshotTestBytes(t, 3, uint32(EuclideanDistance), 1, 5, nil)},
		{"wrong metric", buildSnapshotTestBytes(t, 2, uint32(DotProduct), 1, 5, nil)},
		{"nonfinite vector", buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 1, 5,
			[]snapshotTestRecord{{id: "a", vector: []float64{1, math.NaN()}}})},
		{"bad metadata frame", buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 1, 5,
			[]snapshotTestRecord{{id: "a", vector: []float64{1, 2}, metadata: []byte{0, 2, 'x'}}})},
		{"trailing garbage", append(append([]byte(nil), valid...), 99)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "broken.bin")
			if err := os.WriteFile(path, tc.data, 0600); err != nil {
				t.Fatal(err)
			}
			db := NewVectorDB(2, EuclideanDistance)
			if err := db.Insert("prior", []float64{9, 10}, nil); err != nil {
				t.Fatal(err)
			}
			store := &PersistentStore{seqNum: 123}
			if _, err := store.LoadSnapshot(db, path); err == nil {
				t.Fatal("invalid snapshot unexpectedly loaded")
			}
			if len(db.vectors) != 1 || db.vectors["prior"][0] != 9 ||
				db.index.enterNode == nil || store.seqNum != 123 {
				t.Fatalf("failed load modified database: size=%d seq=%d", len(db.vectors), store.seqNum)
			}
		})
	}
}

func TestLoadSnapshotRejectsOversizedFields(t *testing.T) {
	t.Run("ID size", func(t *testing.T) {
		data := buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 1, 5, nil)
		binary.LittleEndian.PutUint32(data[24:28], 1)
		data = append(data, make([]byte, 4)...)
		binary.LittleEndian.PutUint32(data[len(data)-4:], uint32(maxWALIDBytes+1))
		store := &PersistentStore{}
		path := filepath.Join(t.TempDir(), "big-id.bin")
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := store.LoadSnapshot(NewVectorDB(2, EuclideanDistance), path); err == nil {
			t.Fatal("oversized ID length accepted")
		}
	})
	t.Run("metadata size", func(t *testing.T) {
		data := buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 1, 5,
			[]snapshotTestRecord{{id: "a", vector: []float64{1, 2}}})
		binary.LittleEndian.PutUint32(data[len(data)-4:], uint32(maxWALMetadataBytes+1))
		path := filepath.Join(t.TempDir(), "big-meta.bin")
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err := (&PersistentStore{}).LoadSnapshot(NewVectorDB(2, EuclideanDistance), path); err == nil {
			t.Fatal("oversized metadata accepted")
		}
	})
}

func TestLoadSnapshotValidRoundTrip(t *testing.T) {
	dir := t.TempDir()
	store, err := NewPersistentStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	db := NewVectorDB(2, EuclideanDistance)
	if err := db.Insert("alpha", []float64{1, 2}, map[string]interface{}{"label": "hello"}); err != nil {
		t.Fatal(err)
	}
	if err := db.Insert("beta", []float64{3, 4}, nil); err != nil {
		t.Fatal(err)
	}
	store.seqNum = 7
	path, err := store.SaveSnapshot(db)
	if err != nil {
		t.Fatal(err)
	}
	restored := NewVectorDB(2, EuclideanDistance)
	if err := restored.Insert("stale", []float64{9, 9}, nil); err != nil {
		t.Fatal(err)
	}
	readStore := &PersistentStore{}
	seq, err := readStore.LoadSnapshot(restored, path)
	if err != nil {
		t.Fatal(err)
	}
	if seq != 7 || readStore.seqNum != 7 || restored.Count() != 2 {
		t.Fatalf("unexpected restored state: seq=%d count=%d", seq, restored.Count())
	}
	if _, _, err := restored.Get("stale"); err == nil {
		t.Fatal("successful load kept old records")
	}
	alpha, meta, err := restored.Get("alpha")
	if err != nil || alpha[0] != 1 || meta["label"] != "hello" {
		t.Fatalf("bad restored value: %v %v %v", alpha, meta, err)
	}
}

func TestLoadSnapshotFilenameHeaderSequenceDisagreement(t *testing.T) {
	dir := t.TempDir()
	store, err := NewPersistentStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	// Filename sequence 9, payload sequence 12: recovery must reject rather
	// than replay WAL from a false point in history.
	data := buildSnapshotTestBytes(t, 2, uint32(EuclideanDistance), 1, 12, nil)
	path := filepath.Join(store.snapDir, "snapshot_1000_9.bin")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := Recover(NewVectorDB(2, EuclideanDistance), store); err == nil ||
		!strings.Contains(err.Error(), "differs from header") {
		t.Fatalf("expected mismatched sequence rejection; got %v", err)
	}
}

func TestLoadSnapshotEnforcesFileSizeLimit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "oversized.bin")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(maxSnapshotFileBytes + 1); err != nil {
		f.Close()
		t.Skipf("sparse file truncation unsupported: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := (&PersistentStore{}).LoadSnapshot(NewVectorDB(2, EuclideanDistance), path); err == nil {
		t.Fatal("oversized snapshot accepted")
	}
}
