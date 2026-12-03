package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func walTestHeader(op byte, idLen uint32, id string) *bytes.Buffer {
	b := &bytes.Buffer{}
	b.WriteByte(op)
	_ = binary.Write(b, binary.LittleEndian, uint64(1))
	_ = binary.Write(b, binary.LittleEndian, idLen)
	b.WriteString(id)
	return b
}

func TestReadWALRejectsOversizedLengthFields(t *testing.T) {
	t.Run("oversized ID", func(t *testing.T) {
		b := walTestHeader(opInsert, uint32(maxWALIDBytes+1), "")
		if _, err := readWALEntry(bufio.NewReader(b)); err == nil {
			t.Fatal("oversized ID length must fail before allocation")
		}
	})
	t.Run("oversized vector dimension", func(t *testing.T) {
		b := walTestHeader(opInsert, 1, "x")
		_ = binary.Write(b, binary.LittleEndian, uint32(maxWALVectorElements+1))
		if _, err := readWALEntry(bufio.NewReader(b)); err == nil {
			t.Fatal("oversized vector dimension must fail before allocation")
		}
	})
	t.Run("oversized metadata", func(t *testing.T) {
		b := walTestHeader(opInsert, 1, "x")
		_ = binary.Write(b, binary.LittleEndian, uint32(0)) // empty vector
		_ = binary.Write(b, binary.LittleEndian, uint32(maxWALMetadataBytes+1))
		if _, err := readWALEntry(bufio.NewReader(b)); err == nil {
			t.Fatal("oversized metadata length must fail before allocation")
		}
	})
}

func TestReadWALRejectsInvalidRecordPayloads(t *testing.T) {
	t.Run("unknown operation", func(t *testing.T) {
		if _, err := readWALEntry(bufio.NewReader(bytes.NewReader([]byte{255}))); err == nil {
			t.Fatal("unknown operation should be rejected")
		}
	})
	t.Run("malformed metadata", func(t *testing.T) {
		b := walTestHeader(opInsert, 1, "x")
		_ = binary.Write(b, binary.LittleEndian, uint32(0))
		_ = binary.Write(b, binary.LittleEndian, uint32(3))
		b.Write([]byte{0, 2, 'a'}) // declares two key bytes but has only one
		if _, err := readWALEntry(bufio.NewReader(b)); err == nil {
			t.Fatal("malformed metadata should be rejected")
		}
	})
	t.Run("nonfinite vector", func(t *testing.T) {
		b := walTestHeader(opInsert, 1, "x")
		_ = binary.Write(b, binary.LittleEndian, uint32(1))
		_ = binary.Write(b, binary.LittleEndian, math.Inf(1))
		_ = binary.Write(b, binary.LittleEndian, uint32(0))
		if _, err := readWALEntry(bufio.NewReader(b)); err == nil {
			t.Fatal("nonfinite vector must be rejected")
		}
	})
	t.Run("truncated record", func(t *testing.T) {
		b := walTestHeader(opInsert, 1, "x")
		_ = binary.Write(b, binary.LittleEndian, uint32(1))
		// No vector payload follows.
		if _, err := readWALEntry(bufio.NewReader(b)); err == nil {
			t.Fatal("truncated record should fail")
		}
	})
}

func TestWALInvalidWritesDoNotReachWriter(t *testing.T) {
	cases := []struct {
		name string
		id   string
		vec  []float64
		meta map[string]interface{}
	}{
		{"overlong ID", strings.Repeat("x", maxWALIDBytes+1), []float64{1}, nil},
		{"overlong metadata value", "x", []float64{1}, map[string]interface{}{"value": strings.Repeat("a", 65536)}},
		{"NaN vector", "x", []float64{math.NaN()}, nil},
		{"infinite vector", "x", []float64{math.Inf(-1)}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var dst bytes.Buffer
			writer := bufio.NewWriter(&dst)
			store := &PersistentStore{walWriter: writer}
			if err := store.WALAppendInsert(tc.id, tc.vec, tc.meta); err == nil {
				t.Fatal("expected invalid WAL append to fail")
			}
			if writer.Buffered() != 0 || dst.Len() != 0 || store.seqNum != 0 {
				t.Fatal("invalid write modified writer or sequence")
			}
		})
	}
}

func TestBoundedWALRoundTripPreservesRecords(t *testing.T) {
	var dst bytes.Buffer
	store := &PersistentStore{walWriter: bufio.NewWriter(&dst)}
	if err := store.WALAppendInsert("alpha", []float64{1.5, -2.25}, map[string]interface{}{"tag": "demo"}); err != nil {
		t.Fatal(err)
	}
	if err := store.WALAppendDelete("alpha"); err != nil {
		t.Fatal(err)
	}
	reader := bufio.NewReader(bytes.NewReader(dst.Bytes()))
	first, err := readWALEntry(reader)
	if err != nil || first.ID != "alpha" || first.Op != opInsert || first.SeqNum != 1 ||
		len(first.Vector) != 2 || first.Vector[1] != -2.25 || first.Metadata["tag"] != "demo" {
		t.Fatalf("bad insert round trip: %#v, err: %v", first, err)
	}
	second, err := readWALEntry(reader)
	if err != nil || second.Op != opDelete || second.ID != "alpha" || second.SeqNum != 2 {
		t.Fatalf("bad delete round trip: %#v, err: %v", second, err)
	}
}
