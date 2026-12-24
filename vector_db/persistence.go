package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	opInsert byte = 1
	opUpdate byte = 2
	opDelete byte = 3

	// These limits bound memory usage when replaying untrusted or corrupt WAL
	// length fields. They are also enforced before appending new records.
	maxWALIDBytes        = 1 << 20
	maxWALVectorElements = 1 << 20
	maxWALMetadataBytes  = 16 << 20
)

// PersistentStore manages WAL and snapshots for VectorDB
type PersistentStore struct {
	dir       string
	walPath   string
	snapDir   string
	walFile   *os.File
	walWriter *bufio.Writer
	mu        sync.Mutex
	seqNum    uint64
}

// NewPersistentStore creates a store backed by the given directory
func NewPersistentStore(dir string) (*PersistentStore, error) {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, fmt.Errorf("create store dir: %w", err)
	}
	snapDir := filepath.Join(dir, "snapshots")
	if err := os.MkdirAll(snapDir, 0755); err != nil {
		return nil, fmt.Errorf("create snapshots dir: %w", err)
	}
	return &PersistentStore{
		dir:     dir,
		walPath: filepath.Join(dir, "vectors.wal"),
		snapDir: snapDir,
	}, nil
}

// OpenWAL opens the WAL file for appending
func (ps *PersistentStore) OpenWAL() error {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	f, err := os.OpenFile(ps.walPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644)
	if err != nil {
		return fmt.Errorf("open WAL: %w", err)
	}
	ps.walFile = f
	ps.walWriter = bufio.NewWriterSize(f, 64*1024)
	return nil
}

// CloseWAL flushes and closes the WAL file
func (ps *PersistentStore) CloseWAL() error {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	if ps.walWriter != nil {
		if err := ps.walWriter.Flush(); err != nil {
			return err
		}
	}
	if ps.walFile != nil {
		return ps.walFile.Close()
	}
	return nil
}

// WALAppendInsert records an insert operation
func (ps *PersistentStore) WALAppendInsert(id string, vector []float64, metadata map[string]interface{}) error {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	seq := ps.seqNum + 1
	if err := ps.writeWALEntry(opInsert, seq, id, vector, metadata); err != nil {
		return err
	}
	ps.seqNum = seq
	return nil
}

// WALAppendUpdate records an update operation
func (ps *PersistentStore) WALAppendUpdate(id string, vector []float64, metadata map[string]interface{}) error {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	seq := ps.seqNum + 1
	if err := ps.writeWALEntry(opUpdate, seq, id, vector, metadata); err != nil {
		return err
	}
	ps.seqNum = seq
	return nil
}

// WALAppendDelete records a delete operation
func (ps *PersistentStore) WALAppendDelete(id string) error {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	seq := ps.seqNum + 1
	if err := ps.writeWALEntry(opDelete, seq, id, nil, nil); err != nil {
		return err
	}
	ps.seqNum = seq
	return nil
}

// writeWALEntry writes a single WAL entry.
// Format:
// [1 byte op] [8 byte seqNum] [4 byte idLen] [id bytes]
// For insert/update:
//
//	[4 byte dim] [8*dim float64] [4 byte metaJSONLen] [metaJSON bytes]
//
// For delete: nothing more
// validateWALMetadata rejects lengths that the on-disk uint16 key/value
// encoding cannot represent, rather than silently truncating them.
func validateWALMetadata(meta map[string]interface{}) error {
	total := 0
	for key, value := range meta {
		valueText := fmt.Sprintf("%v", value)
		if len(key) > 65535 || len(valueText) > 65535 {
			return fmt.Errorf("WAL metadata key or value exceeds uint16 encoding")
		}
		recordSize := 4 + len(key) + len(valueText)
		if recordSize > maxWALMetadataBytes-total {
			return fmt.Errorf("WAL metadata exceeds %d bytes", maxWALMetadataBytes)
		}
		total += recordSize
	}
	return nil
}

// writeWALEntry writes one length-bounded WAL entry in the legacy on-disk
// format. NOTE: flush does not guarantee crash durability or atomic writes.
func (ps *PersistentStore) writeWALEntry(op byte, seq uint64, id string, vector []float64, meta map[string]interface{}) error {
	if op != opInsert && op != opUpdate && op != opDelete {
		return fmt.Errorf("unknown WAL operation: %d", op)
	}
	if len(id) > maxWALIDBytes {
		return fmt.Errorf("WAL ID exceeds %d bytes", maxWALIDBytes)
	}

	var metaBytes []byte
	if op == opInsert || op == opUpdate {
		if len(vector) > maxWALVectorElements {
			return fmt.Errorf("WAL vector exceeds %d elements", maxWALVectorElements)
		}
		for _, value := range vector {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return fmt.Errorf("WAL vector contains nonfinite element")
			}
		}
		if err := validateWALMetadata(meta); err != nil {
			return err
		}
		metaBytes = serializeMetadata(meta)
	}
	w := ps.walWriter
	if w == nil {
		return fmt.Errorf("WAL not open")
	}

	if err := w.WriteByte(op); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, seq); err != nil {
		return err
	}
	idBytes := []byte(id)
	if err := binary.Write(w, binary.LittleEndian, uint32(len(idBytes))); err != nil {
		return err
	}
	if _, err := w.Write(idBytes); err != nil {
		return err
	}

	if op == opInsert || op == opUpdate {
		if err := binary.Write(w, binary.LittleEndian, uint32(len(vector))); err != nil {
			return err
		}
		for _, value := range vector {
			if err := binary.Write(w, binary.LittleEndian, value); err != nil {
				return err
			}
		}
		if err := binary.Write(w, binary.LittleEndian, uint32(len(metaBytes))); err != nil {
			return err
		}
		if _, err := w.Write(metaBytes); err != nil {
			return err
		}
	}
	return w.Flush()
}

// ReadWAL replays all WAL entries after the given sequence number
func (ps *PersistentStore) ReadWAL(afterSeq uint64) ([]WALEntry, error) {
	f, err := os.Open(ps.walPath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	defer f.Close()

	var entries []WALEntry
	r := bufio.NewReaderSize(f, 64*1024)
	var previous uint64
	for {
		entry, err := readWALEntry(r)
		if err == io.EOF {
			break
		}
		if err != nil {
			return entries, fmt.Errorf("read WAL entry: %w", err)
		}
		if entry.SeqNum == 0 || (previous != 0 && entry.SeqNum <= previous) {
			return nil, fmt.Errorf("WAL sequence numbers must increase strictly: previous=%d current=%d", previous, entry.SeqNum)
		}
		previous = entry.SeqNum
		if entry.SeqNum > afterSeq {
			entries = append(entries, entry)
		}
	}
	return entries, nil
}

// WALEntry represents a single WAL record
type WALEntry struct {
	Op       byte
	SeqNum   uint64
	ID       string
	Vector   []float64
	Metadata map[string]interface{}
}

// validWALMetadataEncoding rejects partial key/value frames. The metadata
// decoder is otherwise permissive and would silently discard corrupt tails.
func validWALMetadataEncoding(data []byte) bool {
	for offset := 0; offset < len(data); {
		if len(data)-offset < 2 {
			return false
		}
		keyLen := int(binary.BigEndian.Uint16(data[offset : offset+2]))
		offset += 2
		if keyLen > len(data)-offset {
			return false
		}
		offset += keyLen
		if len(data)-offset < 2 {
			return false
		}
		valueLen := int(binary.BigEndian.Uint16(data[offset : offset+2]))
		offset += 2
		if valueLen > len(data)-offset {
			return false
		}
		offset += valueLen
	}
	return true
}

func readWALEntry(r *bufio.Reader) (WALEntry, error) {
	var entry WALEntry

	op, err := r.ReadByte()
	if err != nil {
		return entry, err
	}
	if op != opInsert && op != opUpdate && op != opDelete {
		return entry, fmt.Errorf("invalid WAL operation %d", op)
	}
	entry.Op = op

	if err := binary.Read(r, binary.LittleEndian, &entry.SeqNum); err != nil {
		return entry, err
	}
	var idLen uint32
	if err := binary.Read(r, binary.LittleEndian, &idLen); err != nil {
		return entry, err
	}
	if idLen > maxWALIDBytes {
		return entry, fmt.Errorf("WAL ID length %d exceeds limit", idLen)
	}
	idBytes := make([]byte, int(idLen))
	if _, err := io.ReadFull(r, idBytes); err != nil {
		return entry, err
	}
	entry.ID = string(idBytes)

	if op == opInsert || op == opUpdate {
		var dim uint32
		if err := binary.Read(r, binary.LittleEndian, &dim); err != nil {
			return entry, err
		}
		if dim > maxWALVectorElements {
			return entry, fmt.Errorf("WAL vector dimension %d exceeds limit", dim)
		}
		entry.Vector = make([]float64, int(dim))
		for i := range entry.Vector {
			if err := binary.Read(r, binary.LittleEndian, &entry.Vector[i]); err != nil {
				return entry, err
			}
			if math.IsNaN(entry.Vector[i]) || math.IsInf(entry.Vector[i], 0) {
				return entry, fmt.Errorf("WAL vector contains nonfinite element")
			}
		}
		var metaLen uint32
		if err := binary.Read(r, binary.LittleEndian, &metaLen); err != nil {
			return entry, err
		}
		if metaLen > maxWALMetadataBytes {
			return entry, fmt.Errorf("WAL metadata length %d exceeds limit", metaLen)
		}
		if metaLen > 0 {
			metaBytes := make([]byte, int(metaLen))
			if _, err := io.ReadFull(r, metaBytes); err != nil {
				return entry, err
			}
			if !validWALMetadataEncoding(metaBytes) {
				return entry, fmt.Errorf("malformed WAL metadata encoding")
			}
			entry.Metadata = deserializeMetadata(metaBytes)
		}
	}
	return entry, nil
}

// CompactWAL rewrites the WAL using only the latest state per ID
func (ps *PersistentStore) CompactWAL(db *VectorDB) error {
	ps.mu.Lock()
	defer ps.mu.Unlock()

	// Close current WAL
	if ps.walWriter != nil {
		if err := ps.walWriter.Flush(); err != nil {
			return err
		}
	}
	if ps.walFile != nil {
		if err := ps.walFile.Close(); err != nil {
			return err
		}
	}

	// Write new WAL from current state
	tmpPath := ps.walPath + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return fmt.Errorf("create compact WAL: %w", err)
	}

	w := bufio.NewWriterSize(f, 64*1024)
	seq := ps.seqNum

	// Write all current vectors as inserts
	for id, vec := range db.vectors {
		meta := db.metadata[id]
		seq++
		if err := writeEntryToWriter(w, opInsert, seq, id, vec, meta); err != nil {
			f.Close()
			os.Remove(tmpPath)
			return err
		}
	}

	if err := w.Flush(); err != nil {
		f.Close()
		os.Remove(tmpPath)
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(tmpPath)
		return err
	}

	// Atomic rename
	if err := os.Rename(tmpPath, ps.walPath); err != nil {
		return fmt.Errorf("rename WAL: %w", err)
	}

	// Reopen
	f2, err := os.OpenFile(ps.walPath, os.O_WRONLY|os.O_APPEND, 0644)
	if err != nil {
		return err
	}
	ps.walFile = f2
	ps.walWriter = bufio.NewWriterSize(f2, 64*1024)
	ps.seqNum = seq

	return nil
}

func writeEntryToWriter(w *bufio.Writer, op byte, seq uint64, id string, vector []float64, meta map[string]interface{}) error {
	w.WriteByte(op)
	binary.Write(w, binary.LittleEndian, seq)
	idBytes := []byte(id)
	binary.Write(w, binary.LittleEndian, uint32(len(idBytes)))
	w.Write(idBytes)

	if op == opInsert || op == opUpdate {
		binary.Write(w, binary.LittleEndian, uint32(len(vector)))
		for _, v := range vector {
			binary.Write(w, binary.LittleEndian, v)
		}
		metaBytes := serializeMetadata(meta)
		binary.Write(w, binary.LittleEndian, uint32(len(metaBytes)))
		if len(metaBytes) > 0 {
			w.Write(metaBytes)
		}
	}
	return nil
}

// SaveSnapshot writes a full snapshot of the database
// SaveSnapshot writes a fully validated snapshot to a temporary file,
// flushes and syncs it, and only then atomically publishes the final filename.
// Callers must synchronize access to db.vectors and db.metadata while this
// method runs; the current VectorDB Snapshot method provides that coordination
// only when the DB-level locking upgrade has been merged.
func (ps *PersistentStore) SaveSnapshot(db *VectorDB) (string, error) {
	ps.mu.Lock()
	defer ps.mu.Unlock()

	if db.dimension <= 0 || db.dimension > maxWALVectorElements {
		return "", fmt.Errorf("invalid snapshot dimension %d", db.dimension)
	}
	if len(db.vectors) > (1 << 20) {
		return "", fmt.Errorf("snapshot has too many records")
	}
	// Validate all input before creating any snapshot file. Account for
	// the complete serialized size so a write cannot exceed the read limit.
	estimatedBytes := int64(4 + 4 + 4 + 4 + 8 + 4)
	for id, vec := range db.vectors {
		if len(id) == 0 || len(id) > maxWALIDBytes {
			return "", fmt.Errorf("invalid snapshot ID length for %q", id)
		}
		if len(vec) != db.dimension {
			return "", fmt.Errorf("snapshot vector %q dimension mismatch", id)
		}
		for _, value := range vec {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return "", fmt.Errorf("snapshot vector %q contains nonfinite values", id)
			}
		}
		meta := db.metadata[id]
		if err := validateWALMetadata(meta); err != nil {
			return "", fmt.Errorf("snapshot metadata for %q: %w", id, err)
		}
		metaBytes := serializeMetadata(meta)
		estimatedBytes += int64(4 + len(id) + 8*len(vec) + 4 + len(metaBytes))
		if estimatedBytes > maxSnapshotFileBytes {
			return "", fmt.Errorf("snapshot exceeds maximum size of %d bytes", maxSnapshotFileBytes)
		}
	}

	snapshotPath := filepath.Join(ps.snapDir, fmt.Sprintf("snapshot_%d_%d.bin", time.Now().Unix(), ps.seqNum))
	tmp, err := os.CreateTemp(ps.snapDir, ".snapshot-*.tmp")
	if err != nil {
		return "", fmt.Errorf("create temporary snapshot: %w", err)
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	w := bufio.NewWriterSize(tmp, 256*1024)
	write := func(value interface{}) error {
		return binary.Write(w, binary.LittleEndian, value)
	}

	if _, err := w.WriteString("VDBS"); err != nil {
		return "", fmt.Errorf("write snapshot magic: %w", err)
	}
	for _, value := range []uint32{1, uint32(db.dimension), uint32(db.metric)} {
		if err := write(value); err != nil {
			return "", fmt.Errorf("write snapshot header: %w", err)
		}
	}
	if err := write(ps.seqNum); err != nil {
		return "", fmt.Errorf("write snapshot sequence: %w", err)
	}
	if err := write(uint32(len(db.vectors))); err != nil {
		return "", fmt.Errorf("write snapshot count: %w", err)
	}
	for id, vec := range db.vectors {
		if err := write(uint32(len(id))); err != nil {
			return "", fmt.Errorf("write snapshot ID length: %w", err)
		}
		if _, err := w.WriteString(id); err != nil {
			return "", fmt.Errorf("write snapshot ID: %w", err)
		}
		for _, value := range vec {
			if err := write(value); err != nil {
				return "", fmt.Errorf("write snapshot vector: %w", err)
			}
		}
		metaBytes := serializeMetadata(db.metadata[id])
		if err := write(uint32(len(metaBytes))); err != nil {
			return "", fmt.Errorf("write snapshot metadata length: %w", err)
		}
		if _, err := w.Write(metaBytes); err != nil {
			return "", fmt.Errorf("write snapshot metadata: %w", err)
		}
	}
	if err := w.Flush(); err != nil {
		return "", fmt.Errorf("flush snapshot: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		return "", fmt.Errorf("sync snapshot: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return "", fmt.Errorf("close snapshot: %w", err)
	}
	if err := os.Rename(tmp.Name(), snapshotPath); err != nil {
		return "", fmt.Errorf("publish snapshot: %w", err)
	}
	dir, err := os.Open(ps.snapDir)
	if err != nil {
		return "", fmt.Errorf("open snapshot directory for sync: %w", err)
	}
	defer dir.Close()
	if err := dir.Sync(); err != nil {
		return "", fmt.Errorf("sync snapshot directory: %w", err)
	}
	return snapshotPath, nil
}

// FindLatestSnapshot selects the valid snapshot filename with the largest
// sequence number. For equal sequences, the newest timestamp wins. An empty
// snapshot directory is a normal state and is not a recovery error.
// This method selects by filename; LoadSnapshot independently validates the
// on-disk header, records, and the filename/header sequence agreement.
func (ps *PersistentStore) FindLatestSnapshot() (string, uint64, error) {
	entries, err := os.ReadDir(ps.snapDir)
	if err != nil {
		if os.IsNotExist(err) {
			return "", 0, nil
		}
		return "", 0, err
	}
	var bestPath string
	var bestSequence uint64
	var bestTimestamp int64
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasPrefix(name, "snapshot_") || !strings.HasSuffix(name, ".bin") {
			continue
		}
		trimmed := strings.TrimSuffix(strings.TrimPrefix(name, "snapshot_"), ".bin")
		parts := strings.Split(trimmed, "_")
		if len(parts) != 2 {
			continue
		}
		timestamp, err := strconv.ParseInt(parts[0], 10, 64)
		if err != nil || timestamp < 0 {
			continue
		}
		sequence, err := strconv.ParseUint(parts[1], 10, 64)
		if err != nil {
			continue
		}
		if bestPath == "" || sequence > bestSequence ||
			(sequence == bestSequence && timestamp > bestTimestamp) {
			bestPath = filepath.Join(ps.snapDir, name)
			bestSequence = sequence
			bestTimestamp = timestamp
		}
	}
	return bestPath, bestSequence, nil
}

// maxSnapshotFileBytes limits the aggregate snapshot file size, while the
// WAL field limits bound per-record allocations. Existing larger snapshots
// require an explicitly reviewed migration before they can be recovered.
const maxSnapshotFileBytes int64 = 512 << 20

// LoadSnapshot fully validates a version-1 snapshot before publishing any
// records into db. A malformed or truncated snapshot leaves the live DB and
// the store sequence untouched. This validates file integrity structurally;
// version 1 does not contain a checksum or authenticated record framing.
func (ps *PersistentStore) LoadSnapshot(db *VectorDB, path string) (uint64, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, fmt.Errorf("open snapshot: %w", err)
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return 0, fmt.Errorf("stat snapshot: %w", err)
	}
	if info.Size() > maxSnapshotFileBytes {
		return 0, fmt.Errorf("snapshot exceeds maximum size of %d bytes", maxSnapshotFileBytes)
	}
	r := bufio.NewReaderSize(f, 256*1024)
	magic := make([]byte, 4)
	if _, err := io.ReadFull(r, magic); err != nil {
		return 0, fmt.Errorf("snapshot magic: %w", err)
	}
	if string(magic) != "VDBS" {
		return 0, fmt.Errorf("invalid snapshot magic")
	}

	var version, dim, metric, count uint32
	var seqNum uint64
	if err := binary.Read(r, binary.LittleEndian, &version); err != nil {
		return 0, fmt.Errorf("snapshot version: %w", err)
	}
	if version != 1 {
		return 0, fmt.Errorf("unsupported snapshot version %d", version)
	}
	if err := binary.Read(r, binary.LittleEndian, &dim); err != nil {
		return 0, fmt.Errorf("snapshot dimension: %w", err)
	}
	if dim == 0 || dim > maxWALVectorElements || int(dim) != db.dimension {
		return 0, fmt.Errorf("snapshot dimension %d incompatible with database dimension %d", dim, db.dimension)
	}
	if err := binary.Read(r, binary.LittleEndian, &metric); err != nil {
		return 0, fmt.Errorf("snapshot metric: %w", err)
	}
	if metric != uint32(db.metric) {
		return 0, fmt.Errorf("snapshot metric %d incompatible with database metric %d", metric, db.metric)
	}
	if err := binary.Read(r, binary.LittleEndian, &seqNum); err != nil {
		return 0, fmt.Errorf("snapshot sequence: %w", err)
	}
	if err := binary.Read(r, binary.LittleEndian, &count); err != nil {
		return 0, fmt.Errorf("snapshot count: %w", err)
	}
	// Every record requires an ID length, an ID byte, at least one vector
	// float64, and a metadata length. Cap count before allocating maps.
	const minRecordBytes = 4 + 1 + 8 + 4
	if int64(count) > info.Size()/minRecordBytes {
		return 0, fmt.Errorf("snapshot record count exceeds file size")
	}

	newVectors := make(map[string][]float64)
	newMetadata := make(map[string]map[string]interface{})
	for i := uint32(0); i < count; i++ {
		var idLen uint32
		if err := binary.Read(r, binary.LittleEndian, &idLen); err != nil {
			return 0, fmt.Errorf("snapshot record %d ID length: %w", i, err)
		}
		if idLen == 0 || idLen > maxWALIDBytes {
			return 0, fmt.Errorf("snapshot record %d invalid ID length %d", i, idLen)
		}
		idBytes := make([]byte, int(idLen))
		if _, err := io.ReadFull(r, idBytes); err != nil {
			return 0, fmt.Errorf("snapshot record %d ID: %w", i, err)
		}
		id := string(idBytes)
		if _, exists := newVectors[id]; exists {
			return 0, fmt.Errorf("snapshot contains duplicate ID %q", id)
		}
		vector := make([]float64, int(dim))
		for j := range vector {
			if err := binary.Read(r, binary.LittleEndian, &vector[j]); err != nil {
				return 0, fmt.Errorf("snapshot record %d vector element %d: %w", i, j, err)
			}
			if math.IsNaN(vector[j]) || math.IsInf(vector[j], 0) {
				return 0, fmt.Errorf("snapshot record %d has nonfinite vector value", i)
			}
		}
		var metaLen uint32
		if err := binary.Read(r, binary.LittleEndian, &metaLen); err != nil {
			return 0, fmt.Errorf("snapshot record %d metadata length: %w", i, err)
		}
		if metaLen > maxWALMetadataBytes {
			return 0, fmt.Errorf("snapshot record %d metadata too large: %d", i, metaLen)
		}
		if metaLen > 0 {
			data := make([]byte, int(metaLen))
			if _, err := io.ReadFull(r, data); err != nil {
				return 0, fmt.Errorf("snapshot record %d metadata: %w", i, err)
			}
			if !validWALMetadataEncoding(data) {
				return 0, fmt.Errorf("snapshot record %d has invalid metadata encoding", i)
			}
			newMetadata[id] = deserializeMetadata(data)
		}
		newVectors[id] = vector
	}

	if _, err := r.ReadByte(); err == nil {
		return 0, fmt.Errorf("snapshot contains unexpected trailing data")
	} else if err != io.EOF {
		return 0, fmt.Errorf("snapshot trailing read: %w", err)
	}

	// Build the replacement index without mutating the live DB. Only after
	// every record is validated is the new state made visible.
	newIndex := NewHNSWIndex(db.dimension, db.metric)
	for id, vector := range newVectors {
		newIndex.Add(id, vector)
	}
	db.vectors = newVectors
	db.metadata = newMetadata
	db.index = newIndex
	ps.seqNum = seqNum
	return seqNum, nil
}

// Recover restores the database from the latest snapshot + WAL replay
func Recover(db *VectorDB, store *PersistentStore) error {
	// Find latest snapshot
	snapPath, snapSeq, err := store.FindLatestSnapshot()
	if err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("find snapshot: %w", err)
	}

	if snapPath != "" {
		loadedSeq, err := store.LoadSnapshot(db, snapPath)
		if err != nil {
			return fmt.Errorf("load snapshot: %w", err)
		}
		if loadedSeq != snapSeq {
			return fmt.Errorf("snapshot filename sequence %d differs from header sequence %d", snapSeq, loadedSeq)
		}
	}

	// Replay WAL entries after snapshot
	entries, err := store.ReadWAL(snapSeq)
	if err != nil {
		return fmt.Errorf("read WAL: %w", err)
	}

	for _, entry := range entries {
		switch entry.Op {
		case opInsert:
			db.vectors[entry.ID] = entry.Vector
			if entry.Metadata != nil {
				db.metadata[entry.ID] = entry.Metadata
			}
			db.index.Add(entry.ID, entry.Vector)
		case opUpdate:
			delete(db.vectors, entry.ID)
			delete(db.metadata, entry.ID)
			db.index.Delete(entry.ID)
			db.vectors[entry.ID] = entry.Vector
			if entry.Metadata != nil {
				db.metadata[entry.ID] = entry.Metadata
			}
			db.index.Add(entry.ID, entry.Vector)
		case opDelete:
			delete(db.vectors, entry.ID)
			delete(db.metadata, entry.ID)
			db.index.Delete(entry.ID)
		}
	}

	if len(entries) > 0 {
		store.seqNum = entries[len(entries)-1].SeqNum
	}

	return nil
}

// ListSnapshots returns all snapshot files sorted by sequence number
func (ps *PersistentStore) ListSnapshots() ([]SnapshotInfo, error) {
	entries, err := os.ReadDir(ps.snapDir)
	if err != nil {
		return nil, err
	}

	var infos []SnapshotInfo
	for _, e := range entries {
		if e.IsDir() || !strings.HasPrefix(e.Name(), "snapshot_") {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		trimmed := strings.TrimPrefix(e.Name(), "snapshot_")
		trimmed = strings.TrimSuffix(trimmed, ".bin")
		parts := strings.SplitN(trimmed, "_", 2)
		if len(parts) != 2 {
			continue
		}
		ts, _ := strconv.ParseInt(parts[0], 10, 64)
		seq, _ := strconv.ParseUint(parts[1], 10, 64)
		infos = append(infos, SnapshotInfo{
			Path:      filepath.Join(ps.snapDir, e.Name()),
			Timestamp: time.Unix(ts, 0),
			SeqNum:    seq,
			Size:      info.Size(),
		})
	}

	sort.Slice(infos, func(i, j int) bool {
		return infos[i].SeqNum < infos[j].SeqNum
	})
	return infos, nil
}

// SnapshotInfo describes a snapshot file
type SnapshotInfo struct {
	Path      string
	Timestamp time.Time
	SeqNum    uint64
	Size      int64
}

// PurgeOldSnapshots keeps only the most recent N snapshots
func (ps *PersistentStore) PurgeOldSnapshots(keep int) error {
	snapshots, err := ps.ListSnapshots()
	if err != nil {
		return err
	}
	if len(snapshots) <= keep {
		return nil
	}
	for _, s := range snapshots[:len(snapshots)-keep] {
		os.Remove(s.Path)
	}
	return nil
}

// WALSize returns the current WAL file size in bytes
func (ps *PersistentStore) WALSize() int64 {
	info, err := os.Stat(ps.walPath)
	if err != nil {
		return 0
	}
	return info.Size()
}

// --- Metadata serialization (simple key:type:value format) ---

func serializeMetadata(meta map[string]interface{}) []byte {
	if meta == nil || len(meta) == 0 {
		return nil
	}
	var b []byte
	for k, v := range meta {
		keyBytes := []byte(k)
		valStr := fmt.Sprintf("%v", v)
		valBytes := []byte(valStr)
		// [2 keyLen][key][2 valLen][val]
		b = append(b, byte(len(keyBytes)>>8), byte(len(keyBytes)))
		b = append(b, keyBytes...)
		b = append(b, byte(len(valBytes)>>8), byte(len(valBytes)))
		b = append(b, valBytes...)
	}
	return b
}

func deserializeMetadata(data []byte) map[string]interface{} {
	if len(data) == 0 {
		return nil
	}
	meta := make(map[string]interface{})
	i := 0
	for i+4 <= len(data) {
		keyLen := int(data[i])<<8 | int(data[i+1])
		i += 2
		if i+keyLen > len(data) {
			break
		}
		key := string(data[i : i+keyLen])
		i += keyLen

		if i+2 > len(data) {
			break
		}
		valLen := int(data[i])<<8 | int(data[i+1])
		i += 2
		if i+valLen > len(data) {
			break
		}
		val := string(data[i : i+valLen])
		i += valLen

		// Try to parse as float64, otherwise keep as string
		if f, err := strconv.ParseFloat(val, 64); err == nil && !math.IsNaN(f) {
			meta[key] = f
		} else {
			meta[key] = val
		}
	}
	return meta
}
