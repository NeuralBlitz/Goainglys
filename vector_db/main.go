package main

import (
	"fmt"
	"math"
	"sort"
	"sync"
	"math/rand"
	"os"
	"path/filepath"
	"time"
)

// VectorDB represents the main vector database
type VectorDB struct {
	// Lock order: db.mu -> PersistentStore.mu -> HNSWIndex.lock.
	// Callbacks supplied by users must execute outside db.mu.
	mu        sync.RWMutex
	vectors   map[string][]float64
	metadata  map[string]map[string]interface{}
	metric    SimilarityMetric
	dimension int
	index     *HNSWIndex
	store     *PersistentStore // optional persistence
}

// NewVectorDB creates a new vector database
func NewVectorDB(dimension int, metric SimilarityMetric) *VectorDB {
	return &VectorDB{
		vectors:   make(map[string][]float64),
		metadata:  make(map[string]map[string]interface{}),
		metric:    metric,
		dimension: dimension,
		index:     NewHNSWIndex(dimension, metric),
	}
}

// NewPersistentVectorDB opens or creates a persistent vector database
func NewPersistentVectorDB(dimension int, metric SimilarityMetric, dataDir string) (*VectorDB, error) {
	store, err := NewPersistentStore(dataDir)
	if err != nil {
		return nil, err
	}

	db := &VectorDB{
		vectors:   make(map[string][]float64),
		metadata:  make(map[string]map[string]interface{}),
		metric:    metric,
		dimension: dimension,
		index:     NewHNSWIndex(dimension, metric),
		store:     store,
	}

	// Recover from snapshot + WAL
	if err := Recover(db, store); err != nil {
		return nil, fmt.Errorf("recover: %w", err)
	}

	// Open WAL for new writes
	if err := store.OpenWAL(); err != nil {
		return nil, err
	}

	return db, nil
}

// Close flushes and closes persistence resources.
// Callers must not operate on the DB after closing it.
func (db *VectorDB) Close() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.store != nil {
		return db.store.CloseWAL()
	}
	return nil
}

// Snapshot takes the DB write lock for the snapshot and WAL compaction.
// This prevents inserts from being interleaved between snapshot and replay.
func (db *VectorDB) Snapshot() (string, error) {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.store == nil {
		return "", fmt.Errorf("persistence not enabled")
	}
	path, err := db.store.SaveSnapshot(db)
	if err != nil {
		return "", err
	}
	if err := db.store.CompactWAL(db); err != nil {
		return path, err
	}
	return path, nil
}

// Insert owns caller-provided memory and publishes changes after WAL append.
// Do not mutate input vectors or metadata concurrently with this call.
func (db *VectorDB) Insert(id string, vector []float64, metadata map[string]interface{}) error {
	ownedVector, err := cloneVector(vector, db.dimension)
	if err != nil {
		return err
	}
	ownedMeta, err := cloneMetadata(metadata)
	if err != nil {
		return err
	}

	db.mu.Lock()
	defer db.mu.Unlock()

	if db.store != nil {
		if err := db.store.WALAppendInsert(id, ownedVector, ownedMeta); err != nil {
			return fmt.Errorf("WAL append: %w", err)
		}
	}
	db.vectors[id] = ownedVector
	if ownedMeta == nil {
		delete(db.metadata, id)
	} else {
		db.metadata[id] = ownedMeta
	}
	db.index.Add(id, ownedVector)
	return nil
}

// BulkInsert adds multiple vectors at once.
// On an error, successfully persisted preceding items remain inserted.
func (db *VectorDB) BulkInsert(items []VectorItem) error {
	// Reject malformed inputs before committing any item.
	for _, item := range items {
		if len(item.Vector) != db.dimension {
			return fmt.Errorf("vector dimension mismatch for ID %s", item.ID)
		}
	}
	for _, item := range items {
		if err := db.Insert(item.ID, item.Vector, item.Metadata); err != nil {
			return fmt.Errorf("bulk insert ID %s: %w", item.ID, err)
		}
	}
	return nil
}

// Search returns independent copies of vectors and metadata.
func (db *VectorDB) Search(query []float64, k int) ([]VectorItem, error) {
	if len(query) != db.dimension {
		return nil, fmt.Errorf("query vector dimension mismatch")
	}
	db.mu.RLock()
	defer db.mu.RUnlock()

	results, err := db.index.Search(query, k, db.metric)
	if err != nil {
		return nil, err
	}
	owned := make([]VectorItem, len(results))
	for i, result := range results {
		item, err := cloneItem(result, db.metadata[result.ID])
		if err != nil {
			return nil, err
		}
		owned[i] = item
	}
	return owned, nil
}

// SearchWithFilter scans a snapshot of all stored vectors for exact filtered
// top-k results. User predicates run outside locks so they may query the DB.
func (db *VectorDB) SearchWithFilter(query []float64, k int, filter func(map[string]interface{}) bool) ([]VectorItem, error) {
	if len(query) != db.dimension {
		return nil, fmt.Errorf("query vector dimension mismatch")
	}
	if k < 0 {
		return nil, fmt.Errorf("k must be nonnegative")
	}
	if k == 0 {
		return []VectorItem{}, nil
	}
	for _, value := range query {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return nil, fmt.Errorf("query vector must contain finite values")
		}
	}
	// Copy while holding the DB read lock, then release it before invoking
	// user code or sorting. DB-wide isolation is a snapshot, not a live cursor.
	db.mu.RLock()
	snapshot := make([]VectorItem, 0, len(db.vectors))
	for id, vector := range db.vectors {
		item, err := cloneItem(VectorItem{ID: id, Vector: vector}, db.metadata[id])
		if err != nil {
			db.mu.RUnlock()
			return nil, err
		}
		snapshot = append(snapshot, item)
	}
	db.mu.RUnlock()

	matches := make([]VectorItem, 0)
	for _, item := range snapshot {
		// The predicate receives its own copy so it cannot mutate the
		// metadata returned to the caller.
		if filter != nil {
			filterMeta, err := cloneMetadata(item.Metadata)
			if err != nil {
				return nil, err
			}
			if !filter(filterMeta) {
				continue
			}
		}
		item.Score = CalculateSimilarity(query, item.Vector, db.metric)
		if math.IsNaN(item.Score) || math.IsInf(item.Score, 0) {
			return nil, fmt.Errorf("nonfinite similarity for vector %q", item.ID)
		}
		matches = append(matches, item)
	}
	sort.Slice(matches, func(i, j int) bool {
		if matches[i].Score == matches[j].Score {
			return matches[i].ID < matches[j].ID
		}
		if db.metric == EuclideanDistance {
			return matches[i].Score < matches[j].Score
		}
		return matches[i].Score > matches[j].Score
	})
	if len(matches) > k {
		matches = matches[:k]
	}
	return matches, nil
}

// Get returns independent copies of a vector and its nested metadata.
func (db *VectorDB) Get(id string) ([]float64, map[string]interface{}, error) {
	db.mu.RLock()
	defer db.mu.RUnlock()
	vector, ok := db.vectors[id]
	if !ok {
		return nil, nil, fmt.Errorf("vector not found: %s", id)
	}
	metadata, err := cloneMetadata(db.metadata[id])
	if err != nil {
		return nil, nil, err
	}
	return append([]float64(nil), vector...), metadata, nil
}

// Update replaces a vector and metadata after the WAL append succeeds.
func (db *VectorDB) Update(id string, vector []float64, metadata map[string]interface{}) error {
	ownedVector, err := cloneVector(vector, db.dimension)
	if err != nil {
		return err
	}
	ownedMeta, err := cloneMetadata(metadata)
	if err != nil {
		return err
	}

	db.mu.Lock()
	defer db.mu.Unlock()
	if _, ok := db.vectors[id]; !ok {
		return fmt.Errorf("vector not found: %s", id)
	}
	if db.store != nil {
		if err := db.store.WALAppendUpdate(id, ownedVector, ownedMeta); err != nil {
			return fmt.Errorf("WAL append: %w", err)
		}
	}
	db.vectors[id] = ownedVector
	if ownedMeta == nil {
		delete(db.metadata, id)
	} else {
		db.metadata[id] = ownedMeta
	}
	db.index.Delete(id)
	db.index.Add(id, ownedVector)
	return nil
}

// Delete removes a vector after appending its deletion to the WAL.
func (db *VectorDB) Delete(id string) error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if _, ok := db.vectors[id]; !ok {
		return fmt.Errorf("vector not found: %s", id)
	}
	if db.store != nil {
		if err := db.store.WALAppendDelete(id); err != nil {
			return fmt.Errorf("WAL append: %w", err)
		}
	}
	delete(db.vectors, id)
	delete(db.metadata, id)
	db.index.Delete(id)
	return nil
}

// Count returns the number of vectors currently indexed in memory.
func (db *VectorDB) Count() int {
	db.mu.RLock()
	defer db.mu.RUnlock()
	return len(db.vectors)
}

// Clear resets the in-memory database. For persistent stores it is not a
// durable deletion operation; callers should not rely on it across restarts.
func (db *VectorDB) Clear() {
	db.mu.Lock()
	defer db.mu.Unlock()
	db.vectors = make(map[string][]float64)
	db.metadata = make(map[string]map[string]interface{})
	db.index = NewHNSWIndex(db.dimension, db.metric)
}

// CalculateSimilarity computes similarity between two vectors
func CalculateSimilarity(a, b []float64, metric SimilarityMetric) float64 {
	switch metric {
	case CosineSimilarity:
		return cosineSimilarity(a, b)
	case EuclideanDistance:
		return euclideanDistance(a, b)
	case DotProduct:
		return dotProduct(a, b)
	default:
		return cosineSimilarity(a, b)
	}
}

func cosineSimilarity(a, b []float64) float64 {
	dot := 0.0
	normA := 0.0
	normB := 0.0

	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 0
	}

	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

func euclideanDistance(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		diff := a[i] - b[i]
		sum += diff * diff
	}
	return math.Sqrt(sum)
}

func dotProduct(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func randVec(n int) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = rand.Float64()
	}
	return v
}

func main() {
	rand.Seed(time.Now().UnixNano())

	// Create a vector database with 128-dimensional vectors
	db := NewVectorDB(128, CosineSimilarity)

	fmt.Println("=== Native Vector Database in Go ===")
	fmt.Println("Created database with 128-dimensional vectors")
	fmt.Println("Similarity metric: Cosine Similarity")

	// Insert some sample vectors
	fmt.Println("\nInserting sample vectors...")
	start := time.Now()

	for i := 0; i < 10000; i++ {
		id := fmt.Sprintf("vec-%d", i)
		meta := map[string]interface{}{
			"category":  fmt.Sprintf("cat-%d", i%10),
			"timestamp": time.Now().Unix(),
		}
		db.Insert(id, randVec(128), meta)
	}

	elapsed := time.Since(start)
	fmt.Printf("Inserted 10,000 vectors in %v\n", elapsed)

	// Search for nearest neighbors
	queryVec := randVec(128)
	start = time.Now()

	results, err := db.Search(queryVec, 10)
	if err != nil {
		fmt.Printf("Error: %v\n", err)
		return
	}

	searchElapsed := time.Since(start)
	fmt.Printf("\nSearch completed in %v\n", searchElapsed)
	fmt.Printf("Found %d nearest neighbors:\n", len(results))

	for i, item := range results {
		fmt.Printf("  %d. ID: %s, Score: %.4f\n", i+1, item.ID, item.Score)
	}

	// Test CRUD operations
	fmt.Println("\n=== Testing CRUD Operations ===")

	// Update
	newVector := randVec(128)
	err = db.Update("vec-0", newVector, nil)
	if err != nil {
		fmt.Printf("Update error: %v\n", err)
	} else {
		fmt.Println("✓ Updated vec-0")
	}

	// Get
	vec, meta, err := db.Get("vec-1")
	if err != nil {
		fmt.Printf("Get error: %v\n", err)
	} else {
		fmt.Printf("✓ Retrieved vec-1 (dim=%d, meta=%v)\n", len(vec), len(meta))
	}

	// Delete
	err = db.Delete("vec-2")
	if err != nil {
		fmt.Printf("Delete error: %v\n", err)
	} else {
		fmt.Println("✓ Deleted vec-2")
	}

	fmt.Printf("\nFinal count: %d vectors\n", db.Count())

	// Search with filter
	fmt.Println("\n=== Testing Search with Filter ===")
	// First find a vector from cat-0
	filterResults, err := db.SearchWithFilter(queryVec, 5, func(meta map[string]interface{}) bool {
		cat, ok := meta["category"].(string)
		return ok && cat == "cat-0"
	})
	if err != nil {
		fmt.Printf("Filter search error: %v\n", err)
	} else {
		if len(filterResults) == 0 {
			// Try to get any vector from cat-0 to use as query
			vec0, _, err := db.Get("vec-0")
			if err == nil {
				fmt.Println("Using vec-0 (cat-0) as query for filtered search...")
				filterResults, _ = db.SearchWithFilter(vec0, 5, func(meta map[string]interface{}) bool {
					cat, ok := meta["category"].(string)
					return ok && cat == "cat-0"
				})
			}
		}
		fmt.Printf("Found %d results in category 'cat-0':\n", len(filterResults))
		for i, item := range filterResults {
			cat := "unknown"
			if c, ok := item.Metadata["category"].(string); ok {
				cat = c
			}
			fmt.Printf("  %d. ID: %s, Score: %.4f, Category: %s\n", i+1, item.ID, item.Score, cat)
		}
	}

	// Test multiple metric types
	fmt.Println("\n=== Testing Different Metrics ===")
	metrics := []SimilarityMetric{CosineSimilarity, EuclideanDistance, DotProduct}
	metricNames := []string{"Cosine Similarity", "Euclidean Distance", "Dot Product"}

	for idx, metric := range metrics {
		db2 := NewVectorDB(128, metric)
		// Insert a few vectors
		for i := 0; i < 100; i++ {
			db2.Insert(fmt.Sprintf("v-%d", i), randVec(128), nil)
		}
		qv := randVec(128)
		results, _ := db2.Search(qv, 3)
		fmt.Printf("%s: Found %d neighbors\n", metricNames[idx], len(results))
		if len(results) > 0 {
			fmt.Printf("  Best score: %.4f\n", results[0].Score)
		}
	}

	// Performance comparison: brute force vs HNSW
	fmt.Println("\n=== Performance Comparison ===")
	fmt.Printf("Vector count: %d\n", db.Count())

	// Test brute force search (sample)
	fmt.Println("Running brute force search on 100 random vectors...")
	start = time.Now()

	// Simulate brute force
	matches := 0
	for i := 0; i < 100; i++ {
		id := fmt.Sprintf("vec-%d", rand.Intn(db.Count()))
		vec, _, _ := db.Get(id)
		if vec != nil {
			// Calculate distance
			_ = CalculateSimilarity(queryVec, vec, db.metric)
			matches++
		}
	}
	bfTime := time.Since(start)
	fmt.Printf("Brute force: %d calculations in %v\n", matches, bfTime)

	fmt.Printf("\n=== Vector Database Complete ===\n")

	// Persistence demo
	demoPersistence()
}

func demoPersistence() {
	fmt.Println("\n" + string(make([]byte, 60)))
	fmt.Println("  PERSISTENCE DEMO (WAL + Snapshots)")
	fmt.Println(string(make([]byte, 60)))

	dataDir := "/tmp/vectordb_test"
	os.RemoveAll(dataDir)
	defer os.RemoveAll(dataDir)

	// Create persistent DB
	db, err := NewPersistentVectorDB(64, CosineSimilarity, dataDir)
	if err != nil {
		fmt.Printf("Error creating persistent DB: %v\n", err)
		return
	}

	// Insert vectors
	fmt.Println("\nInserting 100 vectors with WAL...")
	for i := 0; i < 100; i++ {
		id := fmt.Sprintf("pvec-%d", i)
		meta := map[string]interface{}{
			"category": fmt.Sprintf("cat-%d", i%5),
			"index":    float64(i),
		}
		db.Insert(id, randVec(64), meta)
	}
	fmt.Printf("Inserted %d vectors. WAL size: %d bytes\n", db.Count(), db.store.WALSize())

	// Search
	query := randVec(64)
	results, _ := db.Search(query, 3)
	fmt.Printf("\nSearch found %d results:\n", len(results))
	for i, r := range results {
		fmt.Printf("  %d. %s (score=%.4f)\n", i+1, r.ID, r.Score)
	}

	// Delete some vectors
	for i := 0; i < 10; i++ {
		db.Delete(fmt.Sprintf("pvec-%d", i))
	}
	fmt.Printf("\nAfter deleting 10: %d vectors remain\n", db.Count())

	// Snapshot
	fmt.Println("\nCreating snapshot...")
	snapPath, err := db.Snapshot()
	if err != nil {
		fmt.Printf("Snapshot error: %v\n", err)
	} else {
		fmt.Printf("Snapshot saved: %s\n", snapPath)
		fmt.Printf("WAL size after compaction: %d bytes\n", db.store.WALSize())
	}

	// List snapshots
	snaps, _ := db.store.ListSnapshots()
	fmt.Printf("Snapshots on disk: %d\n", len(snaps))
	for _, s := range snaps {
		fmt.Printf("  %s (seq=%d, size=%d bytes)\n", filepath.Base(s.Path), s.SeqNum, s.Size)
	}

	db.Close()

	// Recover from snapshot + WAL
	fmt.Println("\nRecovering database from snapshot...")
	db2, err := NewPersistentVectorDB(64, CosineSimilarity, dataDir)
	if err != nil {
		fmt.Printf("Recovery error: %v\n", err)
		return
	}
	fmt.Printf("Recovered %d vectors\n", db2.Count())

	// Verify search works after recovery
	results2, _ := db2.Search(query, 3)
	fmt.Printf("Post-recovery search found %d results:\n", len(results2))
	for i, r := range results2 {
		fmt.Printf("  %d. %s (score=%.4f)\n", i+1, r.ID, r.Score)
	}

	// Verify deleted vectors are gone
	_, _, err = db2.Get("pvec-5")
	if err != nil {
		fmt.Println("✓ Correctly missing deleted vector pvec-5")
	}

	// Insert more after recovery
	for i := 100; i < 110; i++ {
		db2.Insert(fmt.Sprintf("pvec-%d", i), randVec(64), nil)
	}
	fmt.Printf("After post-recovery inserts: %d vectors\n", db2.Count())

	// Final snapshot
	snapPath2, _ := db2.Snapshot()
	fmt.Printf("Final snapshot: %s\n", filepath.Base(snapPath2))

	db2.Close()
	fmt.Println("\n=== Persistence Demo Complete ===")
}
