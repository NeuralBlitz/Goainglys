# Native Vector Database in Go

A pure Go implementation of a vector database with HNSW (Hierarchical Navigable Small World) index for approximate nearest neighbor search.

## Features

- **Pure Go Implementation**: No external dependencies
- **Multiple Similarity Metrics**: Cosine Similarity, Euclidean Distance, Dot Product
- **HNSW Index**: Efficient approximate nearest neighbor search
- **CRUD Operations**: Insert, Update, Delete, Get
- **Metadata Support**: Attach metadata to vectors
- **Filter Search**: Search with metadata-based filtering
- **Thread-Safe**: Concurrent access support

## Quick Start

```go
package main

import (
    "fmt"
    "math/rand"
    "time"
)

func main() {
    rand.Seed(time.Now().UnixNano())

    // Create a vector database with 128-dimensional vectors
    db := NewVectorDB(128, CosineSimilarity)

    // Insert vectors
    for i := 0; i < 1000; i++ {
        id := fmt.Sprintf("vec-%d", i)
        vector := randVec(128)
        metadata := map[string]interface{}{
            "category": fmt.Sprintf("cat-%d", i%10),
        }
        db.Insert(id, vector, metadata)
    }

    // Search for nearest neighbors
    queryVec := randVec(128)
    results, err := db.Search(queryVec, 10)
    if err != nil {
        panic(err)
    }

    fmt.Printf("Found %d nearest neighbors\n", len(results))
    for i, item := range results {
        fmt.Printf("%d. ID: %s, Score: %.4f\n", i+1, item.ID, item.Score)
    }
}
```

## API Reference

### VectorDB Operations

#### `NewVectorDB(dimension int, metric SimilarityMetric) *VectorDB`
Creates a new vector database.

#### `Insert(id string, vector []float64, metadata map[string]interface{}) error`
Inserts a single vector.

#### `BulkInsert(items []VectorItem) error`
Inserts multiple vectors at once.

#### `Search(query []float64, k int) ([]VectorItem, error)`
Searches for k nearest neighbors.

#### `SearchWithFilter(query []float64, k int, filter func(map[string]interface{}) bool)`
Searches with metadata filtering.

#### `Get(id string) ([]float64, map[string]interface{}, error)`
Retrieves a vector by ID.

#### `Update(id string, vector []float64, metadata map[string]interface{}) error`
Updates a vector.

#### `Delete(id string) error`
Deletes a vector.

#### `Count() int`
Returns the number of vectors.

#### `Clear()`
Removes all vectors.

### Similarity Metrics

- `CosineSimilarity`: Measures cosine angle between vectors (0-1, higher is better)
- `EuclideanDistance`: Measures straight-line distance (lower is better)
- `DotProduct`: Measures vector alignment (higher is better)

## Performance and validation

The previous README listed approximate latency figures for 10,000 vectors without an associated executable benchmark report, machine specification, dataset seed, Go version or commit. Those values are **not verified** and have been removed.

The current index is a simplified graph-search implementation, not a fully validated multilayer HNSW reference. Graph reachability and recall can be affected by insertion and deletion ordering. Its worst-case cost and recall require empirical evaluation; do not assume logarithmic search complexity without measurements.

A meaningful benchmark report should record:

- The exact tested commit, Go toolchain, CPU, memory, OS and storage configuration
- Dataset size, dimension, distribution, seed and query composition
- Insert/update/delete workloads, p50/p95/p99 latency, throughput and allocations
- Search k, ef-search configuration, similarity metric and brute-force recall@k
- Warm-up, repetitions, concurrency, confidence intervals and failure outcomes
- The fact that metadata-filtered search currently uses an exact linear scan, with higher memory and sorting overhead

Until these measurements are reproducible, performance numbers should not be used as acceptance criteria or deployment promises. See Issue #5 for HNSW validation and Issue #8 for executable CI.

## Files

- `main.go`: Main database implementation and CLI demo
- `hnsw.go`: HNSW index implementation
- `types.go`: Type definitions

## License

MIT

## WAL record validation and recovery limits

The existing WAL reader and writer share an explicit set of defensive size limits:

| Field | Maximum |
| --- | --- |
| Vector ID | 1 MiB of UTF-8 bytes |
| Vector dimension | 1,048,576 float64 elements (8 MiB payload) |
| Serialized metadata | 16 MiB per record |
| Individual metadata key or value | 65,535 bytes (16-bit encoding) |

Unknown WAL opcodes, oversized length fields, nonfinite vector elements, and truncated or malformed metadata frames are rejected with errors rather than decoded permissively.

**Durability limitation:** These checks do **not** make WAL records atomic, checksummed, or fsync-persistent. The store still uses the original binary format and flush behavior. A torn or partially written record may prevent recovery, and snapshot correctness requires separate validation. Track the full durability design under [Issue #7](https://github.com/NeuralBlitz/Goainglys/issues/7).

## Snapshot publication and recovery validation

The snapshot writer now validates record fields and serialized lengths **before creating a file**. It writes to a hidden temporary file in the snapshot directory, checks every binary write, flushes and syncs the file, closes it, atomically renames it into its final filename, and syncs the containing directory. Files ending in `.tmp` are not considered committed snapshots.

The snapshot reader fully validates the magic and version, dimension, similarity metric, sequence number, record count, vector values and ID lengths, metadata framing, duplicate IDs, and unexpected trailing data before replacing the live in-memory state. On parsing failure, the previous in-memory records and stored sequence remain unchanged. Recovery rejects disagreements between the sequence number in the snapshot filename and header.

**Compatibility and security limits:** Version 1 snapshots are accepted up to 512 MiB. Individual vector IDs, vector dimensions, and metadata sizes use the WAL limits listed above. Larger preexisting snapshots require an explicitly reviewed migration or higher approved limits; arbitrary files are never allocated according to unchecked length fields.

**Remaining risks:** Snapshot version 1 has no per-file checksum or authenticated framing, so structural validation does not detect every possible bit flip. WAL appends and WAL compaction still require a complete crash-durability protocol and fault-injection verification (Issue #7). Until the database-wide locking changes are integrated (Issue #11), concurrent direct snapshot operations and CRUD are not guaranteed race-free.
