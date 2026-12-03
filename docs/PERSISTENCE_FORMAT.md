# Vector database persistence format (implementation snapshot)

This is a specification of the **currently implemented legacy layout**, not a claim of crash consistency. Review the code at `vector_db/persistence.go` for the authoritative parser and writer.

## WAL legacy records

The existing WAL is an unframed concatenation of records. Integer fields use little-endian encoding.

| Field | Width | Notes |
| --- | --- | --- |
| Operation | 1 byte | 1 insert, 2 update, 3 delete |
| Sequence | 8 bytes | Expected strictly monotonic under the proposed validation PR |
| ID length | 4 bytes | Number of subsequent identifier bytes |
| Identifier | Variable | Binary byte sequence interpreted as a string |
| Dimension | 4 bytes | Insert/update only |
| Vector elements | `8 * dimension` bytes | IEEE-754 float64, insert/update only |
| Metadata length | 4 bytes | Insert/update only |
| Metadata payload | Variable | Repeated big-endian uint16 key length + bytes, big-endian uint16 value length + bytes |

Delete records terminate after the identifier. Metadata values are serialized using text formatting; the format does not preserve every original Go type. Invalid or unsupported metadata and nonfinite vectors need explicit rejection.

The reader limits ID bytes to 1 MiB, vector elements to 1,048,576 and metadata to 16 MiB. These are independent limits; no complete per-record checksum or length-prefix envelope currently exists.

## Snapshot legacy v1

A published file uses a `VDBS` magic prefix followed by little-endian 32-bit version (=1), dimension, similarity metric, 64-bit sequence and 32-bit record count.

Each record contains a 32-bit ID length, ID bytes, `dimension` float64 values, a 32-bit metadata payload length and the metadata encoding described above. Snapshot IDs must be unique. Newer validation applies a 512 MiB file ceiling and rejects malformed headers, duplicate IDs, unexpected tails and incompatible dimensions or metrics.

The v1 format **does not have checksums or cryptographic authentication**. A structurally valid bit flip may go undetected.

## Durability contract — NOT YET ESTABLISHED

A `bufio.Writer.Flush` is not an `fsync`. Application code cannot claim that a successful WAL append survives a power outage or kernel crash until its ordering, sync and recovery contract is tested. A partially written record can currently make replay fail. Snapshot publication now uses temporary files and directory sync, but WAL compaction and replay still need crash fault injection.

## Proposed future v2 migration gates

1. Define complete-record length framing and checksum or authentication without ambiguous parsing.
2. Decide how to recover a torn tail while distinguishing it from middle-of-log corruption.
3. Specify sequence number, duplicate ID, snapshot boundary and transaction semantics.
4. Define file and directory sync order, compaction protocol and failure behavior.
5. Test compatibility with retained v1 artifacts and preserve a rollback path.
6. Verify recovered states under process-kill, short-write, truncate and checksum corruption injection.
7. Require source-exact executed tests before enabling any migration.

See Issues #7 and #8.
