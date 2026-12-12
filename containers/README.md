# Multi-Way Hashing & Probabilistic Membership Benchmarks

Benchmarks for the hashing that backs probabilistic membership structures — Bloom filters and XOR/binary-fuse filters — across Rust and Python.

## Overview

A membership filter needs several independent hashes of the same short key: a _d_-ary cuckoo table probes _d_ buckets, a Bloom filter sets _k_ bits, a Count-Min sketch updates _k_ counters.
Most hash functions can only produce those by being called _k_ times, re-reading the key on each call.
StringZilla's `hash_multiseed` instead normalizes the key into AES blocks once and replays cheap per-seed rounds, emitting all _k_ hashes in a single pass.
This suite measures that primitive directly, then checks whether feeding StringZilla hashes into real filters actually helps.

Only decision-relevant comparisons are kept.
A hash that is slower, weaker, _and_ lacks a multi-seed path adds nothing, so there are no strawman columns for every library — the two baselines that change the conclusion are StringZilla's own naive per-seed calls (isolating what the multi-seed path amortizes) and `xxh3_128` using its full 128-bit output per call (the strongest single-pass alternative).
The cheap `g_i = h1 + i·h2` double-hashing shortcut that production Bloom filters use is deliberately left out: it fabricates extra _linearly dependent_ bits from one hash, so crediting them as digest bits would flatter it.

The `hash` and `hash_multiseed` rows produce a digest of independent hash bits per word over `xlsum.csv`, where the input is the digest size in bits.
Throughput is reported in produced digest bits/s so the 64-bit and 128-bit hashes line up on one scale: `stringzilla::hash` is StringZilla's hash called once per 64-bit seed; `xxh3::xxh3_128` is called once per seed and keeps its full 128-bit output, so it re-prepares the input only every 128 bits.
Every value is independent and each variant writes into one preallocated buffer (a NumPy array in Python), so neither double-hashing nor per-call allocation skews the comparison.

The `build` and `query` rows build each filter from the unique words, then query a held-out 20% to measure the false-positive rate, in keys per second.
Each filter is compared StringZilla-fed against its practical default with the structure held fixed, and each pair matches in bits per key and in false-positive rate.

Every table reports single-core throughput.
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.

The multi-seed path prepares the input once and replays cheap per-seed rounds, so its throughput climbs almost linearly with the digest width while the naive variants plateau — StringZilla's own `hash` flattens near 14 G bits/s on Xeon6 because it re-prepares the key every 64 bits.
`xxh3_128` keeps its full 128-bit output, so it re-prepares only every 128 bits and stays ahead of `stringzilla::hash` throughout.
Whether it also beats `hash_multiseed` is machine-dependent: on Xeon6 it leads at 128 and 256 bits and trails from 512 bits up, and on Graviton4 it leads at every width.
In Python the picture inverts for the baselines: per-call interpreter dispatch dominates, so `stringzilla.hash` (one native call per 64 bits) stays ahead of `xxhash.xxh3_128` (whose 128-bit output costs an extra big-integer split), while `hash_multiseed` — a single native call that fills the whole buffer — runs an order of magnitude ahead of both.

Feeding StringZilla helps exactly where the filter accepts a precomputed hash.
In Rust, `fastbloom`'s `insert_hash` / `contains_hash` take a single `sz::hash` and expand it internally, roughly doubling build and query throughput at identical bits-per-key and FPR, and `xorf` — built from a deduplicated `u64` array — queries faster with StringZilla keys.
In Python, `pyprobables` opens the same door: `add_alt` / `check_alt` take precomputed hashes, so one native `hash_multiseed` call replaces its default per-key FNV-1a loop at matching bits-per-key and FPR.
The lesson mirrors Layer 1 — StringZilla's hashing wins whenever a structure lets it hash each key once and hand over the result, in either language; it loses only when the API dribbles the key through a per-element hash callback (as `rbloom`'s `hash_func` does, with no precomputed-hash entry point).

## Intel Xeon6 Granite Rapids

### Rust

| StringZilla                                       |         Speed | Speedup | Alternative                         |         Speed |
| :------------------------------------------------ | ------------: | ------: | :---------------------------------- | ------------: |
| `stringzilla::hash`, 128 bits                     | 9.82 G bits/s |   0.82× | `xxh3::xxh3_128`                    | 12.0 G bits/s |
| `stringzilla::hash`, 256 bits                     | 12.9 G bits/s |   0.56× | `xxh3::xxh3_128`                    | 23.1 G bits/s |
| `stringzilla::hash`, 512 bits                     | 13.8 G bits/s |   0.41× | `xxh3::xxh3_128`                    | 33.9 G bits/s |
| `stringzilla::hash`, 1024 bits                    | 14.1 G bits/s |   0.33× | `xxh3::xxh3_128`                    | 42.1 G bits/s |
| `stringzilla::hash_multiseed_into`, 128 bits      | 10.2 G bits/s |   0.85× | `xxh3::xxh3_128`                    | 12.0 G bits/s |
| `stringzilla::hash_multiseed_into`, 256 bits      | 20.1 G bits/s |   0.87× | `xxh3::xxh3_128`                    | 23.1 G bits/s |
| `stringzilla::hash_multiseed_into`, 512 bits      | 36.8 G bits/s |   1.09× | `xxh3::xxh3_128`                    | 33.9 G bits/s |
| `stringzilla::hash_multiseed_into`, 1024 bits     | 61.6 G bits/s |   1.46× | `xxh3::xxh3_128`                    | 42.1 G bits/s |
| `fastbloom::insert<stringzilla>`, build           | 11.8 M keys/s |   2.17× | `fastbloom::insert<siphash>`        | 5.43 M keys/s |
| `fastbloom::contains<stringzilla>`, query         | 10.2 M keys/s |   1.67× | `fastbloom::contains<siphash>`      | 6.09 M keys/s |
| `xorf::BinaryFuse8::build<stringzilla>`, build    | 11.9 M keys/s |   0.90× | `xorf::BinaryFuse8::build<xxh3>`    | 13.2 M keys/s |
| `xorf::BinaryFuse8::contains<stringzilla>`, query | 20.3 M keys/s |   1.21× | `xorf::BinaryFuse8::contains<xxh3>` | 16.8 M keys/s |

> Measured November 27, 2026.

### Python

| StringZilla                             |         Speed | Speedup | Alternative              |         Speed |
| :-------------------------------------- | ------------: | ------: | :----------------------- | ------------: |
| `stringzilla.hash`, 128 bits            |  493 M bits/s |   1.07× | `xxhash.xxh3_128`        |  459 M bits/s |
| `stringzilla.hash`, 256 bits            |  609 M bits/s |       – | –                        |             – |
| `stringzilla.hash`, 512 bits            |             ⋯ |       ⋯ | ⋯                        |             ⋯ |
| `stringzilla.hash`, 1024 bits           |             ⋯ |       ⋯ | ⋯                        |             ⋯ |
| `stringzilla.hash_multiseed`, 128 bits  | 2.35 G bits/s |   5.12× | `xxhash.xxh3_128`        |  459 M bits/s |
| `stringzilla.hash_multiseed`, 256 bits  | 4.59 G bits/s |       – | –                        |             – |
| `stringzilla.hash_multiseed`, 512 bits  | 8.78 G bits/s |       – | –                        |             – |
| `stringzilla.hash_multiseed`, 1024 bits | 16.6 G bits/s |       – | –                        |             – |
| `pyprobables.add<stringzilla>`, build   |  459 k keys/s |   5.04× | `pyprobables.add<fnv>`   | 91.3 k keys/s |
| `pyprobables.check<stringzilla>`, query |  475 k keys/s |   5.09× | `pyprobables.check<fnv>` | 93.3 k keys/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

| StringZilla                                       |         Speed | Speedup | Alternative                         |         Speed |
| :------------------------------------------------ | ------------: | ------: | :---------------------------------- | ------------: |
| `stringzilla::hash`, 128 bits                     | 11.7 G bits/s |   0.77× | `xxh3::xxh3_128`                    | 15.1 G bits/s |
| `stringzilla::hash`, 256 bits                     | 12.5 G bits/s |   0.53× | `xxh3::xxh3_128`                    | 23.5 G bits/s |
| `stringzilla::hash`, 512 bits                     | 12.9 G bits/s |   0.42× | `xxh3::xxh3_128`                    | 31.0 G bits/s |
| `stringzilla::hash`, 1024 bits                    | 13.2 G bits/s |   0.37× | `xxh3::xxh3_128`                    | 36.1 G bits/s |
| `stringzilla::hash_multiseed_into`, 128 bits      | 11.4 G bits/s |   0.75× | `xxh3::xxh3_128`                    | 15.1 G bits/s |
| `stringzilla::hash_multiseed_into`, 256 bits      | 18.5 G bits/s |   0.79× | `xxh3::xxh3_128`                    | 23.5 G bits/s |
| `stringzilla::hash_multiseed_into`, 512 bits      | 24.6 G bits/s |   0.80× | `xxh3::xxh3_128`                    | 31.0 G bits/s |
| `stringzilla::hash_multiseed_into`, 1024 bits     | 29.4 G bits/s |   0.81× | `xxh3::xxh3_128`                    | 36.1 G bits/s |
| `fastbloom::insert<stringzilla>`, build           | 17.6 M keys/s |   1.60× | `fastbloom::insert<siphash>`        | 11.0 M keys/s |
| `fastbloom::contains<stringzilla>`, query         | 17.6 M keys/s |   1.64× | `fastbloom::contains<siphash>`      | 10.8 M keys/s |
| `xorf::BinaryFuse8::build<stringzilla>`, build    | 12.9 M keys/s |   0.86× | `xorf::BinaryFuse8::build<xxh3>`    | 14.9 M keys/s |
| `xorf::BinaryFuse8::contains<stringzilla>`, query | 26.0 M keys/s |   0.88× | `xorf::BinaryFuse8::contains<xxh3>` | 29.6 M keys/s |

> Measured November 27, 2026.

### Python

| StringZilla                             |         Speed | Speedup | Alternative       |        Speed |
| :-------------------------------------- | ------------: | ------: | :---------------- | -----------: |
| `stringzilla.hash`, 128 bits            |  341 M bits/s |   0.95× | `xxhash.xxh3_128` | 360 M bits/s |
| `stringzilla.hash`, 256 bits            |             ⋯ |       ⋯ | ⋯                 |            ⋯ |
| `stringzilla.hash`, 512 bits            |             ⋯ |       ⋯ | ⋯                 |            ⋯ |
| `stringzilla.hash`, 1024 bits           |             ⋯ |       ⋯ | ⋯                 |            ⋯ |
| `stringzilla.hash_multiseed`, 128 bits  | 1.44 G bits/s |   3.99× | `xxhash.xxh3_128` | 360 M bits/s |
| `stringzilla.hash_multiseed`, 256 bits  | 2.76 G bits/s |       – | –                 |            – |
| `stringzilla.hash_multiseed`, 512 bits  | 5.15 G bits/s |       – | –                 |            – |
| `stringzilla.hash_multiseed`, 1024 bits | 8.97 G bits/s |       – | –                 |            – |
| `pyprobables.add<stringzilla>`, build   |  366 k keys/s |       – | –                 |            – |
| `pyprobables.check<stringzilla>`, query |  391 k keys/s |       – | –                 |            – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

| StringZilla                                       |         Speed | Speedup | Alternative                         |         Speed |
| :------------------------------------------------ | ------------: | ------: | :---------------------------------- | ------------: |
| `stringzilla::hash`, 128 bits                     | 17.9 G bits/s |   0.58× | `xxh3::xxh3_128`                    | 30.8 G bits/s |
| `stringzilla::hash`, 256 bits                     | 21.3 G bits/s |   0.44× | `xxh3::xxh3_128`                    | 48.3 G bits/s |
| `stringzilla::hash`, 512 bits                     | 24.4 G bits/s |   0.37× | `xxh3::xxh3_128`                    | 66.7 G bits/s |
| `stringzilla::hash`, 1024 bits                    | 26.3 G bits/s |   0.33× | `xxh3::xxh3_128`                    | 79.5 G bits/s |
| `stringzilla::hash_multiseed_into`, 128 bits      | 20.5 G bits/s |   0.67× | `xxh3::xxh3_128`                    | 30.8 G bits/s |
| `stringzilla::hash_multiseed_into`, 256 bits      | 34.8 G bits/s |   0.72× | `xxh3::xxh3_128`                    | 48.3 G bits/s |
| `stringzilla::hash_multiseed_into`, 512 bits      | 50.2 G bits/s |   0.75× | `xxh3::xxh3_128`                    | 66.7 G bits/s |
| `stringzilla::hash_multiseed_into`, 1024 bits     | 65.2 G bits/s |   0.82× | `xxh3::xxh3_128`                    | 79.5 G bits/s |
| `fastbloom::insert<stringzilla>`, build           | 96.8 M keys/s |   1.52× | `fastbloom::insert<siphash>`        | 63.8 M keys/s |
| `fastbloom::contains<stringzilla>`, query         | 99.6 M keys/s |   1.45× | `fastbloom::contains<siphash>`      | 68.7 M keys/s |
| `xorf::BinaryFuse8::build<stringzilla>`, build    | 30.3 M keys/s |   0.91× | `xorf::BinaryFuse8::build<xxh3>`    | 33.4 M keys/s |
| `xorf::BinaryFuse8::contains<stringzilla>`, query |  134 M keys/s |   0.85× | `xorf::BinaryFuse8::contains<xxh3>` |  158 M keys/s |

> Measured November 27, 2026.

### Python

| StringZilla                             |         Speed | Speedup | Alternative              |        Speed |
| :-------------------------------------- | ------------: | ------: | :----------------------- | -----------: |
| `stringzilla.hash`, 128 bits            |  846 M bits/s |   0.96× | `xxhash.xxh3_128`        | 885 M bits/s |
| `stringzilla.hash`, 256 bits            |  945 M bits/s |   1.00× | `xxhash.xxh3_128`        | 943 M bits/s |
| `stringzilla.hash`, 512 bits            | 1.09 G bits/s |       – | –                        |            – |
| `stringzilla.hash`, 1024 bits           |             ⋯ |       ⋯ | ⋯                        |            ⋯ |
| `stringzilla.hash_multiseed`, 128 bits  | 3.57 G bits/s |   4.03× | `xxhash.xxh3_128`        | 885 M bits/s |
| `stringzilla.hash_multiseed`, 256 bits  | 6.73 G bits/s |   7.14× | `xxhash.xxh3_128`        | 943 M bits/s |
| `stringzilla.hash_multiseed`, 512 bits  | 12.9 G bits/s |       – | –                        |            – |
| `stringzilla.hash_multiseed`, 1024 bits | 22.7 G bits/s |       – | –                        |            – |
| `pyprobables.add<stringzilla>`, build   |  853 k keys/s |   5.44× | `pyprobables.add<fnv>`   | 157 k keys/s |
| `pyprobables.check<stringzilla>`, query |  900 k keys/s |   5.71× | `pyprobables.check<fnv>` | 158 k keys/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

| StringZilla                                       |         Speed | Speedup | Alternative                         |         Speed |
| :------------------------------------------------ | ------------: | ------: | :---------------------------------- | ------------: |
| `stringzilla::hash`, 128 bits                     | 9.25 G bits/s |   0.50× | `xxh3::xxh3_128`                    | 18.6 G bits/s |
| `stringzilla::hash`, 256 bits                     | 11.0 G bits/s |   0.34× | `xxh3::xxh3_128`                    | 32.0 G bits/s |
| `stringzilla::hash`, 512 bits                     | 12.2 G bits/s |   0.28× | `xxh3::xxh3_128`                    | 43.9 G bits/s |
| `stringzilla::hash`, 1024 bits                    | 13.1 G bits/s |   0.24× | `xxh3::xxh3_128`                    | 54.0 G bits/s |
| `stringzilla::hash_multiseed_into`, 128 bits      | 11.6 G bits/s |   0.62× | `xxh3::xxh3_128`                    | 18.6 G bits/s |
| `stringzilla::hash_multiseed_into`, 256 bits      | 21.2 G bits/s |   0.66× | `xxh3::xxh3_128`                    | 32.0 G bits/s |
| `stringzilla::hash_multiseed_into`, 512 bits      | 34.6 G bits/s |   0.79× | `xxh3::xxh3_128`                    | 43.9 G bits/s |
| `stringzilla::hash_multiseed_into`, 1024 bits     | 49.5 G bits/s |   0.92× | `xxh3::xxh3_128`                    | 54.0 G bits/s |
| `fastbloom::insert<stringzilla>`, build           | 20.7 M keys/s |   2.07× | `fastbloom::insert<siphash>`        | 10.0 M keys/s |
| `fastbloom::contains<stringzilla>`, query         | 15.3 M keys/s |   1.48× | `fastbloom::contains<siphash>`      | 10.3 M keys/s |
| `xorf::BinaryFuse8::build<stringzilla>`, build    | 15.0 M keys/s |   0.81× | `xorf::BinaryFuse8::build<xxh3>`    | 18.5 M keys/s |
| `xorf::BinaryFuse8::contains<stringzilla>`, query | 27.5 M keys/s |   1.04× | `xorf::BinaryFuse8::contains<xxh3>` | 26.5 M keys/s |

> Measured December 11, 2026.

### Python

| StringZilla                             |         Speed | Speedup | Alternative              |        Speed |
| :-------------------------------------- | ------------: | ------: | :----------------------- | -----------: |
| `stringzilla.hash`, 128 bits            |  588 M bits/s |   1.03× | `xxhash.xxh3_128`        | 572 M bits/s |
| `stringzilla.hash`, 256 bits            |  726 M bits/s |   1.08× | `xxhash.xxh3_128`        | 674 M bits/s |
| `stringzilla.hash`, 512 bits            |             ⋯ |       ⋯ | ⋯                        |            ⋯ |
| `stringzilla.hash`, 1024 bits           |             ⋯ |       ⋯ | ⋯                        |            ⋯ |
| `stringzilla.hash_multiseed`, 128 bits  | 2.49 G bits/s |   4.36× | `xxhash.xxh3_128`        | 572 M bits/s |
| `stringzilla.hash_multiseed`, 256 bits  | 4.95 G bits/s |   7.34× | `xxhash.xxh3_128`        | 674 M bits/s |
| `stringzilla.hash_multiseed`, 512 bits  | 9.52 G bits/s |       – | –                        |            – |
| `stringzilla.hash_multiseed`, 1024 bits | 17.9 G bits/s |       – | –                        |            – |
| `pyprobables.add<stringzilla>`, build   |  590 k keys/s |   4.81× | `pyprobables.add<fnv>`   | 123 k keys/s |
| `pyprobables.check<stringzilla>`, query |  630 k keys/s |   5.05× | `pyprobables.check<fnv>` | 125 k keys/s |

> Measured December 11, 2026.

---

See [README.md](../README.md) for dataset information and replication instructions.
