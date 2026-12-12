# Hash Benchmarks

Benchmarks for hashing functions across Rust and Python implementations.

Many great hashing libraries exist in Rust, C, and C++.
Typical top choices are `aHash`, `xxHash`, `blake3`, `CityHash`, `MurmurHash`, `crc32fast`, or the native `std::hash`.
Many of them have similar pitfalls:

- They are not always documented to have a certain reproducible output and are recommended for use only for local in-memory construction of hash tables, not for serialization or network communication.
- They don't always support streaming and require the whole input to be available in memory at once.
- They don't always pass the SMHasher test suite, especially with `--extra` checks enabled.
- They generally don't have a dynamic dispatch mechanism to simplify shipping of precompiled software.
- They are rarely available for multiple programming languages.

StringZilla addresses those issues and seems to provide competitive performance.

Every table reports single-core throughput in bytes per second, on the `xlsum.csv` dataset, for individual whitespace-delimited words (_short words_) and newline-delimited lines (_long lines_).
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
Among the rivals, `cityhash` has no Arm port, and `std::hash`, `aHash` and `foldhash` exist only in Rust.

The `hash` rows are the single-shot hash of each token.
The `Hasher` rows are the streaming hash: in larger systems, we often need the ability to incrementally hash the data, which is especially important in distributed systems, where the data is too large to fit into memory at once.
The `bytesum`, `Sha256`, `Sha256s` and `Sha256s<sorted>` rows put the hashes next to check-sum calculation speeds on one end of complexity and cryptographic hashing speeds on the other end, against the fastest other library in the same group.
SHA256 runs across four backends, including the multi-state `Sha256s` that advances sixteen messages at once, one per lane.
A batch retires when its longest member does, so `Sha256s<sorted>` draws each batch from a length-ordered copy of the same tokens, and the distance between the two rows is what length skew costs.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `std::DefaultHasher::hash_one`, `ahash::hash_one`, `wyhash::wyhash`, `foldhash::hash_one`, `murmurhash32::murmurhash3`, `cityhash::city_hash_64`, `std::DefaultHasher`, `foldhash::FoldHasher`, `blake3::hash`.

| StringZilla                                                  |     Speed | Speedup | Alternative         |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :------------------ | --------: |
| `stringzilla::hash`, short words                             |  789 MB/s |   0.75× | `xxh3::xxh3_64`     | 1.03 GB/s |
| `stringzilla::hash`, long lines                              | 17.7 GB/s |   1.00× | `crc32fast::hash`   | 17.7 GB/s |
| `stringzilla::Hasher`, short words                           |  995 MB/s |   0.78× | `ahash::AHasher`    | 1.24 GB/s |
| `stringzilla::Hasher`, long lines                            | 14.2 GB/s |   0.80× | `crc32fast::Hasher` | 17.8 GB/s |
| `stringzilla::bytesum`, short words                          |  723 MB/s |   1.22× | `crc32fast::hash`   |  590 MB/s |
| `stringzilla::bytesum`, long lines                           | 23.9 GB/s |   1.35× | `crc32fast::hash`   | 17.7 GB/s |
| `stringzilla::Sha256::hash`, short words                     |  103 MB/s |   0.78× | `sha2::Sha256`      |  132 MB/s |
| `stringzilla::Sha256::hash`, long lines                      | 1.12 GB/s |   0.96× | `ring::SHA256`      | 1.16 GB/s |
| `stringzilla::sha256_multistate_update`, short words         |  228 MB/s |   1.73× | `sha2::Sha256`      |  132 MB/s |
| `stringzilla::sha256_multistate_update`, long lines          | 1.09 GB/s |   0.94× | `ring::SHA256`      | 1.16 GB/s |
| `stringzilla::sha256_multistate_update<sorted>`, short words |  206 MB/s |   1.56× | `sha2::Sha256`      |  132 MB/s |
| `stringzilla::sha256_multistate_update<sorted>`, long lines  | 3.16 GB/s |   2.72× | `ring::SHA256`      | 1.16 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `mmh3.hash32`, `cityhash.CityHash64`, `mmh3.hash64`, `mmh3.hash128`, `cityhash.CityHash128`, `google_crc32c.Checksum`, `blake3.blake3`.

| StringZilla                                |     Speed | Speedup | Alternative           |     Speed |
| :----------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.hash`, short words            |  307 MB/s |   1.04× | `xxhash.xxh3_64`      |  295 MB/s |
| `stringzilla.hash`, long lines             | 15.5 GB/s |   0.99× | `xxhash.xxh3_64`      | 15.6 GB/s |
| `stringzilla.Hasher`, short words          |  479 MB/s |   1.45× | `xxhash.xxh3_64`      |  329 MB/s |
| `stringzilla.Hasher`, long lines           | 12.9 GB/s |   0.99× | `xxhash.xxh3_64`      | 13.0 GB/s |
| `stringzilla.bytesum`, short words         |  334 MB/s |   2.09× | `google_crc32c.value` |  160 MB/s |
| `stringzilla.bytesum`, long lines          | 12.6 GB/s |   1.84× | `google_crc32c.value` | 6.84 GB/s |
| `stringzilla.Sha256`, short words          | 58.4 MB/s |   1.82× | `hashlib.sha256`      | 32.0 MB/s |
| `stringzilla.Sha256`, long lines           | 1.13 GB/s |   1.00× | `hashlib.sha256`      | 1.13 GB/s |
| `stringzilla.Sha256s`, short words         |  147 MB/s |   4.58× | `hashlib.sha256`      | 32.0 MB/s |
| `stringzilla.Sha256s`, long lines          | 1.09 GB/s |   0.96× | `hashlib.sha256`      | 1.13 GB/s |
| `stringzilla.Sha256s<sorted>`, short words |  103 MB/s |   3.21× | `hashlib.sha256`      | 32.0 MB/s |
| `stringzilla.Sha256s<sorted>`, long lines  | 2.86 GB/s |   2.53× | `hashlib.sha256`      | 1.13 GB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `std::DefaultHasher::hash_one`, `ahash::hash_one`, `xxh3::xxh3_64`, `wyhash::wyhash`, `murmurhash32::murmurhash3`, `std::DefaultHasher`, `foldhash::FoldHasher`, `blake3::hash`, `sha2::Sha256`.

| StringZilla                                                  |     Speed | Speedup | Alternative          |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla::hash`, short words                             | 1.18 GB/s |   0.88× | `foldhash::hash_one` | 1.34 GB/s |
| `stringzilla::hash`, long lines                              | 13.5 GB/s |   0.53× | `crc32fast::hash`    | 25.7 GB/s |
| `stringzilla::Hasher`, short words                           |  407 MB/s |   0.22× | `ahash::AHasher`     | 1.80 GB/s |
| `stringzilla::Hasher`, long lines                            | 2.38 GB/s |   0.09× | `crc32fast::Hasher`  | 25.9 GB/s |
| `stringzilla::bytesum`, short words                          | 1.69 GB/s |   2.65× | `crc32fast::hash`    |  652 MB/s |
| `stringzilla::bytesum`, long lines                           | 19.6 GB/s |   0.76× | `crc32fast::hash`    | 25.7 GB/s |
| `stringzilla::Sha256::hash`, short words                     | 78.2 MB/s |   0.65× | `ring::SHA256`       |  120 MB/s |
| `stringzilla::Sha256::hash`, long lines                      | 1.27 GB/s |   0.77× | `ring::SHA256`       | 1.64 GB/s |
| `stringzilla::sha256_multistate_update`, short words         |  109 MB/s |   0.91× | `ring::SHA256`       |  120 MB/s |
| `stringzilla::sha256_multistate_update`, long lines          | 1.39 GB/s |   0.84× | `ring::SHA256`       | 1.64 GB/s |
| `stringzilla::sha256_multistate_update<sorted>`, short words |  110 MB/s |   0.92× | `ring::SHA256`       |  120 MB/s |
| `stringzilla::sha256_multistate_update<sorted>`, long lines  | 2.66 GB/s |   1.62× | `ring::SHA256`       | 1.64 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `mmh3.hash32`, `mmh3.hash128`, `cityhash.CityHash128`, `google_crc32c.Checksum`, `mmh3.hash64`, `blake3.blake3`.

| StringZilla                                |     Speed | Speedup | Alternative           |     Speed |
| :----------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.hash`, short words            |  199 MB/s |   0.76× | `cityhash.CityHash64` |  262 MB/s |
| `stringzilla.hash`, long lines             | 12.1 GB/s |   0.71× | `xxhash.xxh3_64`      | 17.0 GB/s |
| `stringzilla.Hasher`, short words          |  238 MB/s |   1.15× | `xxhash.xxh3_64`      |  207 MB/s |
| `stringzilla.Hasher`, long lines           | 2.35 GB/s |   0.15× | `xxhash.xxh3_64`      | 16.0 GB/s |
| `stringzilla.bytesum`, short words         |  217 MB/s |   1.73× | `google_crc32c.value` |  125 MB/s |
| `stringzilla.bytesum`, long lines          | 17.5 GB/s |   1.22× | `google_crc32c.value` | 14.3 GB/s |
| `stringzilla.Sha256`, short words          | 45.1 MB/s |   1.75× | `hashlib.sha256`      | 25.7 MB/s |
| `stringzilla.Sha256`, long lines           | 1.23 GB/s |   0.83× | `hashlib.sha256`      | 1.48 GB/s |
| `stringzilla.Sha256s`, short words         | 84.1 MB/s |   3.27× | `hashlib.sha256`      | 25.7 MB/s |
| `stringzilla.Sha256s`, long lines          | 1.38 GB/s |   0.93× | `hashlib.sha256`      | 1.48 GB/s |
| `stringzilla.Sha256s<sorted>`, short words | 78.9 MB/s |   3.07× | `hashlib.sha256`      | 25.7 MB/s |
| `stringzilla.Sha256s<sorted>`, long lines  | 2.65 GB/s |   1.79× | `hashlib.sha256`      | 1.48 GB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `std::DefaultHasher::hash_one`, `ahash::hash_one`, `wyhash::wyhash`, `foldhash::hash_one`, `murmurhash32::murmurhash3`, `std::DefaultHasher`, `foldhash::FoldHasher`, `blake3::hash`, `ring::SHA256`.

| StringZilla                                                  |     Speed | Speedup | Alternative         |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :------------------ | --------: |
| `stringzilla::hash`, short words                             | 1.61 GB/s |   0.77× | `xxh3::xxh3_64`     | 2.10 GB/s |
| `stringzilla::hash`, long lines                              | 32.4 GB/s |   0.48× | `crc32fast::hash`   | 67.0 GB/s |
| `stringzilla::Hasher`, short words                           |  679 MB/s |   0.27× | `ahash::AHasher`    | 2.44 GB/s |
| `stringzilla::Hasher`, long lines                            | 5.30 GB/s |   0.08× | `crc32fast::Hasher` | 65.3 GB/s |
| `stringzilla::bytesum`, short words                          | 1.06 GB/s |   1.23× | `crc32fast::hash`   |  884 MB/s |
| `stringzilla::bytesum`, long lines                           | 27.6 GB/s |   0.41× | `crc32fast::hash`   | 67.0 GB/s |
| `stringzilla::Sha256::hash`, short words                     |  234 MB/s |   0.62× | `sha2::Sha256`      |  377 MB/s |
| `stringzilla::Sha256::hash`, long lines                      | 3.29 GB/s |   1.00× | `sha2::Sha256`      | 3.28 GB/s |
| `stringzilla::sha256_multistate_update`, short words         |  284 MB/s |   0.75× | `sha2::Sha256`      |  377 MB/s |
| `stringzilla::sha256_multistate_update`, long lines          | 2.05 GB/s |   0.62× | `sha2::Sha256`      | 3.28 GB/s |
| `stringzilla::sha256_multistate_update<sorted>`, short words |  387 MB/s |   1.02× | `sha2::Sha256`      |  377 MB/s |
| `stringzilla::sha256_multistate_update<sorted>`, long lines  | 4.07 GB/s |   1.24× | `sha2::Sha256`      | 3.28 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `mmh3.hash32`, `mmh3.hash64`, `mmh3.hash128`, `cityhash.CityHash128`, `google_crc32c.Checksum`, `blake3.blake3`.

| StringZilla                                |     Speed | Speedup | Alternative           |     Speed |
| :----------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.hash`, short words            |  361 MB/s |   0.68× | `cityhash.CityHash64` |  531 MB/s |
| `stringzilla.hash`, long lines             | 26.2 GB/s |   0.76× | `xxhash.xxh3_64`      | 34.3 GB/s |
| `stringzilla.Hasher`, short words          |  450 MB/s |   0.93× | `xxhash.xxh3_64`      |  484 MB/s |
| `stringzilla.Hasher`, long lines           | 5.24 GB/s |   0.30× | `xxhash.xxh3_64`      | 17.6 GB/s |
| `stringzilla.bytesum`, short words         |  415 MB/s |   1.71× | `google_crc32c.value` |  243 MB/s |
| `stringzilla.bytesum`, long lines          | 20.3 GB/s |   3.45× | `google_crc32c.value` | 5.89 GB/s |
| `stringzilla.Sha256`, short words          |  113 MB/s |   2.07× | `hashlib.sha256`      | 54.8 MB/s |
| `stringzilla.Sha256`, long lines           | 3.16 GB/s |   1.07× | `hashlib.sha256`      | 2.94 GB/s |
| `stringzilla.Sha256s`, short words         |  228 MB/s |   4.16× | `hashlib.sha256`      | 54.8 MB/s |
| `stringzilla.Sha256s`, long lines          | 2.10 GB/s |   0.71× | `hashlib.sha256`      | 2.94 GB/s |
| `stringzilla.Sha256s<sorted>`, short words |  258 MB/s |   4.71× | `hashlib.sha256`      | 54.8 MB/s |
| `stringzilla.Sha256s<sorted>`, long lines  | 4.09 GB/s |   1.39× | `hashlib.sha256`      | 2.94 GB/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `std::DefaultHasher::hash_one`, `wyhash::wyhash`, `foldhash::hash_one`, `murmurhash32::murmurhash3`, `cityhash::city_hash_64`, `std::DefaultHasher`, `foldhash::FoldHasher`, `crc32fast::Hasher`, `blake3::hash`, `ring::SHA256`.

| StringZilla                                                  |     Speed | Speedup | Alternative       |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :---------------- | --------: |
| `stringzilla::hash`, short words                             | 1.02 GB/s |   0.65× | `xxh3::xxh3_64`   | 1.57 GB/s |
| `stringzilla::hash`, long lines                              | 14.0 GB/s |   0.72× | `ahash::hash_one` | 19.3 GB/s |
| `stringzilla::Hasher`, short words                           |  512 MB/s |   0.26× | `ahash::AHasher`  | 1.92 GB/s |
| `stringzilla::Hasher`, long lines                            | 5.00 GB/s |   0.29× | `ahash::AHasher`  | 17.4 GB/s |
| `stringzilla::bytesum`, short words                          |  657 MB/s |   0.78× | `crc32fast::hash` |  840 MB/s |
| `stringzilla::bytesum`, long lines                           | 18.4 GB/s |   1.24× | `crc32fast::hash` | 14.8 GB/s |
| `stringzilla::Sha256::hash`, short words                     |  139 MB/s |   0.72× | `sha2::Sha256`    |  191 MB/s |
| `stringzilla::Sha256::hash`, long lines                      | 2.09 GB/s |   0.91× | `sha2::Sha256`    | 2.29 GB/s |
| `stringzilla::sha256_multistate_update`, short words         |  183 MB/s |   0.95× | `sha2::Sha256`    |  191 MB/s |
| `stringzilla::sha256_multistate_update`, long lines          |  770 MB/s |   0.33× | `sha2::Sha256`    | 2.29 GB/s |
| `stringzilla::sha256_multistate_update<sorted>`, short words |  190 MB/s |   0.99× | `sha2::Sha256`    |  191 MB/s |
| `stringzilla::sha256_multistate_update<sorted>`, long lines  | 1.91 GB/s |   0.83× | `sha2::Sha256`    | 2.29 GB/s |

> Measured December 11, 2026.

### Python

Also benchmarked: `mmh3.hash32`, `mmh3.hash64`, `mmh3.hash128`, `cityhash.CityHash128`, `google_crc32c.Checksum`, `blake3.blake3`.

| StringZilla                                |     Speed | Speedup | Alternative           |     Speed |
| :----------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.hash`, short words            |  307 MB/s |   0.81× | `cityhash.CityHash64` |  380 MB/s |
| `stringzilla.hash`, long lines             | 13.1 GB/s |   0.88× | `xxhash.xxh3_64`      | 14.9 GB/s |
| `stringzilla.Hasher`, short words          |  306 MB/s |   0.71× | `xxhash.xxh3_64`      |  432 MB/s |
| `stringzilla.Hasher`, long lines           | 4.57 GB/s |   0.36× | `xxhash.xxh3_64`      | 12.6 GB/s |
| `stringzilla.bytesum`, short words         |  298 MB/s |   1.40× | `google_crc32c.value` |  213 MB/s |
| `stringzilla.bytesum`, long lines          | 16.1 GB/s |   1.43× | `google_crc32c.value` | 11.3 GB/s |
| `stringzilla.Sha256`, short words          | 75.1 MB/s |   1.68× | `hashlib.sha256`      | 44.7 MB/s |
| `stringzilla.Sha256`, long lines           | 2.02 GB/s |   0.97× | `hashlib.sha256`      | 2.07 GB/s |
| `stringzilla.Sha256s`, short words         |  124 MB/s |   2.78× | `hashlib.sha256`      | 44.7 MB/s |
| `stringzilla.Sha256s`, long lines          |  777 MB/s |   0.37× | `hashlib.sha256`      | 2.07 GB/s |
| `stringzilla.Sha256s<sorted>`, short words |  120 MB/s |   2.70× | `hashlib.sha256`      | 44.7 MB/s |
| `stringzilla.Sha256s<sorted>`, long lines  | 1.89 GB/s |   0.92× | `hashlib.sha256`      | 2.07 GB/s |

> Measured December 11, 2026.

---

See the [top-level README](../README.md) for dataset information and replication instructions.
