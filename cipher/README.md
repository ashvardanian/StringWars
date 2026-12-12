# Encryption and Decryption Benchmarks

Benchmarks for encryption and decryption operations across Rust and Python implementations.

## Overview

These benchmarks compare ChaCha20-Poly1305 and AES-256-GCM AEAD throughput across different libraries.
Rust covers `ring`, `openssl`, `libsodium`, and `stringzilla`; Python covers `cryptography` (OpenSSL backend), `pynacl` (libsodium), `pycryptodome`, and `stringzilla`.
The `cryptography` and `ring`/`openssl` paths reach the same OpenSSL/AES-NI kernels, while `pycryptodome` pays a large per-message Python-object overhead that dominates on short lines.

Each Rust row seals and opens into a buffer sized before the timed loop, so the rows price the cipher rather than the allocator.
OpenSSL keys one `CipherCtx` per key and direction before the timed loop and resets only the IV per message, and `ring` and `libsodium` seal the corpus in place.
Their opening rows copy each ciphertext back first, since both open only in place and a pass would otherwise destroy its input.
The Python `pycryptodome` rows carry `<per-message key>`: its API builds a new cipher object, key schedule included, for every message.

StringZilla also contributes an AES-256-CTR row.
Counter mode is unauthenticated, so it is not comparable to the AEAD rows on security — it is the floor, the same AES round function without a tag to accumulate, and the gap to `stringzilla::aes256` is what GHASH costs.

The `encrypt_into` and `decrypt_into` rows seal and open one line at a time, and the `xor_into` rows are the symmetric counter-mode transform, so one row covers both directions.
Alternatives are restricted to the same cipher: AES-256-GCM rows race `ring::aes256gcm`, `openssl::aes256gcm` and `cryptography.AESGCM`, and the unauthenticated AES-256-CTR rows have no rival in this suite.

The `new` rows expand a 32-byte key, which is per-connection work rather than per-message, but at 100-byte lines it is a large share of the call.
StringZilla's GCM key derives eight Galois hash powers beyond the round-key schedule its CTR key stops at, which is the whole distance between those two rows.
`libsodium` only copies 32 bytes there, deferring expansion to the first message, so it is not an alternative.
The `Aes256CtrKey::new` row races nothing, as no rival here expands a bare AES-256-CTR key, and racing it against GCM setup would compare different work.

Every table reports single-core throughput in bytes per second, on lines of about 100 and about 1,000 bytes.
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `ring::chacha20poly1305`, `openssl::chacha20poly1305`, `openssl::aes256gcm`, `libsodium::chacha20poly1305_ietf`, `libsodium::xchacha20poly1305_ietf`.

| StringZilla                                                  |     Speed | Speedup | Alternative       |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :---------------- | --------: |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~100-byte lines   | 1.02 GB/s |   1.10× | `ring::aes256gcm` |  946 MB/s |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~1,000-byte lines | 4.89 GB/s |   1.10× | `ring::aes256gcm` | 4.45 GB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~100-byte lines   | 1.06 GB/s |   1.05× | `ring::aes256gcm` | 1.01 GB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~1,000-byte lines | 4.56 GB/s |   1.08× | `ring::aes256gcm` | 4.22 GB/s |
| `stringzilla::Aes256CtrKey::xor_into`, ~100-byte lines       | 2.92 GB/s |       – | –                 |         – |
| `stringzilla::Aes256CtrKey::xor_into`, ~1,000-byte lines     | 11.8 GB/s |       – | –                 |         – |
| `stringzilla::Aes256GcmKey::new`, 32-byte key                |  346 MB/s |   1.36× | `ring::aes256gcm` |  254 MB/s |
| `stringzilla::Aes256CtrKey::new`, 32-byte key                |  565 MB/s |       – | –                 |         – |

> Measured November 27, 2026.

### Python

Also benchmarked: `cryptography.ChaCha20Poly1305`, `pycryptodome.AES-GCM<per-message key>`, `pycryptodome.ChaCha20Poly1305<per-message key>`, `pynacl.chacha20poly1305_ietf`.

| StringZilla                                           |     Speed | Speedup | Alternative           |     Speed |
| :---------------------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.Aes256GcmKey.encrypt`, ~100-byte lines   |  638 MB/s |   2.54× | `cryptography.AESGCM` |  251 MB/s |
| `stringzilla.Aes256GcmKey.encrypt`, ~1,000-byte lines | 3.12 GB/s |   1.77× | `cryptography.AESGCM` | 1.77 GB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~100-byte lines   |  697 MB/s |   2.97× | `cryptography.AESGCM` |  235 MB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~1,000-byte lines | 3.82 GB/s |   2.07× | `cryptography.AESGCM` | 1.84 GB/s |
| `stringzilla.Aes256CtrKey.xor`, ~100-byte lines       | 1.72 GB/s |       – | –                     |         – |
| `stringzilla.Aes256CtrKey.xor`, ~1,000-byte lines     | 6.88 GB/s |       – | –                     |         – |
| `stringzilla.Aes256GcmKey`, 32-byte key               |  119 MB/s |   2.61× | `cryptography.AESGCM` | 45.7 MB/s |
| `stringzilla.Aes256CtrKey`, 32-byte key               |  181 MB/s |       – | –                     |         – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `ring::chacha20poly1305`, `openssl::chacha20poly1305`, `libsodium::chacha20poly1305_ietf`, `libsodium::xchacha20poly1305_ietf`.

| StringZilla                                                  |     Speed | Speedup | Alternative          |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~100-byte lines   |  422 MB/s |   0.53× | `ring::aes256gcm`    |  790 MB/s |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~1,000-byte lines |  604 MB/s |   0.20× | `ring::aes256gcm`    | 2.94 GB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~100-byte lines   |  695 MB/s |   0.90× | `ring::aes256gcm`    |  771 MB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~1,000-byte lines | 1.14 GB/s |   0.38× | `openssl::aes256gcm` | 2.99 GB/s |
| `stringzilla::Aes256CtrKey::xor_into`, ~100-byte lines       | 1.89 GB/s |       – | –                    |         – |
| `stringzilla::Aes256CtrKey::xor_into`, ~1,000-byte lines     | 3.06 GB/s |       – | –                    |         – |
| `stringzilla::Aes256GcmKey::new`, 32-byte key                |  113 MB/s |   0.53× | `ring::aes256gcm`    |  211 MB/s |
| `stringzilla::Aes256CtrKey::new`, 32-byte key                |  168 MB/s |       – | –                    |         – |

> Measured November 27, 2026.

### Python

Also benchmarked: `cryptography.ChaCha20Poly1305`, `pycryptodome.AES-GCM<per-message key>`, `pycryptodome.ChaCha20Poly1305<per-message key>`, `pynacl.chacha20poly1305_ietf`.

| StringZilla                                           |     Speed | Speedup | Alternative           |     Speed |
| :---------------------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.Aes256GcmKey.encrypt`, ~100-byte lines   |  297 MB/s |   1.89× | `cryptography.AESGCM` |  157 MB/s |
| `stringzilla.Aes256GcmKey.encrypt`, ~1,000-byte lines |  553 MB/s |   0.49× | `cryptography.AESGCM` | 1.11 GB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~100-byte lines   |  422 MB/s |   2.50× | `cryptography.AESGCM` |  169 MB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~1,000-byte lines | 0.98 GB/s |   0.84× | `cryptography.AESGCM` | 1.17 GB/s |
| `stringzilla.Aes256CtrKey.xor`, ~100-byte lines       |  913 MB/s |       – | –                     |         – |
| `stringzilla.Aes256CtrKey.xor`, ~1,000-byte lines     | 2.38 GB/s |       – | –                     |         – |
| `stringzilla.Aes256GcmKey`, 32-byte key               | 44.9 MB/s |   1.28× | `cryptography.AESGCM` | 35.1 MB/s |
| `stringzilla.Aes256CtrKey`, 32-byte key               | 65.7 MB/s |       – | –                     |         – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `ring::chacha20poly1305`, `openssl::chacha20poly1305`, `libsodium::chacha20poly1305_ietf`, `libsodium::xchacha20poly1305_ietf`.

| StringZilla                                                  |     Speed | Speedup | Alternative          |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~100-byte lines   | 1.89 GB/s |   0.93× | `ring::aes256gcm`    | 2.04 GB/s |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~1,000-byte lines | 5.62 GB/s |   0.84× | `openssl::aes256gcm` | 6.66 GB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~100-byte lines   | 2.40 GB/s |   1.21× | `ring::aes256gcm`    | 1.98 GB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~1,000-byte lines | 6.81 GB/s |   1.02× | `openssl::aes256gcm` | 6.67 GB/s |
| `stringzilla::Aes256CtrKey::xor_into`, ~100-byte lines       | 8.24 GB/s |       – | –                    |         – |
| `stringzilla::Aes256CtrKey::xor_into`, ~1,000-byte lines     | 14.2 GB/s |       – | –                    |         – |
| `stringzilla::Aes256GcmKey::new`, 32-byte key                |  403 MB/s |   1.01× | `ring::aes256gcm`    |  397 MB/s |
| `stringzilla::Aes256CtrKey::new`, 32-byte key                | 1.54 GB/s |       – | –                    |         – |

> Measured November 27, 2026.

### Python

Also benchmarked: `cryptography.ChaCha20Poly1305`, `pycryptodome.AES-GCM<per-message key>`, `pycryptodome.ChaCha20Poly1305<per-message key>`, `pynacl.chacha20poly1305_ietf`.

| StringZilla                                           |     Speed | Speedup | Alternative           |     Speed |
| :---------------------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.Aes256GcmKey.encrypt`, ~100-byte lines   |  965 MB/s |   2.34× | `cryptography.AESGCM` |  411 MB/s |
| `stringzilla.Aes256GcmKey.encrypt`, ~1,000-byte lines | 4.67 GB/s |   1.66× | `cryptography.AESGCM` | 2.81 GB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~100-byte lines   | 1.05 GB/s |   2.63× | `cryptography.AESGCM` |  409 MB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~1,000-byte lines | 5.23 GB/s |   1.87× | `cryptography.AESGCM` | 2.79 GB/s |
| `stringzilla.Aes256CtrKey.xor`, ~100-byte lines       | 2.27 GB/s |       – | –                     |         – |
| `stringzilla.Aes256CtrKey.xor`, ~1,000-byte lines     | 9.09 GB/s |       – | –                     |         – |
| `stringzilla.Aes256GcmKey`, 32-byte key               |  150 MB/s |   2.25× | `cryptography.AESGCM` | 66.6 MB/s |
| `stringzilla.Aes256CtrKey`, 32-byte key               |  284 MB/s |       – | –                     |         – |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `ring::chacha20poly1305`, `openssl::chacha20poly1305`, `openssl::aes256gcm`, `libsodium::chacha20poly1305_ietf`, `libsodium::xchacha20poly1305_ietf`.

| StringZilla                                                  |     Speed | Speedup | Alternative       |     Speed |
| :----------------------------------------------------------- | --------: | ------: | :---------------- | --------: |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~100-byte lines   | 1.68 GB/s |   1.23× | `ring::aes256gcm` | 1.36 GB/s |
| `stringzilla::Aes256GcmKey::encrypt_into`, ~1,000-byte lines | 3.60 GB/s |   0.56× | `ring::aes256gcm` | 6.40 GB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~100-byte lines   | 1.90 GB/s |   1.31× | `ring::aes256gcm` | 1.45 GB/s |
| `stringzilla::Aes256GcmKey::decrypt_into`, ~1,000-byte lines | 4.35 GB/s |   1.07× | `ring::aes256gcm` | 4.07 GB/s |
| `stringzilla::Aes256CtrKey::xor_into`, ~100-byte lines       | 6.19 GB/s |       – | –                 |         – |
| `stringzilla::Aes256CtrKey::xor_into`, ~1,000-byte lines     | 7.43 GB/s |       – | –                 |         – |
| `stringzilla::Aes256GcmKey::new`, 32-byte key                |  386 MB/s |   1.04× | `ring::aes256gcm` |  371 MB/s |
| `stringzilla::Aes256CtrKey::new`, 32-byte key                |  741 MB/s |       – | –                 |         – |

> Measured December 11, 2026.

### Python

Also benchmarked: `cryptography.ChaCha20Poly1305`, `pycryptodome.AES-GCM<per-message key>`, `pycryptodome.ChaCha20Poly1305<per-message key>`, `pynacl.chacha20poly1305_ietf`.

| StringZilla                                           |     Speed | Speedup | Alternative           |     Speed |
| :---------------------------------------------------- | --------: | ------: | :-------------------- | --------: |
| `stringzilla.Aes256GcmKey.encrypt`, ~100-byte lines   |  860 MB/s |   3.12× | `cryptography.AESGCM` |  276 MB/s |
| `stringzilla.Aes256GcmKey.encrypt`, ~1,000-byte lines | 2.72 GB/s |   1.47× | `cryptography.AESGCM` | 1.84 GB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~100-byte lines   |  941 MB/s |   3.35× | `cryptography.AESGCM` |  281 MB/s |
| `stringzilla.Aes256GcmKey.decrypt`, ~1,000-byte lines | 3.04 GB/s |   1.67× | `cryptography.AESGCM` | 1.82 GB/s |
| `stringzilla.Aes256CtrKey.xor`, ~100-byte lines       | 1.82 GB/s |       – | –                     |         – |
| `stringzilla.Aes256CtrKey.xor`, ~1,000-byte lines     | 5.32 GB/s |       – | –                     |         – |
| `stringzilla.Aes256GcmKey`, 32-byte key               |  134 MB/s |   2.89× | `cryptography.AESGCM` | 46.6 MB/s |
| `stringzilla.Aes256CtrKey`, 32-byte key               |  211 MB/s |       – | –                     |         – |

> Measured December 11, 2026.

---

See the [top-level README](../README.md) for dataset information and replication instructions.
