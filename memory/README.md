# Memory Benchmarks

Benchmarks for random byte generation, lookup-table transforms, and the fill, copy and move primitives, across Rust and Python implementations.

## Overview

Some of the most common operations in data processing are random generation and lookup tables.
That's true not only for strings but for any data type, and StringZilla has been extensively used in Image Processing and Bioinformatics for those purposes.

The `fill_random` and `random` rows generate random bytes.

The `lookup_inplace`, `lookup_in` and `translate` rows perform lookups in a precomputed table of 256 bytes.
The `StringsView::lookup_in`, `Strings.translate` and Arrow `take` rows map a whole column of tokens in one call, so they pay no per-token dispatch.

The `Strings::copy_in` and `stringzilla.Strings` rows copy every token into a matching slice of a second, non-overlapping arena — the `memcpy` pattern.
Together with the `BinaryArray` and `pyarrow.array` rows they gather a whole column into one tape of bytes and offsets in one call.

The `fill`, `copy` and `move_` rivals (`memset`, `memcpy` and `memmove` patterns, plus `zeroize::zeroize`) are benchmarked as listed, with no StringZilla row yet.

Every table reports single-core throughput in bytes per second, over whitespace-delimited words (_short words_) and newline-delimited lines (_long lines_).
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
The `serial code` alternative is a plain loop over the same bytes.
The Python short-word rows are `⋯` on every chip: 28 million per-token Python objects outgrew the 16 GB memory cap the runs were held to.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `rand_chacha::ChaCha20Rng`, `std::ptr::write_bytes`, `slice::fill`, `zeroize::zeroize`, `slice::copy_from_slice`, `std::ptr::copy_nonoverlapping`, `std::ptr::copy`, `slice::copy_within`, `getrandom::fill`.

| StringZilla                                        |     Speed | Speedup | Alternative                            |     Speed |
| :------------------------------------------------- | --------: | ------: | :------------------------------------- | --------: |
| `stringzilla::fill_random`, short words            |  776 MB/s |   1.30× | `rand_xoshiro::Xoshiro128Plus`         |  599 MB/s |
| `stringzilla::fill_random`, long lines             | 15.1 GB/s |   3.91× | `rand_xoshiro::Xoshiro128Plus`         | 3.85 GB/s |
| `stringzilla::lookup_inplace`, short words         |  585 MB/s |   0.80× | serial code                            |  728 MB/s |
| `stringzilla::lookup_inplace`, long lines          | 15.0 GB/s |   10.2× | serial code                            | 1.47 GB/s |
| `stringzilla::StringsView::lookup_in`, short words |  539 MB/s |   2.17× | `arrow::compute::take`                 |  249 MB/s |
| `stringzilla::StringsView::lookup_in`, long lines  | 1.52 GB/s |   6.73× | `arrow::compute::take`                 |  230 MB/s |
| `stringzilla::Strings::copy_in`, short words       |  434 MB/s |   1.13× | `arrow::BinaryArray::from_iter_values` |  384 MB/s |
| `stringzilla::Strings::copy_in`, long lines        | 1.52 GB/s |   3.62× | `arrow::BinaryArray::from_iter_values` |  431 MB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `opencv.LUT<new>`, `opencv.LUT<inplace>`, `numpy.indexing<new>`, `numpy.indexing<inplace>`, `numpy.take<new>`, `numpy.take<inplace>`, `pycryptodome.AES-CTR`, `numpy.Philox`.

| StringZilla                                   |     Speed | Speedup | Alternative            |     Speed |
| :-------------------------------------------- | --------: | ------: | :--------------------- | --------: |
| `stringzilla.fill_random`, short words        |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.fill_random`, long lines         | 20.9 GB/s |   7.98× | `numpy.PCG64`          | 2.62 GB/s |
| `stringzilla.random`, short words             |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.random`, long lines              | 35.6 GB/s |   13.6× | `numpy.PCG64`          | 2.62 GB/s |
| `stringzilla.translate<new>`, short words     |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<new>`, long lines      | 7.98 GB/s |   3.93× | `bytes.translate<new>` | 2.03 GB/s |
| `stringzilla.translate<inplace>`, short words |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<inplace>`, long lines  | 10.3 GB/s |   5.09× | `bytes.translate<new>` | 2.03 GB/s |
| `stringzilla.Strings.translate`, short words  |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings.translate`, long lines   | 1.72 GB/s |   0.89× | `pyarrow.compute.take` | 1.93 GB/s |
| `stringzilla.Strings`, short words            |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings`, long lines             | 1.37 GB/s |   0.46× | `pyarrow.array`        | 2.97 GB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `getrandom::fill`, `rand_chacha::ChaCha20Rng`, `std::ptr::write_bytes`, `slice::fill`, `zeroize::zeroize`, `slice::copy_from_slice`, `std::ptr::copy_nonoverlapping`, `std::ptr::copy`, `slice::copy_within`.

| StringZilla                                        |     Speed | Speedup | Alternative                            |     Speed |
| :------------------------------------------------- | --------: | ------: | :------------------------------------- | --------: |
| `stringzilla::fill_random`, short words            |  738 MB/s |   0.79× | `rand_xoshiro::Xoshiro128Plus`         |  932 MB/s |
| `stringzilla::fill_random`, long lines             | 22.3 GB/s |   5.01× | `rand_xoshiro::Xoshiro128Plus`         | 4.45 GB/s |
| `stringzilla::lookup_inplace`, short words         |  383 MB/s |   0.48× | serial code                            |  806 MB/s |
| `stringzilla::lookup_inplace`, long lines          | 7.58 GB/s |   2.94× | serial code                            | 2.58 GB/s |
| `stringzilla::StringsView::lookup_in`, short words |  636 MB/s |   0.38× | `arrow::compute::take`                 | 1.65 GB/s |
| `stringzilla::StringsView::lookup_in`, long lines  | 6.25 GB/s |   3.79× | `arrow::compute::take`                 | 1.65 GB/s |
| `stringzilla::Strings::copy_in`, short words       | 1.88 GB/s |   0.90× | `arrow::BinaryArray::from_iter_values` | 2.09 GB/s |
| `stringzilla::Strings::copy_in`, long lines        | 15.3 GB/s |   2.95× | `arrow::BinaryArray::from_iter_values` | 5.19 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `bytes.translate<new>`, `opencv.LUT<new>`, `numpy.indexing<new>`, `numpy.indexing<inplace>`, `numpy.take<new>`, `numpy.take<inplace>`, `numpy.PCG64`, `numpy.Philox`.

| StringZilla                                   |     Speed | Speedup | Alternative            |     Speed |
| :-------------------------------------------- | --------: | ------: | :--------------------- | --------: |
| `stringzilla.fill_random`, short words        |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.fill_random`, long lines         | 11.9 GB/s |   7.10× | `pycryptodome.AES-CTR` | 1.68 GB/s |
| `stringzilla.random`, short words             |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.random`, long lines              | 19.6 GB/s |   11.7× | `pycryptodome.AES-CTR` | 1.68 GB/s |
| `stringzilla.translate<new>`, short words     |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<new>`, long lines      | 5.93 GB/s |   2.23× | `opencv.LUT<inplace>`  | 2.66 GB/s |
| `stringzilla.translate<inplace>`, short words |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<inplace>`, long lines  | 5.83 GB/s |   2.19× | `opencv.LUT<inplace>`  | 2.66 GB/s |
| `stringzilla.Strings.translate`, short words  |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings.translate`, long lines   | 6.63 GB/s |   3.34× | `pyarrow.compute.take` | 1.98 GB/s |
| `stringzilla.Strings`, short words            |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings`, long lines             | 13.8 GB/s |   1.94× | `pyarrow.array`        | 7.13 GB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `rand_chacha::ChaCha20Rng`, `std::ptr::write_bytes`, `slice::fill`, `zeroize::zeroize`, `slice::copy_from_slice`, `std::ptr::copy_nonoverlapping`, `std::ptr::copy`, `slice::copy_within`, `getrandom::fill`.

| StringZilla                                        |     Speed | Speedup | Alternative                            |     Speed |
| :------------------------------------------------- | --------: | ------: | :------------------------------------- | --------: |
| `stringzilla::fill_random`, short words            |  947 MB/s |   0.85× | `rand_xoshiro::Xoshiro128Plus`         | 1.08 GB/s |
| `stringzilla::fill_random`, long lines             | 70.5 GB/s |   12.4× | `rand_xoshiro::Xoshiro128Plus`         | 5.67 GB/s |
| `stringzilla::lookup_inplace`, short words         |  578 MB/s |   0.49× | serial code                            | 1.15 GB/s |
| `stringzilla::lookup_inplace`, long lines          | 13.7 GB/s |   2.61× | serial code                            | 5.25 GB/s |
| `stringzilla::StringsView::lookup_in`, short words |  821 MB/s |   0.26× | `arrow::compute::take`                 | 3.10 GB/s |
| `stringzilla::StringsView::lookup_in`, long lines  | 13.7 GB/s |   4.35× | `arrow::compute::take`                 | 3.14 GB/s |
| `stringzilla::Strings::copy_in`, short words       | 1.01 GB/s |   0.91× | `arrow::BinaryArray::from_iter_values` | 1.12 GB/s |
| `stringzilla::Strings::copy_in`, long lines        | 40.5 GB/s |   2.25× | `arrow::BinaryArray::from_iter_values` | 18.0 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `bytes.translate<new>`, `opencv.LUT<new>`, `numpy.indexing<new>`, `numpy.indexing<inplace>`, `numpy.take<new>`, `numpy.take<inplace>`, `numpy.PCG64`, `numpy.Philox`.

| StringZilla                                   |     Speed | Speedup | Alternative            |     Speed |
| :-------------------------------------------- | --------: | ------: | :--------------------- | --------: |
| `stringzilla.fill_random`, short words        |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.fill_random`, long lines         | 25.6 GB/s |   5.89× | `pycryptodome.AES-CTR` | 4.35 GB/s |
| `stringzilla.random`, short words             |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.random`, long lines              | 47.0 GB/s |   10.8× | `pycryptodome.AES-CTR` | 4.35 GB/s |
| `stringzilla.translate<new>`, short words     |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<new>`, long lines      | 10.9 GB/s |   1.85× | `opencv.LUT<inplace>`  | 5.87 GB/s |
| `stringzilla.translate<inplace>`, short words |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<inplace>`, long lines  | 11.5 GB/s |   1.96× | `opencv.LUT<inplace>`  | 5.87 GB/s |
| `stringzilla.Strings.translate`, short words  |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings.translate`, long lines   | 14.0 GB/s |   2.70× | `pyarrow.compute.take` | 5.19 GB/s |
| `stringzilla.Strings`, short words            |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings`, long lines             | 28.8 GB/s |   1.91× | `pyarrow.array`        | 15.1 GB/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `getrandom::fill`, `rand_chacha::ChaCha20Rng`, `std::ptr::write_bytes`, `slice::fill`, `zeroize::zeroize`, `slice::copy_from_slice`, `std::ptr::copy_nonoverlapping`, `std::ptr::copy`, `slice::copy_within`.

| StringZilla                                        |     Speed | Speedup | Alternative                            |     Speed |
| :------------------------------------------------- | --------: | ------: | :------------------------------------- | --------: |
| `stringzilla::fill_random`, short words            |  717 MB/s |   0.84× | `rand_xoshiro::Xoshiro128Plus`         |  852 MB/s |
| `stringzilla::fill_random`, long lines             | 15.0 GB/s |   2.54× | `rand_xoshiro::Xoshiro128Plus`         | 5.90 GB/s |
| `stringzilla::lookup_inplace`, short words         |  498 MB/s |   0.49× | serial code                            | 0.98 GB/s |
| `stringzilla::lookup_inplace`, long lines          | 4.97 GB/s |   1.27× | serial code                            | 3.93 GB/s |
| `stringzilla::StringsView::lookup_in`, short words |  578 MB/s |   0.86× | `arrow::compute::take`                 |  672 MB/s |
| `stringzilla::StringsView::lookup_in`, long lines  | 2.19 GB/s |   3.73× | `arrow::compute::take`                 |  602 MB/s |
| `stringzilla::Strings::copy_in`, short words       |  851 MB/s |   1.15× | `arrow::BinaryArray::from_iter_values` |  741 MB/s |
| `stringzilla::Strings::copy_in`, long lines        | 2.72 GB/s |   2.79× | `arrow::BinaryArray::from_iter_values` |  997 MB/s |

> Measured December 11, 2026.

### Python

Also benchmarked: `opencv.LUT<new>`, `opencv.LUT<inplace>`, `numpy.indexing<new>`, `numpy.indexing<inplace>`, `numpy.take<new>`, `numpy.take<inplace>`, `pycryptodome.AES-CTR`, `numpy.Philox`.

| StringZilla                                   |     Speed | Speedup | Alternative            |     Speed |
| :-------------------------------------------- | --------: | ------: | :--------------------- | --------: |
| `stringzilla.fill_random`, short words        |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.fill_random`, long lines         | 18.9 GB/s |   5.64× | `numpy.PCG64`          | 3.36 GB/s |
| `stringzilla.random`, short words             |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.random`, long lines              | 33.0 GB/s |   9.82× | `numpy.PCG64`          | 3.36 GB/s |
| `stringzilla.translate<new>`, short words     |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<new>`, long lines      | 4.95 GB/s |   1.21× | `bytes.translate<new>` | 4.10 GB/s |
| `stringzilla.translate<inplace>`, short words |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.translate<inplace>`, long lines  | 4.91 GB/s |   1.20× | `bytes.translate<new>` | 4.10 GB/s |
| `stringzilla.Strings.translate`, short words  |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings.translate`, long lines   | 2.42 GB/s |   0.49× | `pyarrow.compute.take` | 4.94 GB/s |
| `stringzilla.Strings`, short words            |         ⋯ |       ⋯ | ⋯                      |         ⋯ |
| `stringzilla.Strings`, long lines             | 2.75 GB/s |   0.51× | `pyarrow.array`        | 5.44 GB/s |

> Measured December 11, 2026.

---

See the [top-level README](../README.md) for dataset information and replication instructions.
