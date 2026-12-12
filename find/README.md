# Substring and Byte-Set Search Benchmarks

Benchmarks for substring search and character-set matching across Rust and Python implementations.

Substring search is one of the most common operations in text processing, and one of the slowest.
Most of the time, programmers don't think about replacing the `str::find` method, as it's already expected to be optimized.
In many languages it's offloaded to the C standard library [`memmem`](https://man7.org/linux/man-pages/man3/memmem.3.html) or [`strstr`](https://en.cppreference.com/w/c/string/byte/strstr) for `NULL`-terminated strings.
The C standard library is, however, also implemented by humans, and a better solution can be created.

Interestingly, the reverse order search, the `rfind` rows, is almost never implemented in SIMD, assuming fewer people ever need it.
Still, those are provided by StringZilla mostly for parsing tasks and feature parity.

The `find_byteset` and `find_first_of` rows search for a set of characters.
StringWars takes a few representative examples of various character sets that appear in real parsing or string validation tasks:

- tabulation characters, like `\n\r\v\f`;
- HTML and XML markup characters, like `</>&'\"=[]`;
- numeric characters, like `0123456789`.

It's common in such cases, to pre-construct some library-specific filter-object or Finite State Machine (FSM) to search for a set of characters.
Once that object is constructed, all of its inclusions in each token (word or line) are counted.

Every table reports single-core throughput in bytes per second, for queries over whitespace-delimited words (_short words_) and newline-delimited lines (_long lines_).
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `std::str::find`, `std::str::rfind`, `aho_corasick::find_iter`.

| StringZilla                              |     Speed | Speedup | Alternative          |     Speed |
| :--------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla::find`, short words         | 12.1 GB/s |   1.39× | `memmem::Finder`     | 8.68 GB/s |
| `stringzilla::find`, long lines          | 17.8 GB/s |   1.15× | `memmem::find`       | 15.5 GB/s |
| `stringzilla::rfind`, short words        | 11.0 GB/s |   4.75× | `memmem::FinderRev`  | 2.31 GB/s |
| `stringzilla::rfind`, long lines         | 14.2 GB/s |   3.81× | `memmem::rfind`      | 3.72 GB/s |
| `stringzilla::find_byteset`, short words | 1.12 GB/s |   1.09× | `bstr::find_byteset` | 1.03 GB/s |
| `stringzilla::find_byteset`, long lines  | 7.30 GB/s |   1.39× | `regex::find_iter`   | 5.26 GB/s |

> Measured November 27, 2026.

### Python

| StringZilla                                     |     Speed | Speedup | Alternative          |     Speed |
| :---------------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla.String.find`, short words          | 3.77 GB/s |   5.74× | `pyahocorasick.iter` |  672 MB/s |
| `stringzilla.String.find`, long lines           | 17.8 GB/s |   9.49× | `str.find`           | 1.87 GB/s |
| `stringzilla.String.rfind`, short words         | 3.21 GB/s |   2.77× | `str.rfind`          | 1.16 GB/s |
| `stringzilla.String.rfind`, long lines          | 14.6 GB/s |   5.38× | `str.rfind`          | 2.71 GB/s |
| `stringzilla.String.find_first_of`, short words | 2.28 GB/s |   4.88× | `re.finditer`        |  479 MB/s |
| `stringzilla.String.find_first_of`, long lines  | 2.37 GB/s |   6.54× | `re.finditer`        |  371 MB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `memmem::find`, `memmem::rfind`, `std::str::rfind`, `aho_corasick::find_iter`.

| StringZilla                              |     Speed | Speedup | Alternative          |     Speed |
| :--------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla::find`, short words         | 9.32 GB/s |   0.83× | `memmem::Finder`     | 11.2 GB/s |
| `stringzilla::find`, long lines          | 13.4 GB/s |   0.69× | `std::str::find`     | 19.3 GB/s |
| `stringzilla::rfind`, short words        | 9.10 GB/s |   3.52× | `memmem::FinderRev`  | 2.59 GB/s |
| `stringzilla::rfind`, long lines         | 14.8 GB/s |   4.30× | `memmem::FinderRev`  | 3.45 GB/s |
| `stringzilla::find_byteset`, short words | 1.38 GB/s |   1.66× | `bstr::find_byteset` |  851 MB/s |
| `stringzilla::find_byteset`, long lines  | 7.11 GB/s |   1.36× | `regex::find_iter`   | 5.24 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `pyahocorasick.iter`.

| StringZilla                                     |     Speed | Speedup | Alternative   |     Speed |
| :---------------------------------------------- | --------: | ------: | :------------ | --------: |
| `stringzilla.String.find`, short words          | 2.48 GB/s |   1.89× | `str.find`    | 1.31 GB/s |
| `stringzilla.String.find`, long lines           | 13.4 GB/s |   2.64× | `str.find`    | 5.09 GB/s |
| `stringzilla.String.rfind`, short words         | 2.11 GB/s |   1.80× | `str.rfind`   | 1.17 GB/s |
| `stringzilla.String.rfind`, long lines          | 14.9 GB/s |   6.93× | `str.rfind`   | 2.16 GB/s |
| `stringzilla.String.find_first_of`, short words | 1.51 GB/s |   3.88× | `re.finditer` |  400 MB/s |
| `stringzilla.String.find_first_of`, long lines  | 1.69 GB/s |   5.10× | `re.finditer` |  339 MB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `memmem::find`, `std::str::find`, `memmem::rfind`, `std::str::rfind`, `aho_corasick::find_iter`.

| StringZilla                              |     Speed | Speedup | Alternative          |     Speed |
| :--------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla::find`, short words         | 17.5 GB/s |   0.80× | `memmem::Finder`     | 21.9 GB/s |
| `stringzilla::find`, long lines          | 22.1 GB/s |   0.46× | `memmem::Finder`     | 48.4 GB/s |
| `stringzilla::rfind`, short words        | 17.3 GB/s |   3.99× | `memmem::FinderRev`  | 4.34 GB/s |
| `stringzilla::rfind`, long lines         | 31.0 GB/s |   4.85× | `memmem::FinderRev`  | 6.38 GB/s |
| `stringzilla::find_byteset`, short words | 1.32 GB/s |   0.89× | `bstr::find_byteset` | 1.47 GB/s |
| `stringzilla::find_byteset`, long lines  | 12.0 GB/s |   1.20× | `regex::find_iter`   | 9.96 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `pyahocorasick.iter`.

| StringZilla                                     |     Speed | Speedup | Alternative   |     Speed |
| :---------------------------------------------- | --------: | ------: | :------------ | --------: |
| `stringzilla.String.find`, short words          | 6.09 GB/s |   2.57× | `str.find`    | 2.37 GB/s |
| `stringzilla.String.find`, long lines           | 22.1 GB/s |   1.26× | `str.find`    | 17.6 GB/s |
| `stringzilla.String.rfind`, short words         | 4.94 GB/s |   2.32× | `str.rfind`   | 2.13 GB/s |
| `stringzilla.String.rfind`, long lines          | 30.9 GB/s |   7.75× | `str.rfind`   | 3.99 GB/s |
| `stringzilla.String.find_first_of`, short words | 3.76 GB/s |   5.22× | `re.finditer` |  736 MB/s |
| `stringzilla.String.find_first_of`, long lines  | 4.11 GB/s |   6.86× | `re.finditer` |  613 MB/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `memmem::find`, `std::str::find`, `memmem::rfind`, `aho_corasick::find_iter`.

| StringZilla                              |     Speed | Speedup | Alternative          |     Speed |
| :--------------------------------------- | --------: | ------: | :------------------- | --------: |
| `stringzilla::find`, short words         | 11.7 GB/s |   0.95× | `memmem::Finder`     | 12.4 GB/s |
| `stringzilla::find`, long lines          | 14.1 GB/s |   0.86× | `memmem::Finder`     | 16.3 GB/s |
| `stringzilla::rfind`, short words        | 11.2 GB/s |   3.54× | `memmem::FinderRev`  | 3.17 GB/s |
| `stringzilla::rfind`, long lines         | 12.7 GB/s |   2.60× | `std::str::rfind`    | 4.90 GB/s |
| `stringzilla::find_byteset`, short words |  771 MB/s |   0.59× | `bstr::find_byteset` | 1.28 GB/s |
| `stringzilla::find_byteset`, long lines  | 10.2 GB/s |   1.32× | `regex::find_iter`   | 7.72 GB/s |

> Measured December 11, 2026.

### Python

Also benchmarked: `pyahocorasick.iter`.

| StringZilla                                     |     Speed | Speedup | Alternative   |     Speed |
| :---------------------------------------------- | --------: | ------: | :------------ | --------: |
| `stringzilla.String.find`, short words          | 4.24 GB/s |   2.15× | `str.find`    | 1.97 GB/s |
| `stringzilla.String.find`, long lines           | 18.2 GB/s |   5.69× | `str.find`    | 3.19 GB/s |
| `stringzilla.String.rfind`, short words         | 3.64 GB/s |   1.79× | `str.rfind`   | 2.04 GB/s |
| `stringzilla.String.rfind`, long lines          | 16.1 GB/s |   3.94× | `str.rfind`   | 4.09 GB/s |
| `stringzilla.String.find_first_of`, short words | 2.67 GB/s |   4.72× | `re.finditer` |  580 MB/s |
| `stringzilla.String.find_first_of`, long lines  | 3.08 GB/s |   6.71× | `re.finditer` |  469 MB/s |

> Measured December 11, 2026.

---

See the [top-level README](../README.md) for dataset information and replication instructions.
