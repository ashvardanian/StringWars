# Sequence Operations Benchmarks

Benchmarks for string collection operations like sorting across Rust and Python implementations.

## Overview

Rust has several Dataframe libraries, DBMS and Search engines that heavily rely on string sorting and intersections.
Those operations mostly are implemented using conventional algorithms:

- Comparison-based Quicksort or Mergesort for sorting.
- Hash-based or Tree-based algorithms for intersections.

Assuming the compares can be accelerated with SIMD and so can be the hash functions, StringZilla could already provide a performance boost in such applications, but starting with v4 it also provides specialized algorithms for sorting and intersections.
Those are directly compatible with arbitrary string-comparable collection types with a support of an indexed access to the elements.

The `argsort` and `sorted` rows sort whitespace-delimited words from the first 32 MB of `xlsum.csv` on a single core, in plain _byte order_ and in _Unicode case-folded_ order (where `ß` sorts as `ss`).
The tables fuse both index sorts and full sorts: `argsort` / `arg_sort` / `lexsort_to_indices` / `sort_indices` return only the index permutation, while `sort` / `sorted` / `sort_values` return the reordered sequence.
StringZilla's `argsort` writes that permutation into a caller-owned buffer — in Python a NumPy `out=` array — so it allocates nothing per call, and `Strs.sorted` hands back a reordered _view_ over the shared bytes instead of copying the strings.
Every engine builds its container outside the timed region and reuses its output buffer where the API allows.
Arrow, Polars, NumPy, pandas and cuDF take no output buffer, so their rows allocate a new index array or sorted column on every call; cuDF draws it from an RMM pool set up before the first series.
StringZilla's sort is always stable, so each competitor is configured for a stable sort where it exposes one: NumPy and pandas use `kind="stable"`, Rust's `std` uses the stable `sort_by_key` / `sort_by`, and Polars keeps `maintain_order` on in Rust — its Python `Series.sort` has no stability flag, so that row runs Polars' default order.
For the case-folded column every folding sort shares one comparator, StringZilla's `sz_utf8_uncased_order`, so the gap measures the sort algorithm rather than differing Unicode tables; in Python that comparator is reached through `functools.cmp_to_key`, whose per-element proxy dispatch dominates the `list.sort` row.
Among the rivals, only `std::sort_by_key` and `list.sort` sort in case-folded order, and `cudf.Series.sort_values` sorts on the GPU.

Every table reports single-core throughput in millions of string compares per second.
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `std::sort_by_key`, `arrow::lexsort_to_indices`, `polars::Series::sort`, `polars::Series::arg_sort`.

| StringZilla                                          |            Speed | Speedup | Alternative               |             Speed |
| :--------------------------------------------------- | ---------------: | ------: | :------------------------ | ----------------: |
| `stringzilla::argsort`, byte order                   | 306 M compares/s |   1.51× | `polars::DataFrame::sort` |  202 M compares/s |
| `stringzilla::argsort<uncased>`, Unicode case-folded | 134 M compares/s |   5.81× | `std::sort_by<uncased>`   | 23.0 M compares/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `list.sort`, `numpy.argsort`, `pandas.Series.sort_values`, `pyarrow.compute.sort_indices`, `polars.Series.arg_sort`.

| StringZilla                                                 |            Speed | Speedup | Alternative          |             Speed |
| :---------------------------------------------------------- | ---------------: | ------: | :------------------- | ----------------: |
| `stringzilla.Strings.argsort`, byte order                   | 288 M compares/s |   1.21× | `polars.Series.sort` |  238 M compares/s |
| `stringzilla.Strings.argsort<uncased>`, Unicode case-folded | 141 M compares/s |   12.6× | `list.sort<uncased>` | 11.2 M compares/s |
| `stringzilla.Strings.sorted`, byte order                    | 224 M compares/s |   0.94× | `polars.Series.sort` |  238 M compares/s |
| `stringzilla.Strings.sorted<uncased>`, Unicode case-folded  | 118 M compares/s |   10.6× | `list.sort<uncased>` | 11.2 M compares/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `std::sort_by_key`, `polars::Series::sort`, `polars::Series::arg_sort`, `polars::DataFrame::sort`.

| StringZilla                                          |            Speed | Speedup | Alternative                 |             Speed |
| :--------------------------------------------------- | ---------------: | ------: | :-------------------------- | ----------------: |
| `stringzilla::argsort`, byte order                   | 316 M compares/s |   1.28× | `arrow::lexsort_to_indices` |  246 M compares/s |
| `stringzilla::argsort<uncased>`, Unicode case-folded | 166 M compares/s |   5.46× | `std::sort_by<uncased>`     | 30.3 M compares/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `list.sort`, `numpy.argsort`, `pandas.Series.sort_values`, `pyarrow.compute.sort_indices`, `polars.Series.arg_sort`.

| StringZilla                                                 |            Speed | Speedup | Alternative          |             Speed |
| :---------------------------------------------------------- | ---------------: | ------: | :------------------- | ----------------: |
| `stringzilla.Strings.argsort`, byte order                   | 327 M compares/s |   1.33× | `polars.Series.sort` |  246 M compares/s |
| `stringzilla.Strings.argsort<uncased>`, Unicode case-folded | 173 M compares/s |   17.9× | `list.sort<uncased>` | 9.67 M compares/s |
| `stringzilla.Strings.sorted`, byte order                    | 282 M compares/s |   1.15× | `polars.Series.sort` |  246 M compares/s |
| `stringzilla.Strings.sorted<uncased>`, Unicode case-folded  | 160 M compares/s |   16.6× | `list.sort<uncased>` | 9.67 M compares/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `std::sort_by_key`, `polars::Series::sort`, `polars::Series::arg_sort`, `polars::DataFrame::sort`.

| StringZilla                                          |            Speed | Speedup | Alternative                 |             Speed |
| :--------------------------------------------------- | ---------------: | ------: | :-------------------------- | ----------------: |
| `stringzilla::argsort`, byte order                   | 626 M compares/s |   1.78× | `arrow::lexsort_to_indices` |  352 M compares/s |
| `stringzilla::argsort<uncased>`, Unicode case-folded | 308 M compares/s |   5.55× | `std::sort_by<uncased>`     | 55.5 M compares/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `list.sort`, `numpy.argsort`, `pandas.Series.sort_values`, `pyarrow.compute.sort_indices`, `polars.Series.arg_sort`.

| StringZilla                                                 |            Speed | Speedup | Alternative          |             Speed |
| :---------------------------------------------------------- | ---------------: | ------: | :------------------- | ----------------: |
| `stringzilla.Strings.argsort`, byte order                   | 645 M compares/s |   2.18× | `polars.Series.sort` |  296 M compares/s |
| `stringzilla.Strings.argsort<uncased>`, Unicode case-folded | 322 M compares/s |   14.3× | `list.sort<uncased>` | 22.5 M compares/s |
| `stringzilla.Strings.sorted`, byte order                    | 533 M compares/s |   1.80× | `polars.Series.sort` |  296 M compares/s |
| `stringzilla.Strings.sorted<uncased>`, Unicode case-folded  | 290 M compares/s |   12.9× | `list.sort<uncased>` | 22.5 M compares/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `std::sort_by_key`, `arrow::lexsort_to_indices`, `polars::Series::arg_sort`, `polars::DataFrame::sort`.

| StringZilla                                          |            Speed | Speedup | Alternative             |             Speed |
| :--------------------------------------------------- | ---------------: | ------: | :---------------------- | ----------------: |
| `stringzilla::argsort`, byte order                   | 354 M compares/s |   1.33× | `polars::Series::sort`  |  266 M compares/s |
| `stringzilla::argsort<uncased>`, Unicode case-folded | 190 M compares/s |   4.95× | `std::sort_by<uncased>` | 38.4 M compares/s |

> Measured December 11, 2026.

### Python

Also benchmarked: `list.sort`, `numpy.argsort`, `pandas.Series.sort_values`, `pyarrow.compute.sort_indices`, `polars.Series.arg_sort`.

| StringZilla                                                 |            Speed | Speedup | Alternative          |             Speed |
| :---------------------------------------------------------- | ---------------: | ------: | :------------------- | ----------------: |
| `stringzilla.Strings.argsort`, byte order                   | 392 M compares/s |   1.38× | `polars.Series.sort` |  283 M compares/s |
| `stringzilla.Strings.argsort<uncased>`, Unicode case-folded | 207 M compares/s |   11.5× | `list.sort<uncased>` | 18.0 M compares/s |
| `stringzilla.Strings.sorted`, byte order                    | 325 M compares/s |   1.15× | `polars.Series.sort` |  283 M compares/s |
| `stringzilla.Strings.sorted<uncased>`, Unicode case-folded  | 187 M compares/s |   10.4× | `list.sort<uncased>` | 18.0 M compares/s |

> Measured December 11, 2026.

---

See the [top-level README](../README.md) for dataset information and replication instructions.
