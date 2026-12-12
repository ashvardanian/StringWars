# Window Overlap Benchmarks

Benchmarks for the exact N-gram overlap between short texts, across CPU and GPU implementations.

## Overview

In large-scale retrieval workloads a common technique is to compare variable-length messy strings by the byte windows they share.
`NgramsEngine::overlaps` scores, for every query, candidate and N-gram width, the share of the query's distinct byte windows that the candidate holds, each counted once.
It scores the first `STRINGWARS_BATCH_PER_CORE` documents as queries against every document as a candidate.

- `serial::window_overlap` and `sklearn.CountVectorizer` compute the same shares exactly, the latter as the sparse product `Q × Cᵀ` of binary query and candidate windows over the query's distinct window count, both checked against the engine before timing.
- `cudf.Series.str.jaccard_index<aligned>` scores the same pairs laid out as aligned rows, since it has no cross product, and it scores __Jaccard over distinct character windows__, a different normalization, so only its zero pattern is checked against the engine and it is not an alternative.

Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
Every table reports single-core throughput.

## Intel Xeon6 Granite Rapids

### Rust

| StringZilla                                            |     Speed | Speedup | Alternative              |    Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------- | -------: |
| `stringzilla::NgramsEngine::overlaps`, ~100-byte lines | 1.00 MB/s |   8.09× | `serial::window_overlap` | 126 KB/s |

> Measured November 27, 2026.

### Python

| StringZilla                                          |     Speed | Speedup | Alternative               |     Speed |
| :--------------------------------------------------- | --------: | ------: | :------------------------ | --------: |
| `stringzilla.NgramsEngine.overlaps`, ~100-byte lines | 1.03 MB/s |   0.66× | `sklearn.CountVectorizer` | 1.55 MB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

| StringZilla                                            |     Speed | Speedup | Alternative              |     Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------- | --------: |
| `stringzilla::NgramsEngine::overlaps`, ~100-byte lines | 1.15 MB/s |   13.4× | `serial::window_overlap` | 88.3 KB/s |

> Measured November 27, 2026.

### Python

| StringZilla                                          |     Speed | Speedup | Alternative               |     Speed |
| :--------------------------------------------------- | --------: | ------: | :------------------------ | --------: |
| `stringzilla.NgramsEngine.overlaps`, ~100-byte lines | 1.14 MB/s |   0.89× | `sklearn.CountVectorizer` | 1.29 MB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

| StringZilla                                            |     Speed | Speedup | Alternative              |    Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------- | -------: |
| `stringzilla::NgramsEngine::overlaps`, ~100-byte lines | 1.81 MB/s |   9.64× | `serial::window_overlap` | 192 KB/s |

> Measured November 27, 2026.

### Python

| StringZilla                                          |     Speed | Speedup | Alternative               |     Speed |
| :--------------------------------------------------- | --------: | ------: | :------------------------ | --------: |
| `stringzilla.NgramsEngine.overlaps`, ~100-byte lines | 1.81 MB/s |   0.67× | `sklearn.CountVectorizer` | 2.69 MB/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

| StringZilla                                            |     Speed | Speedup | Alternative              |    Speed |
| :----------------------------------------------------- | --------: | ------: | :----------------------- | -------: |
| `stringzilla::NgramsEngine::overlaps`, ~100-byte lines | 1.33 MB/s |   8.42× | `serial::window_overlap` | 161 KB/s |

> Measured December 11, 2026.

### Python

| StringZilla                                          |     Speed | Speedup | Alternative               |     Speed |
| :--------------------------------------------------- | --------: | ------: | :------------------------ | --------: |
| `stringzilla.NgramsEngine.overlaps`, ~100-byte lines | 1.31 MB/s |   0.64× | `sklearn.CountVectorizer` | 2.04 MB/s |

> Measured December 11, 2026.

## 188× Nvidia SM120

### Rust

| StringZilla                                            |     Speed | Speedup | Alternative | Speed |
| :----------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla::NgramsEngine::overlaps`, ~100-byte lines | 51.7 MB/s |       – | –           |     – |

> Measured November 27, 2026.

### Python

Also benchmarked: `cudf.Series.str.jaccard_index<aligned>`.

| StringZilla                                          |     Speed | Speedup | Alternative | Speed |
| :--------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla.NgramsEngine.overlaps`, ~100-byte lines | 50.4 MB/s |       – | –           |     – |

> Measured November 27, 2026.

## 20× Apple M5 Pro GPU

### Rust

The Apple GPU rows run the SM120 datasets and batch sizes on Metal 4.

| StringZilla                                            |     Speed | Speedup | Alternative | Speed |
| :----------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla::NgramsEngine::overlaps`, ~100-byte lines | 5.38 MB/s |       – | –           |     – |

> Measured November 29, 2026.

### Python

| StringZilla                                          |     Speed | Speedup | Alternative | Speed |
| :--------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla.NgramsEngine.overlaps`, ~100-byte lines | 5.53 MB/s |       – | –           |     – |

> Measured November 29, 2026.

## Datasets

`acgt_100` stays the default: it is what the tables above were measured on, and the serial reference bounds the working set to 1 MB.
Its lines are random, so they hold no near-duplicates, and overlap scores over it mostly measure noise.
For real near-duplicates, point `STRINGWARS_DATASET` at the corpus below; like the others, it does not ship with the repository.

- `data/core-deduplication/train.jsonl`: the [CORE deduplication dataset](https://huggingface.co/datasets/pinecone/core-2020-05-10-deduplication) of scholarly articles with labelled near-duplicate versions, one JSON record per line, from `https://huggingface.co/datasets/pinecone/core-2020-05-10-deduplication/resolve/main/train.jsonl` at 203,599,780 bytes. The labelled pairs are spread across the file, so a 1 MB working set holds few of them.

---

See the [top-level README](../README.md) for dataset information and replication instructions.
