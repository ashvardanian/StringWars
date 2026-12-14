# Similarity Scoring Benchmarks

Benchmarks for Levenshtein edit distances across Rust and Python implementations, including CPU and GPU variants.

## Overview

Edit Distance calculation is a common component of Search Engines, Data Cleaning, and Natural Language Processing, as well as in Bioinformatics.
It's a computationally expensive operation, generally implemented using dynamic programming, with a quadratic time complexity upper bound.

Performance is measured in MCUPS (Million Cell Updates Per Second).
Every table keeps the prefix the harness prints, where 1 GCUPS is 10³ MCUPS and 1 TCUPS is 10⁶ MCUPS.
Both harnesses (`bench.rs` and `bench.py`) score an all-pairs cross-product: a side × side matrix of disjoint query and candidate batches, where each axis is round(√(`STRINGWARS_BATCH_PER_CORE` × cores)).
A CPU core and a GPU streaming-multiprocessor (SM) each count as one core, so CPU rows run one core and the GPU rows feed the 188× Nvidia SM120 device a batch sized across all its SMs.
MCUPS is the aggregate cell-update count over the whole matrix divided by the wall-clock time.

Datasets:

- __acgt_100 / acgt_1k__ — uniform synthetic DNA, lines of ~100 and ~1,000 bytes (~100 bytes is also the canonical protein-domain length).
- __XLSum words / lines__ — highly non-uniform multilingual text: ~5-byte word tokens and ~3.2 KB article lines.

The synthetic-DNA and word runs use `STRINGWARS_BATCH_PER_CORE=16384` (single-core side 128, GPU side 1,755 across 188 SMs), since the `batch_per_core = 256` default of `stringwars.toml` left the GPU launch-bound at a tenth of its throughput and word pairs too small to time on one core.
The ~3.2 KB XLSum-lines run keeps the default of 256 (single-core side 16) because each line-vs-line pair carries ~1,000× more cells than a word pair.

The `LevenshteinEngine::distances<Bytes>` rows score unit-cost Levenshtein distance over bytes, and the `<Runes>` rows over UTF-8 codepoints.
Every CPU table reports single-core MCUPS, GCUPS or TCUPS.
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
Byte-level StringZilla rows race the byte-level rivals and the UTF-8 rows race the character-level ones.
`cudf.edit_distance` scores aligned pairs rather than a matrix, so its row lays the GPU rows' side × side cross-product out as aligned pairs on the device, checks it against StringZilla's rune distances, and times the call up to a device synchronize.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `bio::levenshtein`.

| StringZilla                                                     |      Speed | Speedup | Alternative                     |      Speed |
| :-------------------------------------------------------------- | ---------: | ------: | :------------------------------ | ---------: |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 100B   |  107 GCUPS |   12.5× | `rapidfuzz::levenshtein<Bytes>` | 8.52 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 1KB    |  170 GCUPS |   7.46× | `rapidfuzz::levenshtein<Bytes>` | 22.8 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum words | 17.4 GCUPS |   6.66× | `rapidfuzz::levenshtein<Bytes>` | 2.61 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum lines | 69.6 GCUPS |   3.63× | `rapidfuzz::levenshtein<Bytes>` | 19.1 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 100B   | 73.9 GCUPS |   9.02× | `rapidfuzz::levenshtein<Chars>` | 8.19 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 1KB    |  159 GCUPS |   7.18× | `rapidfuzz::levenshtein<Chars>` | 22.1 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum words | 3.34 GCUPS |   6.95× | `strsim::levenshtein<Chars>`    |  481 MCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum lines | 79.1 GCUPS |   4.27× | `rapidfuzz::levenshtein<Chars>` | 18.5 GCUPS |

> Measured November 27, 2026.

### Python

Also benchmarked: `jellyfish.levenshtein_distance`, `editdistance.eval`, `nltk.edit_distance`.

| StringZilla                                                   |      Speed | Speedup | Alternative                      |      Speed |
| :------------------------------------------------------------ | ---------: | ------: | :------------------------------- | ---------: |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 100B   |  107 GCUPS |   18.6× | `polyleven.levenshtein`          | 5.78 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 1KB    |  171 GCUPS |   8.46× | `edlib.align`                    | 20.2 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum words | 17.1 GCUPS |   14.2× | `polyleven.levenshtein`          | 1.20 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum lines | 69.7 GCUPS |   3.59× | `polyleven.levenshtein`          | 19.4 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 100B   | 73.7 GCUPS |   8.01× | `rapidfuzz.Levenshtein.distance` | 9.20 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 1KB    |  159 GCUPS |   5.18× | `rapidfuzz.Levenshtein.distance` | 30.7 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum words | 3.34 GCUPS |   8.25× | `rapidfuzz.Levenshtein.distance` |  405 MCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum lines | 79.5 GCUPS |   2.91× | `Levenshtein.distance`           | 27.3 GCUPS |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `bio::levenshtein`.

| StringZilla                                                     |      Speed | Speedup | Alternative                     |      Speed |
| :-------------------------------------------------------------- | ---------: | ------: | :------------------------------ | ---------: |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 100B   | 23.9 GCUPS |   3.44× | `rapidfuzz::levenshtein<Bytes>` | 6.95 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 1KB    | 39.6 GCUPS |   2.41× | `rapidfuzz::levenshtein<Bytes>` | 16.4 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum words | 3.43 GCUPS |   1.81× | `rapidfuzz::levenshtein<Bytes>` | 1.89 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum lines | 17.5 GCUPS |   1.22× | `rapidfuzz::levenshtein<Bytes>` | 14.4 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 100B   | 21.7 GCUPS |   3.37× | `rapidfuzz::levenshtein<Chars>` | 6.45 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 1KB    | 38.8 GCUPS |   2.38× | `rapidfuzz::levenshtein<Chars>` | 16.3 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum words | 1.40 GCUPS |   2.97× | `strsim::levenshtein<Chars>`    |  472 MCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum lines | 19.6 GCUPS |   1.33× | `rapidfuzz::levenshtein<Chars>` | 14.7 GCUPS |

> Measured November 27, 2026.

### Python

Also benchmarked: `Levenshtein.distance`, `jellyfish.levenshtein_distance`, `editdistance.eval`, `nltk.edit_distance`.

| StringZilla                                                   |      Speed | Speedup | Alternative                      |      Speed |
| :------------------------------------------------------------ | ---------: | ------: | :------------------------------- | ---------: |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 100B   | 24.1 GCUPS |   3.31× | `polyleven.levenshtein`          | 7.27 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 1KB    | 39.5 GCUPS |   2.50× | `edlib.align`                    | 15.8 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum words | 3.45 GCUPS |   3.07× | `polyleven.levenshtein`          | 1.12 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum lines | 17.6 GCUPS |   0.78× | `polyleven.levenshtein`          | 22.5 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 100B   | 21.8 GCUPS |   2.65× | `rapidfuzz.Levenshtein.distance` | 8.19 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 1KB    | 38.8 GCUPS |   1.52× | `rapidfuzz.Levenshtein.distance` | 25.5 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum words | 1.40 GCUPS |   3.76× | `rapidfuzz.Levenshtein.distance` |  372 MCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum lines | 19.6 GCUPS |   0.84× | `rapidfuzz.Levenshtein.distance` | 23.4 GCUPS |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `bio::levenshtein`.

| StringZilla                                                     |       Speed | Speedup | Alternative                     |      Speed |
| :-------------------------------------------------------------- | ----------: | ------: | :------------------------------ | ---------: |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 100B   |  56.0 GCUPS |   3.90× | `rapidfuzz::levenshtein<Bytes>` | 14.4 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 1KB    | 100.0 GCUPS |   3.06× | `rapidfuzz::levenshtein<Bytes>` | 32.6 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum words |  7.60 GCUPS |   2.64× | `rapidfuzz::levenshtein<Bytes>` | 2.88 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum lines |  44.0 GCUPS |   1.71× | `rapidfuzz::levenshtein<Bytes>` | 25.7 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 100B   |  50.0 GCUPS |   3.93× | `rapidfuzz::levenshtein<Chars>` | 12.7 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 1KB    |  97.6 GCUPS |   3.03× | `rapidfuzz::levenshtein<Chars>` | 32.2 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum words |  3.01 GCUPS |   4.02× | `strsim::levenshtein<Chars>`    |  748 MCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum lines |  49.2 GCUPS |   1.90× | `rapidfuzz::levenshtein<Chars>` | 25.9 GCUPS |

> Measured November 27, 2026.

### Python

Also benchmarked: `jellyfish.levenshtein_distance`, `editdistance.eval`, `nltk.edit_distance`.

| StringZilla                                                   |      Speed | Speedup | Alternative                      |      Speed |
| :------------------------------------------------------------ | ---------: | ------: | :------------------------------- | ---------: |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 100B   | 56.0 GCUPS |   4.07× | `polyleven.levenshtein`          | 13.8 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 1KB    |  100 GCUPS |   3.13× | `edlib.align`                    | 32.1 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum words | 7.55 GCUPS |   3.62× | `polyleven.levenshtein`          | 2.09 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum lines | 44.1 GCUPS |   1.34× | `polyleven.levenshtein`          | 33.0 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 100B   | 49.5 GCUPS |   3.24× | `rapidfuzz.Levenshtein.distance` | 15.3 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 1KB    | 97.3 GCUPS |   2.45× | `rapidfuzz.Levenshtein.distance` | 39.7 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum words | 3.00 GCUPS |   5.48× | `rapidfuzz.Levenshtein.distance` |  548 MCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum lines | 48.9 GCUPS |   1.51× | `Levenshtein.distance`           | 32.3 GCUPS |

> Measured November 27, 2026.

---

See the [top-level README](../README.md) for dataset information and replication instructions.
## Intel Core i9-13950HX

### Rust

Also benchmarked: `bio::levenshtein`.

| StringZilla                                                     |      Speed | Speedup | Alternative                     |      Speed |
| :-------------------------------------------------------------- | ---------: | ------: | :------------------------------ | ---------: |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 100B   | 81.8 GCUPS |   7.07× | `rapidfuzz::levenshtein<Bytes>` | 11.6 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 1KB    |  111 GCUPS |   3.61× | `rapidfuzz::levenshtein<Bytes>` | 30.8 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum words | 8.73 GCUPS |   2.61× | `rapidfuzz::levenshtein<Bytes>` | 3.35 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum lines | 76.6 GCUPS |   2.98× | `rapidfuzz::levenshtein<Bytes>` | 25.7 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 100B   | 67.8 GCUPS |   6.51× | `rapidfuzz::levenshtein<Chars>` | 10.4 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 1KB    |  109 GCUPS |   3.65× | `rapidfuzz::levenshtein<Chars>` | 29.9 GCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum words | 3.57 GCUPS |   5.21× | `strsim::levenshtein<Chars>`    |  685 MCUPS |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum lines | 76.2 GCUPS |   3.00× | `rapidfuzz::levenshtein<Chars>` | 25.4 GCUPS |

> Measured December 11, 2026.

### Python

Also benchmarked: `jellyfish.levenshtein_distance`, `editdistance.eval`, `nltk.edit_distance`.

| StringZilla                                                   |      Speed | Speedup | Alternative                      |      Speed |
| :------------------------------------------------------------ | ---------: | ------: | :------------------------------- | ---------: |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 100B   | 81.8 GCUPS |   10.7× | `polyleven.levenshtein`          | 7.65 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 1KB    |  111 GCUPS |   3.99× | `edlib.align`                    | 27.8 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum words | 8.73 GCUPS |   5.13× | `polyleven.levenshtein`          | 1.70 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum lines | 75.4 GCUPS |   3.00× | `polyleven.levenshtein`          | 25.2 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 100B   | 67.5 GCUPS |   5.67× | `rapidfuzz.Levenshtein.distance` | 11.9 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 1KB    |  109 GCUPS |   2.65× | `Levenshtein.distance`           | 41.1 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum words | 3.54 GCUPS |   6.60× | `rapidfuzz.Levenshtein.distance` |  536 MCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum lines | 75.5 GCUPS |   2.04× | `Levenshtein.distance`           | 37.0 GCUPS |

> Measured December 11, 2026.

## 188× Nvidia SM120

### Rust

| StringZilla                                                     |      Speed | Speedup | Alternative | Speed |
| :-------------------------------------------------------------- | ---------: | ------: | :---------- | ----: |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 100B   | 34.9 TCUPS |       – | –           |     – |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum words |  925 GCUPS |       – | –           |     – |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 100B   | 26.7 TCUPS |       – | –           |     – |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum words |  436 GCUPS |       – | –           |     – |

> Measured December 14, 2026.

### Python

| StringZilla                                                   |      Speed | Speedup | Alternative          |      Speed |
| :------------------------------------------------------------ | ---------: | ------: | :------------------- | ---------: |
| `stringzilla.LevenshteinEngine.distances<bytes>`, ACGT 100B   | 33.8 TCUPS |   57.5× | `cudf.edit_distance` |  588 GCUPS |
| `stringzilla.LevenshteinEngine.distances<bytes>`, XLSum words |  878 GCUPS |   95.3× | `cudf.edit_distance` | 9.22 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, ACGT 100B   | 26.8 TCUPS |   45.5× | `cudf.edit_distance` |  588 GCUPS |
| `stringzilla.LevenshteinEngine.distances<runes>`, XLSum words |  443 GCUPS |   48.1× | `cudf.edit_distance` | 9.22 GCUPS |

> Measured December 14, 2026.

## 20× Apple M5 Pro GPU

### Rust

The Apple GPU rows run the SM120 datasets and batch sizes on Metal 4.

| StringZilla                                                     |      Speed | Speedup | Alternative | Speed |
| :-------------------------------------------------------------- | ---------: | ------: | :---------- | ----: |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, ACGT 100B   | 3.29 TCUPS |       – | –           |     – |
| `stringzilla::LevenshteinEngine::distances<Bytes>`, XLSum words | 98.3 GCUPS |       – | –           |     – |
| `stringzilla::LevenshteinEngine::distances<Runes>`, ACGT 100B   | 2.75 TCUPS |       – | –           |     – |
| `stringzilla::LevenshteinEngine::distances<Runes>`, XLSum words | 17.6 GCUPS |       – | –           |     – |

> Measured November 27, 2026.

