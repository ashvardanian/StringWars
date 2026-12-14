# Multi-Pattern Search Benchmarks

Benchmarks for matching a __whole dictionary of needles__ against a __whole collection of documents__ in one pass — the workhorse of log scanning, protocol dispatch, content filtering, and signature matching.

## Overview

Every engine here is an Aho-Corasick automaton compiled once from the needle set and reused across every later call, so the dictionary is paid for outside the measured loop.
What separates them is the automaton's memory layout and what the walk is allowed to report.

- `stringzilla::Substrings` splits a goto-completed automaton into a dense 256-wide row per frequently-visited state and a double array for the rest, so a step is one load with no failure-following at runtime. It runs across a slice of CPU cores or a CUDA GPU, advancing many documents concurrently rather than making any single document faster.
- `aho-corasick` is the reference Rust implementation, benchmarked as a dense `DFA` and as a `ContiguousNFA` — the two ends of the same speed-for-memory trade the tier split makes internally.
- `daachorse` is a double-array Aho-Corasick, the direct analog of our cold tier on its own.
- `regex` over an alternation of escaped literals is the baseline most people actually write, and its literal prefilters make it a real competitor rather than a strawman.
- `pyahocorasick` and `ahocorasick_rs` are the Python side's C and Rust automata.
- `bm25`, `bm25s`, `rank_bm25`, `sklearn.TfidfVectorizer` and `cuml.TfidfVectorizer` are index-then-query scorers, present in the scoring group only. `rank_bm25` is the most installed of them, `TfidfVectorizer` is the TF-IDF reference rather than a BM25, and cuML is its GPU counterpart. No comparable GPU BM25 library exists.

Throughput is reported in __MB/s of document bytes consumed__, the rate at which the automaton advances over the corpus; the tables below come from the shared harness, which counts megabytes in powers of two.
CPU rows are single-core.
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
Rows are named by vocabulary slice and operation, and a row is left out where StringZilla's kernel was never measured.

## Methodology

Each table fixes one input shape: `xlsum.csv` split into lines as documents, searched with one slice of that corpus's own frequency-ordered vocabulary as the dictionary.
The vocabulary is whitespace-cut words of 3 to 32 bytes, with every term occurring once and the most frequent one percent dropped; slices are taken by term count, so the frequent and the rare slice of the same percentage hold the same number of needles and differ only in byte totals, since Zipf makes frequent terms short and their automata correspondingly shallower.
This is the recipe `bench/substrings.cpp` uses inside StringZilla, so these numbers sit beside the cross-backend tables in `include/stringzilla/substrings/README.md` rather than floating free.

Each table below fixes one vocabulary slice, so a row is an engine and a column is the question asked of it.

Five operations are measured.
__Count__ tallies every overlapping match.
__Cover__ resolves a leftmost-longest cover, which is a different walk and should not be differenced against counting.
__Find__ materializes every overlapping match rather than tallying it, which is where output bandwidth starts to show.
__Replace__ rewrites every document, substituting each needle with itself so the output stays the size of the input and the cell measures the rewrite rather than an expansion factor.
__BM25__ reduces each document to one float, weighting every needle uniformly, so each slice heading doubles as a query size.

Two framing rules, without which the table lies.

__The head-to-head rows are single-core.__
Every rival is single-threaded and CPU-only, so the multi-core and GPU runs are what the engine adds, not what it beats them by, and the tables keep only the single-core CPU rows and the GPU rows.

__Scoring is scan versus index.__
`bm25`, `bm25s`, `rank_bm25` and `sklearn.TfidfVectorizer` tokenize the corpus and build an inverted index once, then answer many queries against it; `stringzilla::Substrings` scans raw bytes against a fixed dictionary and builds nothing per query.
Build and query are therefore separate rows, and a query rate is only meaningful once the build above it has been paid for.
A scan and an index query do different work, so the BM25 rows of the tables carry no alternative and no speedup.
The regime this engine is for is a corpus seen once — a firehose being filtered, or a candidate set handed over by a first-stage retriever — where the index does not exist yet and building it is the whole cost.

Uncased matching is not benchmarked here.
`aho-corasick`'s `ascii_case_insensitive` folds ASCII only, while `stringzilla::Substrings` applies full Unicode case folding to both sides of the comparison, so the two solve different problems.
The cross-backend uncased numbers live in StringZilla's own tables.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `aho_corasick::find_overlapping_iter<ContiguousNFA>`, `aho_corasick::find_iter<LeftmostLongest>`, `regex::find_iter`, `bm25::Scorer::build`, `bm25::Scorer::matches`.

| StringZilla                                                           |     Speed | Speedup | Alternative                                |     Speed |
| :-------------------------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% count       |  458 MB/s |   2.82× | `aho_corasick::find_overlapping_iter<DFA>` |  163 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% cover       |  277 MB/s |   1.76× | `daachorse::leftmost_find_iter`            |  157 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 1% find          |  359 MB/s |   2.78× | `aho_corasick::find_overlapping_iter`      |  129 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 1% replace    |  224 MB/s |   1.87× | `aho_corasick::replace_all_with_bytes`     |  120 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 1% BM25   |  330 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% count      |  121 MB/s |   0.99× | `daachorse::find_overlapping_iter`         |  122 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% cover      | 66.7 MB/s |   0.48× | `daachorse::leftmost_find_iter`            |  140 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 10% find         | 88.3 MB/s |   1.15× | `aho_corasick::find_overlapping_iter`      | 76.5 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 10% replace   | 52.4 MB/s |   0.91× | `aho_corasick::replace_all_with_bytes`     | 57.4 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 10% BM25  | 68.3 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% count      | 3.48 GB/s |   2.57× | `daachorse::find_overlapping_iter`         | 1.35 GB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% cover      | 2.69 GB/s |   2.01× | `daachorse::leftmost_find_iter`            | 1.34 GB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 1% find         | 3.19 GB/s |   6.09× | `aho_corasick::find_overlapping_iter`      |  537 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 1% replace   | 2.06 GB/s |   4.23× | `aho_corasick::replace_all_with_bytes`     |  499 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 1% BM25  | 2.25 GB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% count     |  278 MB/s |   1.03× | `daachorse::find_overlapping_iter`         |  271 MB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% cover     |  207 MB/s |   0.77× | `daachorse::leftmost_find_iter`            |  268 MB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 10% find        |  238 MB/s |   1.28× | `aho_corasick::find_overlapping_iter`      |  186 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 10% replace  |  182 MB/s |   1.19× | `aho_corasick::replace_all_with_bytes`     |  153 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 10% BM25 |  201 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary count      | 63.3 MB/s |   1.21× | `daachorse::find_overlapping_iter`         | 52.2 MB/s |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary cover      | 28.9 MB/s |   0.44× | `daachorse::leftmost_find_iter`            | 65.2 MB/s |
| `stringzilla::SubstringsEngine::find`, entire vocabulary find         | 42.4 MB/s |   1.34× | `aho_corasick::find_overlapping_iter`      | 31.6 MB/s |
| `stringzilla::SubstringsEngine::replace`, entire vocabulary replace   | 22.6 MB/s |   0.92× | `aho_corasick::replace_all_with_bytes`     | 24.7 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, entire vocabulary BM25  | 29.8 MB/s |       – | –                                          |         – |

> Measured November 27, 2026.

### Python

Also benchmarked: `pyahocorasick.Automaton.iter`.

| StringZilla                                                         |     Speed | Speedup | Alternative                                               |     Speed |
| :------------------------------------------------------------------ | --------: | ------: | :-------------------------------------------------------- | --------: |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% count       |  463 MB/s |   4.91× | `ahocorasick_rs.find_matches_as_indexes`                  | 94.4 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% cover       |  283 MB/s |   2.88× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 98.3 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 1% find          |  364 MB/s |   3.74× | `ahocorasick_rs.find_matches_as_indexes`                  | 97.5 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 1% replace    |  244 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 1% BM25   |  352 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% count      |  123 MB/s |   2.47× | `ahocorasick_rs.find_matches_as_indexes`                  | 49.7 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% cover      | 65.9 MB/s |   1.23× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 53.5 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 10% find         | 87.8 MB/s |   1.81× | `ahocorasick_rs.find_matches_as_indexes`                  | 48.6 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 10% replace   | 57.9 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 10% BM25  | 77.0 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% count      | 3.49 GB/s |   11.5× | `ahocorasick_rs.find_matches_as_indexes`                  |  309 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% cover      | 2.72 GB/s |   8.95× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  311 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 1% find         | 3.15 GB/s |   10.9× | `ahocorasick_rs.find_matches_as_indexes`                  |  297 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 1% replace   | 2.15 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 1% BM25  | 2.72 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% count     |  286 MB/s |   2.30× | `ahocorasick_rs.find_matches_as_indexes`                  |  125 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% cover     |  207 MB/s |   1.62× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  128 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 10% find        |  238 MB/s |   1.82× | `ahocorasick_rs.find_matches_as_indexes`                  |  131 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 10% replace  |  187 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 10% BM25 |  222 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary count      | 64.8 MB/s |   3.03× | `ahocorasick_rs.find_matches_as_indexes`                  | 21.4 MB/s |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary cover      | 27.6 MB/s |   1.05× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 26.3 MB/s |
| `stringzilla.SubstringsEngine.find`, entire vocabulary find         | 43.0 MB/s |   2.02× | `ahocorasick_rs.find_matches_as_indexes`                  | 21.3 MB/s |
| `stringzilla.SubstringsEngine.replace`, entire vocabulary replace   | 23.6 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, entire vocabulary BM25  | 33.8 MB/s |       – | –                                                         |         – |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `aho_corasick::find_overlapping_iter<ContiguousNFA>`, `aho_corasick::find_iter<LeftmostLongest>`, `regex::find_iter`, `bm25::Scorer::build`, `bm25::Scorer::matches`.

| StringZilla                                                           |     Speed | Speedup | Alternative                                |     Speed |
| :-------------------------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% count       |  545 MB/s |   1.91× | `aho_corasick::find_overlapping_iter<DFA>` |  285 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% cover       |  332 MB/s |   2.33× | `daachorse::leftmost_find_iter`            |  142 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 1% find          |  402 MB/s |   2.88× | `aho_corasick::find_overlapping_iter`      |  139 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 1% replace    |  300 MB/s |   2.22× | `aho_corasick::replace_all_with_bytes`     |  135 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 1% BM25   |  369 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% count      |  198 MB/s |   1.38× | `daachorse::find_overlapping_iter`         |  143 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% cover      | 98.0 MB/s |   0.65× | `daachorse::leftmost_find_iter`            |  151 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 10% find         |  133 MB/s |   1.36× | `aho_corasick::find_overlapping_iter`      | 97.9 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 10% replace   | 87.7 MB/s |   0.96× | `aho_corasick::replace_all_with_bytes`     | 91.5 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 10% BM25  |  111 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% count      | 3.24 GB/s |   2.42× | `daachorse::find_overlapping_iter`         | 1.34 GB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% cover      | 2.80 GB/s |   2.07× | `daachorse::leftmost_find_iter`            | 1.35 GB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 1% find         | 2.94 GB/s |   6.76× | `aho_corasick::find_overlapping_iter`      |  446 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 1% replace   | 2.30 GB/s |   5.27× | `aho_corasick::replace_all_with_bytes`     |  448 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 1% BM25  | 2.33 GB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% count     |  506 MB/s |   1.45× | `daachorse::find_overlapping_iter`         |  350 MB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% cover     |  333 MB/s |   0.99× | `daachorse::leftmost_find_iter`            |  338 MB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 10% find        |  377 MB/s |   1.77× | `aho_corasick::find_overlapping_iter`      |  213 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 10% replace  |  309 MB/s |   1.60× | `aho_corasick::replace_all_with_bytes`     |  193 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 10% BM25 |  351 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary count      |  137 MB/s |   1.46× | `daachorse::find_overlapping_iter`         | 94.3 MB/s |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary cover      | 49.5 MB/s |   0.45× | `daachorse::leftmost_find_iter`            |  110 MB/s |
| `stringzilla::SubstringsEngine::find`, entire vocabulary find         | 75.7 MB/s |   1.30× | `aho_corasick::find_overlapping_iter`      | 58.1 MB/s |
| `stringzilla::SubstringsEngine::replace`, entire vocabulary replace   | 40.4 MB/s |   0.76× | `aho_corasick::replace_all_with_bytes`     | 52.8 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, entire vocabulary BM25  | 52.0 MB/s |       – | –                                          |         – |

> Measured November 27, 2026.

### Python

Also benchmarked: `pyahocorasick.Automaton.iter`, `rank_bm25.BM25Okapi`, `bm25s.BM25.retrieve`, `sklearn.TfidfVectorizer.transform`, `bm25s.BM25.index`, `sklearn.TfidfVectorizer.fit`, `rank_bm25.get_scores`.

| StringZilla                                                         |     Speed | Speedup | Alternative                                               |     Speed |
| :------------------------------------------------------------------ | --------: | ------: | :-------------------------------------------------------- | --------: |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% count       |  543 MB/s |   5.28× | `ahocorasick_rs.find_matches_as_indexes`                  |  103 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% cover       |  327 MB/s |   3.13× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  105 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 1% find          |  404 MB/s |   3.92× | `ahocorasick_rs.find_matches_as_indexes`                  |  103 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 1% replace    |  306 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 1% BM25   |  372 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% count      |  197 MB/s |   3.41× | `ahocorasick_rs.find_matches_as_indexes`                  | 57.8 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% cover      | 97.7 MB/s |   1.49× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 65.3 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 10% find         |  132 MB/s |   2.27× | `ahocorasick_rs.find_matches_as_indexes`                  | 58.1 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 10% replace   | 90.4 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 10% BM25  |  111 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% count      | 3.28 GB/s |   12.5× | `ahocorasick_rs.find_matches_as_indexes`                  |  268 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% cover      | 2.79 GB/s |   10.4× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  276 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 1% find         | 3.01 GB/s |   11.5× | `ahocorasick_rs.find_matches_as_indexes`                  |  269 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 1% replace   | 2.35 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 1% BM25  | 2.33 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% count     |  508 MB/s |   3.61× | `ahocorasick_rs.find_matches_as_indexes`                  |  141 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% cover     |  336 MB/s |   2.39× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  141 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 10% find        |  382 MB/s |   2.71× | `ahocorasick_rs.find_matches_as_indexes`                  |  141 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 10% replace  |  316 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 10% BM25 |  350 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary count      |  137 MB/s |   4.31× | `ahocorasick_rs.find_matches_as_indexes`                  | 31.8 MB/s |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary cover      | 49.3 MB/s |   1.09× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 45.3 MB/s |
| `stringzilla.SubstringsEngine.find`, entire vocabulary find         | 74.8 MB/s |   2.36× | `ahocorasick_rs.find_matches_as_indexes`                  | 31.7 MB/s |
| `stringzilla.SubstringsEngine.replace`, entire vocabulary replace   | 43.4 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, entire vocabulary BM25  | 55.2 MB/s |       – | –                                                         |         – |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `aho_corasick::find_overlapping_iter<ContiguousNFA>`, `aho_corasick::find_iter<LeftmostLongest>`, `regex::find_iter`, `bm25::Scorer::build`, `bm25::Scorer::matches`.

| StringZilla                                                           |     Speed | Speedup | Alternative                                |     Speed |
| :-------------------------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% count       |  974 MB/s |   2.04× | `aho_corasick::find_overlapping_iter<DFA>` |  477 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% cover       |  513 MB/s |   2.35× | `daachorse::leftmost_find_iter`            |  218 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 1% find          |  695 MB/s |   3.33× | `aho_corasick::find_overlapping_iter`      |  209 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 1% replace    |  443 MB/s |   2.32× | `aho_corasick::replace_all_with_bytes`     |  191 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 1% BM25   |  620 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% count      |  318 MB/s |   1.63× | `daachorse::find_overlapping_iter`         |  195 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% cover      |  152 MB/s |   0.69× | `daachorse::leftmost_find_iter`            |  219 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 10% find         |  198 MB/s |   1.24× | `aho_corasick::find_overlapping_iter`      |  160 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 10% replace   |  132 MB/s |   0.99× | `aho_corasick::replace_all_with_bytes`     |  134 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 10% BM25  |  171 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% count      | 6.84 GB/s |   3.81× | `daachorse::find_overlapping_iter`         | 1.79 GB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% cover      | 5.31 GB/s |   2.98× | `daachorse::leftmost_find_iter`            | 1.78 GB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 1% find         | 6.03 GB/s |   7.49× | `aho_corasick::find_overlapping_iter`      |  824 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 1% replace   | 4.70 GB/s |   5.49× | `aho_corasick::replace_all_with_bytes`     |  878 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 1% BM25  | 4.63 GB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% count     |  854 MB/s |   1.76× | `daachorse::find_overlapping_iter`         |  486 MB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% cover     |  506 MB/s |   1.01× | `daachorse::leftmost_find_iter`            |  502 MB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 10% find        |  589 MB/s |   1.66× | `aho_corasick::find_overlapping_iter`      |  354 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 10% replace  |  459 MB/s |   1.49× | `aho_corasick::replace_all_with_bytes`     |  307 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 10% BM25 |  529 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary count      |  221 MB/s |   1.47× | `daachorse::find_overlapping_iter`         |  151 MB/s |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary cover      | 73.2 MB/s |   0.38× | `daachorse::leftmost_find_iter`            |  195 MB/s |
| `stringzilla::SubstringsEngine::find`, entire vocabulary find         |  113 MB/s |   1.08× | `aho_corasick::find_overlapping_iter`      |  105 MB/s |
| `stringzilla::SubstringsEngine::replace`, entire vocabulary replace   | 58.1 MB/s |   0.79× | `aho_corasick::replace_all_with_bytes`     | 73.2 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, entire vocabulary BM25  | 70.0 MB/s |       – | –                                          |         – |

> Measured November 27, 2026.

### Python

Also benchmarked: `pyahocorasick.Automaton.iter`, `bm25s.BM25.index`, `rank_bm25.BM25Okapi`, `sklearn.TfidfVectorizer.fit`, `bm25s.BM25.retrieve`, `sklearn.TfidfVectorizer.transform`, `rank_bm25.get_scores`.

| StringZilla                                                         |     Speed | Speedup | Alternative                                               |     Speed |
| :------------------------------------------------------------------ | --------: | ------: | :-------------------------------------------------------- | --------: |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% count       |  921 MB/s |   6.35× | `ahocorasick_rs.find_matches_as_indexes`                  |  145 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% cover       |  483 MB/s |   3.34× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  145 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 1% find          |  657 MB/s |   4.50× | `ahocorasick_rs.find_matches_as_indexes`                  |  146 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 1% replace    |  449 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 1% BM25   |  639 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% count      |  315 MB/s |   3.14× | `ahocorasick_rs.find_matches_as_indexes`                  |  100 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% cover      |  153 MB/s |   1.36× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  113 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 10% find         |  197 MB/s |   1.93× | `ahocorasick_rs.find_matches_as_indexes`                  |  102 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 10% replace   |  133 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 10% BM25  |  173 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% count      | 6.88 GB/s |   15.9× | `ahocorasick_rs.find_matches_as_indexes`                  |  444 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% cover      | 5.31 GB/s |   12.0× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  454 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 1% find         | 6.11 GB/s |   14.1× | `ahocorasick_rs.find_matches_as_indexes`                  |  443 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 1% replace   | 4.72 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 1% BM25  | 4.88 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% count     |  850 MB/s |   3.60× | `ahocorasick_rs.find_matches_as_indexes`                  |  236 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% cover     |  504 MB/s |   2.15× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  234 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 10% find        |  583 MB/s |   2.47× | `ahocorasick_rs.find_matches_as_indexes`                  |  236 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 10% replace  |  460 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 10% BM25 |  545 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary count      |  223 MB/s |   3.84× | `ahocorasick_rs.find_matches_as_indexes`                  | 58.0 MB/s |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary cover      | 71.3 MB/s |   0.89× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 80.1 MB/s |
| `stringzilla.SubstringsEngine.find`, entire vocabulary find         |  110 MB/s |   1.97× | `ahocorasick_rs.find_matches_as_indexes`                  | 56.0 MB/s |
| `stringzilla.SubstringsEngine.replace`, entire vocabulary replace   | 60.2 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, entire vocabulary BM25  | 78.2 MB/s |       – | –                                                         |         – |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `aho_corasick::find_overlapping_iter<ContiguousNFA>`, `aho_corasick::find_iter<LeftmostLongest>`, `regex::find_iter`, `bm25::Scorer::build`, `bm25::Scorer::matches`.

| StringZilla                                                           |     Speed | Speedup | Alternative                                |     Speed |
| :-------------------------------------------------------------------- | --------: | ------: | :----------------------------------------- | --------: |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% count       |  653 MB/s |   2.28× | `aho_corasick::find_overlapping_iter<DFA>` |  286 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% cover       |  394 MB/s |   1.96× | `daachorse::leftmost_find_iter`            |  201 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 1% find          |  506 MB/s |   3.01× | `aho_corasick::find_overlapping_iter`      |  168 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 1% replace    |  349 MB/s |   2.24× | `aho_corasick::replace_all_with_bytes`     |  156 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 1% BM25   |  475 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% count      |  217 MB/s |   1.22× | `daachorse::find_overlapping_iter`         |  178 MB/s |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% cover      |  118 MB/s |   0.59× | `daachorse::leftmost_find_iter`            |  199 MB/s |
| `stringzilla::SubstringsEngine::find`, most frequent 10% find         |  145 MB/s |   1.22× | `aho_corasick::find_overlapping_iter`      |  119 MB/s |
| `stringzilla::SubstringsEngine::replace`, most frequent 10% replace   |  100 MB/s |   0.94× | `aho_corasick::replace_all_with_bytes`     |  107 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 10% BM25  |  131 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% count      | 4.64 GB/s |   2.73× | `daachorse::find_overlapping_iter`         | 1.70 GB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% cover      | 3.93 GB/s |   2.77× | `daachorse::leftmost_find_iter`            | 1.42 GB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 1% find         | 4.39 GB/s |   6.38× | `aho_corasick::find_overlapping_iter`      |  705 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 1% replace   | 3.13 GB/s |   4.73× | `aho_corasick::replace_all_with_bytes`     |  676 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 1% BM25  | 3.86 GB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% count     |  560 MB/s |   1.23× | `daachorse::find_overlapping_iter`         |  453 MB/s |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% cover     |  373 MB/s |   0.84× | `daachorse::leftmost_find_iter`            |  444 MB/s |
| `stringzilla::SubstringsEngine::find`, least frequent 10% find        |  419 MB/s |   1.51× | `aho_corasick::find_overlapping_iter`      |  278 MB/s |
| `stringzilla::SubstringsEngine::replace`, least frequent 10% replace  |  335 MB/s |   1.37× | `aho_corasick::replace_all_with_bytes`     |  244 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 10% BM25 |  393 MB/s |       – | –                                          |         – |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary count      |  140 MB/s |   1.25× | `daachorse::find_overlapping_iter`         |  112 MB/s |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary cover      | 50.6 MB/s |   0.33× | `daachorse::leftmost_find_iter`            |  154 MB/s |
| `stringzilla::SubstringsEngine::find`, entire vocabulary find         | 77.0 MB/s |   1.20× | `aho_corasick::find_overlapping_iter`      | 64.3 MB/s |
| `stringzilla::SubstringsEngine::replace`, entire vocabulary replace   | 40.2 MB/s |   0.71× | `aho_corasick::replace_all_with_bytes`     | 56.7 MB/s |
| `stringzilla::SubstringsEngine::bm25_scores`, entire vocabulary BM25  | 60.3 MB/s |       – | –                                          |         – |

> Measured December 11, 2026.

### Python

Also benchmarked: `pyahocorasick.Automaton.iter`, `bm25s.BM25.index`, `rank_bm25.BM25Okapi`, `sklearn.TfidfVectorizer.fit`, `bm25s.BM25.retrieve`, `sklearn.TfidfVectorizer.transform`, `rank_bm25.get_scores`.

| StringZilla                                                         |     Speed | Speedup | Alternative                                               |     Speed |
| :------------------------------------------------------------------ | --------: | ------: | :-------------------------------------------------------- | --------: |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% count       |  657 MB/s |   5.14× | `ahocorasick_rs.find_matches_as_indexes`                  |  128 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% cover       |  394 MB/s |   3.08× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  128 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 1% find          |  509 MB/s |   4.00× | `ahocorasick_rs.find_matches_as_indexes`                  |  127 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 1% replace    |  357 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 1% BM25   |  474 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% count      |  217 MB/s |   2.79× | `ahocorasick_rs.find_matches_as_indexes`                  | 78.0 MB/s |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% cover      |  115 MB/s |   1.32× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 86.7 MB/s |
| `stringzilla.SubstringsEngine.find`, most frequent 10% find         |  153 MB/s |   1.93× | `ahocorasick_rs.find_matches_as_indexes`                  | 79.3 MB/s |
| `stringzilla.SubstringsEngine.replace`, most frequent 10% replace   |  102 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 10% BM25  |  137 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% count      | 4.60 GB/s |   12.1× | `ahocorasick_rs.find_matches_as_indexes`                  |  387 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% cover      | 4.02 GB/s |   10.5× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  391 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 1% find         | 4.43 GB/s |   11.7× | `ahocorasick_rs.find_matches_as_indexes`                  |  387 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 1% replace   | 3.33 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 1% BM25  | 3.98 GB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% count     |  561 MB/s |   2.96× | `ahocorasick_rs.find_matches_as_indexes`                  |  190 MB/s |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% cover     |  378 MB/s |   2.04× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` |  186 MB/s |
| `stringzilla.SubstringsEngine.find`, least frequent 10% find        |  434 MB/s |   2.29× | `ahocorasick_rs.find_matches_as_indexes`                  |  190 MB/s |
| `stringzilla.SubstringsEngine.replace`, least frequent 10% replace  |  353 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 10% BM25 |  412 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary count      |  152 MB/s |   3.77× | `ahocorasick_rs.find_matches_as_indexes`                  | 40.4 MB/s |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary cover      | 55.9 MB/s |   0.98× | `ahocorasick_rs.find_matches_as_indexes<LeftmostLongest>` | 57.2 MB/s |
| `stringzilla.SubstringsEngine.find`, entire vocabulary find         | 85.2 MB/s |   1.99× | `ahocorasick_rs.find_matches_as_indexes`                  | 42.8 MB/s |
| `stringzilla.SubstringsEngine.replace`, entire vocabulary replace   | 48.8 MB/s |       – | –                                                         |         – |
| `stringzilla.SubstringsEngine.bm25_scores`, entire vocabulary BM25  | 67.4 MB/s |       – | –                                                         |         – |

> Measured December 11, 2026.

## 188× Nvidia SM120

### Rust

| StringZilla                                                           |     Speed | Speedup | Alternative | Speed |
| :-------------------------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% count       | 71.7 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 1% BM25   | 62.1 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% count      | 40.3 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 10% BM25  | 10.9 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% count      |  141 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 1% BM25  |  121 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% count     | 69.2 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 10% BM25 | 60.0 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary count      | 30.0 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, entire vocabulary BM25  | 3.97 GB/s |       – | –           |     – |

> Measured December 14, 2026.

### Python

Also benchmarked: `cuml.TfidfVectorizer.transform`.

| StringZilla                                                         |     Speed | Speedup | Alternative | Speed |
| :------------------------------------------------------------------ | --------: | ------: | :---------- | ----: |
| `stringzilla.SubstringsEngine.counts`, most frequent 1% count       | 74.6 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 1% BM25   | 61.8 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.counts`, most frequent 10% count      | 39.7 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.bm25_scores`, most frequent 10% BM25  | 11.9 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.counts`, least frequent 1% count      |  140 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 1% BM25  |  120 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.counts`, least frequent 10% count     | 69.2 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.bm25_scores`, least frequent 10% BM25 | 59.3 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.counts`, entire vocabulary count      | 30.7 GB/s |       – | –           |     – |
| `stringzilla.SubstringsEngine.bm25_scores`, entire vocabulary BM25  | 3.99 GB/s |       – | –           |     – |

> Measured December 14, 2026.

## 20× Apple M5 Pro GPU

### Rust

The Apple GPU rows run the SM120 datasets and batch sizes on Metal 4.

| StringZilla                                                           |     Speed | Speedup | Alternative | Speed |
| :-------------------------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla::SubstringsEngine::counts`, most frequent 1% count       | 17.5 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 1% BM25   | 8.29 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, most frequent 10% count      | 9.34 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, most frequent 10% BM25  | 4.18 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, least frequent 1% count      | 30.9 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 1% BM25  | 17.8 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, least frequent 10% count     | 16.9 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, least frequent 10% BM25 | 9.03 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::counts`, entire vocabulary count      | 4.09 GB/s |       – | –           |     – |
| `stringzilla::SubstringsEngine::bm25_scores`, entire vocabulary BM25  | 1.53 GB/s |       – | –           |     – |

> Measured November 27, 2026.

## Reproducing

The suite reads the first 64 MB of `data/xlsum/xlsum.csv` as lines unless `STRINGWARS_DATASET`, `STRINGWARS_BYTES` or `STRINGWARS_TOKENS` say otherwise:

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench --features bench_substrings --bench bench_substrings
```

With a CUDA GPU, add the feature; `STRINGWARS_DEVICES=cuda:0,cuda:1` puts one row on each named device:

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench --features "cuda bench_substrings" --bench bench_substrings
```

The Python side mirrors the same sweep:

```sh
uv run --group substrings substrings/bench.py
```

`STRINGWARS_FILTER` narrows a run to one operation, one vocabulary slice, or one library, since every benchmark name is `<operation>-<slice>/<library>::<call>`:

```sh
STRINGWARS_FILTER='cover-most_frequent_1%' cargo bench --features bench_substrings --bench bench_substrings
STRINGWARS_FILTER='stringzilla' uv run --group substrings substrings/bench.py
```

A note on the Python numbers: `pyahocorasick` and `ahocorasick_rs` return one Python object per match, so a dense dictionary charges them interpreter overhead the byte-level engines never pay, and their gap widens with the match count rather than with the corpus size.
`stringzilla.Substrings` returns NumPy arrays, so its per-match cost stays in C.

`re.finditer` carries no cell in the tables above, and the code measures it on the narrowest dictionary alone.
Python's `re` walks an alternation branch by branch with no literal prefilter, so at 3,462 needles a single pass over 64 MiB ran past twelve minutes without finishing, so those rows are omitted.
Rust's `regex` carries such a prefilter and sweeps all five slices, which is the comparison worth drawing.
Reproduce the Python row with a smaller `STRINGWARS_BYTES`, where it costs seconds rather than hours.
