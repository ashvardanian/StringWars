# Regular Expression Benchmarks

Benchmarks for matching a __fixed vocabulary of regular expressions__ against a __whole collection of documents__ in one pass: the shape of log parsing, PII redaction, and entity extraction.

## Overview

Every engine compiles the vocabulary once, outside the measured loop, and walks every document leftmost-first across the union of its patterns.

- `stringzilla::RegexEngine` compiles RE2 syntax plus bounded lookarounds into one automaton over all patterns, and runs on one core, one engine per core, or a CUDA GPU.
- `regex` is the reference Rust engine, benchmarked over one alternation of the vocabulary and as a `RegexSet`.
- `fancy-regex` and `pcre2` backtrack, so they are the Rust rivals that also express lookarounds.
- `aho-corasick` answers the literal vocabulary alone, since it matches no metacharacters.
- `re` and the `regex` package are the Python standard and its drop-in replacement, both run with their ASCII flags.
- `google-re2` and `hyperscan` are the automata most Python deployments reach for when `re` is too slow.
- `cudf.Series.str.count`, `str.contains` and `str.extract` are the GPU dataframe counterparts, where RAPIDS is installed.

cuDF takes its pattern as a string and keeps no compiled program, so every `cudf` row recompiles the regex on each call; its device memory comes from an RMM pool set up before the first series, so the rows time kernels rather than `cudaMalloc`.

Throughput is reported in __bytes/s of document bytes consumed__.
CPU rows are single-core.
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a pattern the engine rejected at compile time, and `⋯` a cell not measured on this chip.
A `–` alternative is an operation that engine is never asked for or cannot express, not a slow result.

## Methodology

Every table fixes one vocabulary over `xlsum.csv` split into lines as documents, spelled identically in `bench.rs` and `bench.py`:

- __literal__: `government`, `minister`, `president` and `police` as four separate patterns.
- __plain__: emails, `http` and `https` URLs, ISO dates, decimal numbers, and the four keywords between `\b` boundaries.
- __lookaround__: amounts after a `$`, numbers before a `%`, a capitalized word before another one, and all-capital acronyms.

Four operations are measured.
__Count__ tallies every leftmost-first match of the vocabulary in each document.
__Find__ materializes every match with the index of the pattern that produced it.
__Replace__ rewrites every match with a short marker naming its pattern, so the output is another corpus.
__Extract__ reads the year, month and day groups of each document's first ISO date.

Three framing rules, without which the tables lie.

__The head-to-head rows are single-core.__
Every rival is single-threaded and CPU-only, so the multi-core and GPU runs are what the engine adds, not what it beats them by, and the tables keep only the single-core CPU rows and the GPU rows.

__A rival only runs a vocabulary it can spell as written.__
The `regex` crate, `RegexSet`, `google-re2`, `hyperscan` and `aho-corasick` refuse lookarounds, so they carry `–` there rather than a rewritten pattern.
The rivals see the vocabulary as one alternation with a capturing group per pattern, which is how they report which pattern matched.

__Not every count is the same count.__
`RegexSet` reports which patterns match a document, not how often, and `str.contains` reports whether any does.
`hyperscan` reports every match end it finds rather than a leftmost-first cover.
`\b` is an ASCII word boundary in StringZilla, `regex` with Unicode off, `pcre2`, `google-re2` and the ASCII-flagged Python engines, and a Unicode one in `fancy-regex`, which matters only on documents with non-ASCII letters beside a keyword.

## Datasets

`xlsum.csv` stays the default, since the __literal__ and __lookaround__ vocabularies are news words and figures.
News text holds few emails, URLs or log lines, so the __plain__ vocabulary is better measured over the corpora below.
None ships with the repository; the suite expects them under `data/` and reads one through `STRINGWARS_DATASET`.

- `data/rebar/lh3lh3-reb-howto.txt`: the HOWTO concatenation of Heng Li's regex benchmark, dense in emails, URLs and dates, curated by [rebar](https://github.com/BurntSushi/rebar), from `https://raw.githubusercontent.com/BurntSushi/rebar/master/benchmarks/haystacks/imported/lh3lh3-reb-howto.txt` at 39,422,105 bytes.
- `data/rebar/mariomka.txt`: the haystack of the [mariomka regex benchmark](https://github.com/mariomka/regex-benchmark) for emails, URIs and IPv4 addresses, from `https://raw.githubusercontent.com/BurntSushi/rebar/master/benchmarks/haystacks/imported/mariomka.txt` at 6,839,410 bytes.
- `data/rebar/opensubtitles-en-sampled.txt`: sampled English subtitles, rebar's general-text haystack, from `https://raw.githubusercontent.com/BurntSushi/rebar/master/benchmarks/haystacks/opensubtitles/en-sampled.txt` at 899,232 bytes.
- `data/loghub-openstack/openstack.log`: the OpenStack logs of [LogHub](https://github.com/logpai/loghub), timestamped request lines with IPs and paths, its `.log` files concatenated out of `https://zenodo.org/records/8196385/files/OpenStack.tar.gz` at 5,394,691 bytes compressed.

For a multi-pattern vocabulary of production size, the [Emerging Threats Open](https://rules.emergingthreats.net) Suricata rules are at `https://rules.emergingthreats.net/open/suricata-7.0.3/emerging.rules.tar.gz`, 5,630,528 bytes compressed.
Their `content` and `pcre` fields need extracting into patterns, and no small public payload capture was found to scan them over, so the logs above stand in for the traffic.

The rows are named by vocabulary and operation.
`regex::bytes::RegexSet`, `hyperscan` and `cudf.Series.str.contains` count something other than a leftmost-first cover, so they are never alternatives to a count row.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `regex::bytes::RegexSet::matches`, `aho_corasick::AhoCorasick::find_iter`, `fancy_regex::Regex::captures`, `pcre2::bytes::Regex::captures`.

| StringZilla                                              |     Speed | Speedup | Alternative                        |     Speed |
| :------------------------------------------------------- | --------: | ------: | :--------------------------------- | --------: |
| `stringzilla::RegexEngine::counts`, literal count        | 9.22 GB/s |   1.32× | `fancy_regex::Regex::find_iter`    | 6.98 GB/s |
| `stringzilla::RegexEngine::find`, literal find           | 9.11 GB/s |       – | –                                  |         – |
| `stringzilla::RegexEngine::replace`, literal replace     | 7.80 GB/s |   1.78× | `fancy_regex::Regex::replace_all`  | 4.38 GB/s |
| `stringzilla::RegexEngine::counts`, plain count          | 1.43 GB/s |   2.44× | `regex::bytes::Regex::find_iter`   |  599 MB/s |
| `stringzilla::RegexEngine::find`, plain find             | 1.44 GB/s |       – | –                                  |         – |
| `stringzilla::RegexEngine::replace`, plain replace       | 1.20 GB/s |   2.55× | `regex::bytes::Regex::replace_all` |  482 MB/s |
| `stringzilla::RegexEngine::counts`, lookaround count     |  679 MB/s |   0.56× | `pcre2::bytes::Regex::find_iter`   | 1.18 GB/s |
| `stringzilla::RegexEngine::find`, lookaround find        |  672 MB/s |       – | –                                  |         – |
| `stringzilla::RegexEngine::replace`, lookaround replace  |  598 MB/s |   44.7× | `fancy_regex::Regex::replace_all`  | 13.4 MB/s |
| `stringzilla::RegexEngine::extract`, date groups extract | 10.3 GB/s |   0.71× | `regex::bytes::Regex::captures`    | 14.5 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `regex.finditer`, `hyperscan.Database.scan`, `re.search`, `re2.search`.

| StringZilla                                            |     Speed | Speedup | Alternative    |     Speed |
| :----------------------------------------------------- | --------: | ------: | :------------- | --------: |
| `stringzilla.RegexEngine.counts`, literal count        | 10.3 GB/s |   28.1× | `re2.finditer` |  375 MB/s |
| `stringzilla.RegexEngine.find`, literal find           | 10.4 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, literal replace     | 7.90 GB/s |   30.8× | `regex.sub`    |  262 MB/s |
| `stringzilla.RegexEngine.counts`, plain count          | 1.48 GB/s |   15.6× | `re2.finditer` | 96.7 MB/s |
| `stringzilla.RegexEngine.find`, plain find             | 1.34 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, plain replace       | 1.13 GB/s |   52.7× | `re.sub`       | 21.9 MB/s |
| `stringzilla.RegexEngine.counts`, lookaround count     |  662 MB/s |   27.4× | `re.finditer`  | 24.1 MB/s |
| `stringzilla.RegexEngine.find`, lookaround find        |  649 MB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, lookaround replace  |  584 MB/s |   24.3× | `re.sub`       | 24.0 MB/s |
| `stringzilla.RegexEngine.extract`, date groups extract | 8.95 GB/s |   4.30× | `regex.search` | 2.08 GB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `regex::bytes::RegexSet::matches`, `fancy_regex::Regex::find_iter`, `fancy_regex::Regex::captures`, `pcre2::bytes::Regex::captures`.

| StringZilla                                              |     Speed | Speedup | Alternative                            |     Speed |
| :------------------------------------------------------- | --------: | ------: | :------------------------------------- | --------: |
| `stringzilla::RegexEngine::counts`, literal count        | 5.47 GB/s |   1.06× | `aho_corasick::AhoCorasick::find_iter` | 5.14 GB/s |
| `stringzilla::RegexEngine::find`, literal find           | 5.48 GB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, literal replace     | 4.38 GB/s |   1.08× | `regex::bytes::Regex::replace_all`     | 4.06 GB/s |
| `stringzilla::RegexEngine::counts`, plain count          | 1.37 GB/s |   2.94× | `regex::bytes::Regex::find_iter`       |  478 MB/s |
| `stringzilla::RegexEngine::find`, plain find             | 1.38 GB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, plain replace       | 1.25 GB/s |   3.22× | `regex::bytes::Regex::replace_all`     |  396 MB/s |
| `stringzilla::RegexEngine::counts`, lookaround count     |  486 MB/s |   0.42× | `pcre2::bytes::Regex::find_iter`       | 1.13 GB/s |
| `stringzilla::RegexEngine::find`, lookaround find        |  485 MB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, lookaround replace  |  469 MB/s |   36.3× | `fancy_regex::Regex::replace_all`      | 12.9 MB/s |
| `stringzilla::RegexEngine::extract`, date groups extract | 5.41 GB/s |   0.37× | `regex::bytes::Regex::captures`        | 14.7 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `regex.finditer`, `hyperscan.Database.scan`, `re.search`, `re2.search`.

| StringZilla                                            |     Speed | Speedup | Alternative    |     Speed |
| :----------------------------------------------------- | --------: | ------: | :------------- | --------: |
| `stringzilla.RegexEngine.counts`, literal count        | 5.54 GB/s |   18.0× | `re2.finditer` |  316 MB/s |
| `stringzilla.RegexEngine.find`, literal find           | 5.58 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, literal replace     | 4.44 GB/s |   21.0× | `regex.sub`    |  216 MB/s |
| `stringzilla.RegexEngine.counts`, plain count          | 1.38 GB/s |   14.9× | `re2.finditer` | 94.7 MB/s |
| `stringzilla.RegexEngine.find`, plain find             | 1.38 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, plain replace       | 1.25 GB/s |   60.9× | `re.sub`       | 21.0 MB/s |
| `stringzilla.RegexEngine.counts`, lookaround count     |  487 MB/s |   22.1× | `re.finditer`  | 22.0 MB/s |
| `stringzilla.RegexEngine.find`, lookaround find        |  486 MB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, lookaround replace  |  471 MB/s |   21.6× | `re.sub`       | 21.8 MB/s |
| `stringzilla.RegexEngine.extract`, date groups extract | 5.49 GB/s |   2.80× | `regex.search` | 1.96 GB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `regex::bytes::RegexSet::matches`, `fancy_regex::Regex::find_iter`, `fancy_regex::Regex::captures`, `pcre2::bytes::Regex::captures`.

| StringZilla                                              |     Speed | Speedup | Alternative                            |     Speed |
| :------------------------------------------------------- | --------: | ------: | :------------------------------------- | --------: |
| `stringzilla::RegexEngine::counts`, literal count        | 10.7 GB/s |   1.00× | `aho_corasick::AhoCorasick::find_iter` | 10.6 GB/s |
| `stringzilla::RegexEngine::find`, literal find           | 10.6 GB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, literal replace     | 9.24 GB/s |   1.02× | `regex::bytes::Regex::replace_all`     | 9.08 GB/s |
| `stringzilla::RegexEngine::counts`, plain count          | 2.61 GB/s |   3.00× | `regex::bytes::Regex::find_iter`       |  890 MB/s |
| `stringzilla::RegexEngine::find`, plain find             | 2.57 GB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, plain replace       | 2.32 GB/s |   3.15× | `regex::bytes::Regex::replace_all`     |  753 MB/s |
| `stringzilla::RegexEngine::counts`, lookaround count     |  980 MB/s |   0.51× | `pcre2::bytes::Regex::find_iter`       | 1.88 GB/s |
| `stringzilla::RegexEngine::find`, lookaround find        |  978 MB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, lookaround replace  |  937 MB/s |   37.5× | `fancy_regex::Regex::replace_all`      | 25.0 MB/s |
| `stringzilla::RegexEngine::extract`, date groups extract | 10.3 GB/s |   0.37× | `regex::bytes::Regex::captures`        | 28.0 GB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `regex.finditer`, `hyperscan.Database.scan`, `re.search`, `re2.search`.

| StringZilla                                            |     Speed | Speedup | Alternative    |     Speed |
| :----------------------------------------------------- | --------: | ------: | :------------- | --------: |
| `stringzilla.RegexEngine.counts`, literal count        | 10.4 GB/s |   21.8× | `re2.finditer` |  489 MB/s |
| `stringzilla.RegexEngine.find`, literal find           | 10.3 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, literal replace     | 8.96 GB/s |   27.2× | `regex.sub`    |  338 MB/s |
| `stringzilla.RegexEngine.counts`, plain count          | 2.44 GB/s |   13.3× | `re2.finditer` |  188 MB/s |
| `stringzilla.RegexEngine.find`, plain find             | 2.59 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, plain replace       | 2.39 GB/s |   68.4× | `re.sub`       | 35.8 MB/s |
| `stringzilla.RegexEngine.counts`, lookaround count     |  997 MB/s |   22.3× | `re.finditer`  | 44.7 MB/s |
| `stringzilla.RegexEngine.find`, lookaround find        | 0.98 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, lookaround replace  |  962 MB/s |   21.5× | `re.sub`       | 44.8 MB/s |
| `stringzilla.RegexEngine.extract`, date groups extract | 10.8 GB/s |   2.66× | `regex.search` | 4.07 GB/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `regex::bytes::RegexSet::matches`, `fancy_regex::Regex::find_iter`, `regex::bytes::Regex::captures`, `fancy_regex::Regex::captures`.

| StringZilla                                              |     Speed | Speedup | Alternative                            |     Speed |
| :------------------------------------------------------- | --------: | ------: | :------------------------------------- | --------: |
| `stringzilla::RegexEngine::counts`, literal count        | 8.58 GB/s |   0.91× | `aho_corasick::AhoCorasick::find_iter` | 9.40 GB/s |
| `stringzilla::RegexEngine::find`, literal find           | 8.88 GB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, literal replace     | 5.79 GB/s |   0.78× | `regex::bytes::Regex::replace_all`     | 7.40 GB/s |
| `stringzilla::RegexEngine::counts`, plain count          | 1.91 GB/s |   2.43× | `regex::bytes::Regex::find_iter`       |  804 MB/s |
| `stringzilla::RegexEngine::find`, plain find             | 1.89 GB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, plain replace       | 1.69 GB/s |   2.71× | `regex::bytes::Regex::replace_all`     |  641 MB/s |
| `stringzilla::RegexEngine::counts`, lookaround count     |  761 MB/s |   0.46× | `pcre2::bytes::Regex::find_iter`       | 1.62 GB/s |
| `stringzilla::RegexEngine::find`, lookaround find        |  772 MB/s |       – | –                                      |         – |
| `stringzilla::RegexEngine::replace`, lookaround replace  |  711 MB/s |   40.3× | `fancy_regex::Regex::replace_all`      | 17.6 MB/s |
| `stringzilla::RegexEngine::extract`, date groups extract | 8.82 GB/s |   0.71× | `pcre2::bytes::Regex::captures`        | 12.4 GB/s |

> Measured December 11, 2026.

### Python

Also benchmarked: `regex.finditer`, `hyperscan.Database.scan`, `re.search`, `re2.search`.

| StringZilla                                            |     Speed | Speedup | Alternative    |     Speed |
| :----------------------------------------------------- | --------: | ------: | :------------- | --------: |
| `stringzilla.RegexEngine.counts`, literal count        | 8.86 GB/s |   17.6× | `re2.finditer` |  515 MB/s |
| `stringzilla.RegexEngine.find`, literal find           | 9.26 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, literal replace     | 6.56 GB/s |   19.6× | `regex.sub`    |  343 MB/s |
| `stringzilla.RegexEngine.counts`, plain count          | 1.96 GB/s |   14.3× | `re2.finditer` |  140 MB/s |
| `stringzilla.RegexEngine.find`, plain find             | 1.94 GB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, plain replace       | 1.77 GB/s |   63.6× | `re.sub`       | 28.5 MB/s |
| `stringzilla.RegexEngine.counts`, lookaround count     |  771 MB/s |   24.2× | `re.finditer`  | 31.9 MB/s |
| `stringzilla.RegexEngine.find`, lookaround find        |  762 MB/s |       – | –              |         – |
| `stringzilla.RegexEngine.replace`, lookaround replace  |  728 MB/s |   23.2× | `re.sub`       | 31.4 MB/s |
| `stringzilla.RegexEngine.extract`, date groups extract | 9.62 GB/s |   3.04× | `regex.search` | 3.16 GB/s |

> Measured December 11, 2026.

## 188× Nvidia SM120

### Rust

| StringZilla                                              |     Speed | Speedup | Alternative | Speed |
| :------------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla::RegexEngine::counts`, literal count        |  108 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::find`, literal find           |  108 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::replace`, literal replace     | 33.5 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::counts`, plain count          | 34.0 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::find`, plain find             | 34.0 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::replace`, plain replace       | 19.3 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::counts`, lookaround count     | 7.88 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::find`, lookaround find        | 7.92 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::replace`, lookaround replace  | 6.78 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::extract`, date groups extract | 69.2 GB/s |       – | –           |     – |

> Measured December 15, 2026.

### Python

Also benchmarked: `cudf.Series.str.contains`.

| StringZilla                                            |     Speed | Speedup | Alternative               |     Speed |
| :----------------------------------------------------- | --------: | ------: | :------------------------ | --------: |
| `stringzilla.RegexEngine.counts`, literal count        |  107 GB/s |    181× | `cudf.Series.str.count`   |  591 MB/s |
| `stringzilla.RegexEngine.find`, literal find           |  107 GB/s |       – | –                         |         – |
| `stringzilla.RegexEngine.counts`, plain count          | 33.5 GB/s |    341× | `cudf.Series.str.count`   | 98.2 MB/s |
| `stringzilla.RegexEngine.find`, plain find             | 33.6 GB/s |       – | –                         |         – |
| `stringzilla.RegexEngine.counts`, lookaround count     | 7.90 GB/s |       – | `cudf.Series.str.count`   |         ✗ |
| `stringzilla.RegexEngine.find`, lookaround find        | 7.89 GB/s |       – | –                         |         – |
| `stringzilla.RegexEngine.extract`, date groups extract | 68.6 GB/s |   85.3× | `cudf.Series.str.extract` |  804 MB/s |

> Measured December 15, 2026.

## 20× Apple M5 Pro GPU

### Rust

The Apple GPU rows run the SM120 datasets and batch sizes on Metal 4.

| StringZilla                                              |     Speed | Speedup | Alternative | Speed |
| :------------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla::RegexEngine::counts`, literal count        | 13.5 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::find`, literal find           | 13.6 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::counts`, plain count          | 5.31 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::find`, plain find             | 5.24 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::counts`, lookaround count     | 1.35 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::find`, lookaround find        | 1.35 GB/s |       – | –           |     – |
| `stringzilla::RegexEngine::extract`, date groups extract | 10.8 GB/s |       – | –           |     – |

> Measured November 29, 2026.

### Python

| StringZilla                                            |     Speed | Speedup | Alternative | Speed |
| :----------------------------------------------------- | --------: | ------: | :---------- | ----: |
| `stringzilla.RegexEngine.counts`, literal count        | 13.5 GB/s |       – | –           |     – |
| `stringzilla.RegexEngine.find`, literal find           | 13.6 GB/s |       – | –           |     – |
| `stringzilla.RegexEngine.counts`, plain count          | 5.28 GB/s |       – | –           |     – |
| `stringzilla.RegexEngine.find`, plain find             | 5.31 GB/s |       – | –           |     – |
| `stringzilla.RegexEngine.counts`, lookaround count     | 1.33 GB/s |       – | –           |     – |
| `stringzilla.RegexEngine.find`, lookaround find        | 1.32 GB/s |       – | –           |     – |
| `stringzilla.RegexEngine.extract`, date groups extract | 10.8 GB/s |       – | –           |     – |

> Measured November 29, 2026.

## Reproducing

The suite reads the first 64 MB of `data/xlsum/xlsum.csv` as lines unless `STRINGWARS_DATASET`, `STRINGWARS_BYTES` or `STRINGWARS_TOKENS` say otherwise:

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench --features bench_regex --bench bench_regex
```

With a CUDA GPU, add the feature; `STRINGWARS_DEVICES=cuda:0,cuda:1` puts one row on each named device:

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench --features "cuda bench_regex" --bench bench_regex
```

The Python side mirrors the same sweep:

```sh
uv run --group regex regex/bench.py
```

`STRINGWARS_FILTER` narrows a run to one operation, one vocabulary, or one library, since every benchmark name is `<operation>-<vocabulary>/<library>::<call>`:

```sh
STRINGWARS_FILTER='count-lookaround' cargo bench --features bench_regex --bench bench_regex
STRINGWARS_FILTER='RegexEngine' uv run --group regex regex/bench.py
```

---

See the [top-level README](../README.md) for dataset information and replication instructions.
