# Case Folding & Normalization Benchmarks

Benchmarks for Unicode case-insensitive operations and normalization — case folding, case-insensitive comparison and substring search, and NFC/NFD/NFKC/NFKD normalization — across different languages and hardware platforms.

Case folding, case-insensitive search and NFC normalization are each measured single-threaded, one row per Leipzig corpus language.
Case folding runs on a 512 KB prefix of each corpus, as one `file`-mode token.
The 512 KB size is set by `pyunormalize`, which sustains ~53 MChar/s to 800 K characters and then collapses by more than four orders of magnitude.
`stringzilla::utf8_uncased_fold` is StringZilla's full Unicode case fold.
Its Rust alternative is ICU4X's `icu::CaseMapper::fold` and its Python alternative is PyICU's `icu.CaseMap.foldCase`.
ICU folds through `CaseMapper::fold` into one buffer reserved before the timed loop, so its row prices the fold rather than the allocator, while `str::to_lowercase` has no buffer form and allocates its output on every call.
`std::to_lowercase` lowercases rather than folds, so it is not an alternative.
A `–` alternative is a chip where that ICU rival was not measured.

The `utf8_uncased_search` and `utf8_uncased_matches` rows search a case-insensitive needle, against `memchr::Finder` over ICU-folded text in Rust and PyICU's `icu.StringSearch` in Python.
`str.casefold.find<per-call fold>` folds the whole haystack again on every call, since Python offers no case-insensitive search over unfolded text.

The `utf8_uncased_order` rows compare pairs of tokens for case-insensitive equality, one pair per call, against folding both sides with ICU and comparing, `icu::CaseMapper::fold_string.eq` in Rust and `icu.CaseMap.foldCase.eq` in Python; `unicase::eq` and `str.casefold.eq` fold less of Unicode and are listed as other benchmarked rivals.

The `utf8_norm` rows normalize each corpus into NFC; NFD, NFKC and NFKD were measured too and follow the same ordering, so only NFC is tabulated.
Rust races `icu::ComposingNormalizer` and the `unicode-normalization` crate, and Python races PyICU's `icu.Normalizer2`, with `unicodedata.normalize` and [`pyunormalize`](https://github.com/mlodel/pyunormalize) — a pure-Python UAX #15 implementation that ships its own Unicode tables, included as the reference for what the algorithm costs with no native code behind it — listed as other benchmarked rivals.

Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
A language has rows on a chip only where it was measured there.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `std::to_lowercase`, `unicode-normalization::nfc`, `unicase::eq`, `std::to_lowercase.eq`, `pcre2::pre-jit`, `pcre2::jit-on-fly`, `pcre2::no-jit`.

| StringZilla                                    |     Speed | Speedup | Alternative                              |     Speed |
| :--------------------------------------------- | --------: | ------: | :--------------------------------------- | --------: |
| `stringzilla::utf8_uncased_fold`, Arabic       | 4.32 GB/s |   25.6× | `icu::CaseMapper::fold`                  |  173 MB/s |
| `stringzilla::utf8_uncased_fold`, Armenian     |  672 MB/s |   3.82× | `icu::CaseMapper::fold`                  |  176 MB/s |
| `stringzilla::utf8_uncased_fold`, Bengali      | 4.29 GB/s |   14.7× | `icu::CaseMapper::fold`                  |  299 MB/s |
| `stringzilla::utf8_uncased_fold`, Chinese      |  418 MB/s |   1.64× | `icu::CaseMapper::fold`                  |  255 MB/s |
| `stringzilla::utf8_uncased_fold`, Czech        | 2.32 GB/s |   26.6× | `icu::CaseMapper::fold`                  | 89.4 MB/s |
| `stringzilla::utf8_uncased_fold`, Dutch        | 20.4 GB/s |    228× | `icu::CaseMapper::fold`                  | 91.6 MB/s |
| `stringzilla::utf8_uncased_fold`, English      | 18.5 GB/s |    224× | `icu::CaseMapper::fold`                  | 84.3 MB/s |
| `stringzilla::utf8_uncased_fold`, Farsi        | 2.24 GB/s |   11.5× | `icu::CaseMapper::fold`                  |  199 MB/s |
| `stringzilla::utf8_uncased_fold`, French       | 2.61 GB/s |   30.0× | `icu::CaseMapper::fold`                  | 88.9 MB/s |
| `stringzilla::utf8_uncased_fold`, Georgian     | 1.54 GB/s |   10.9× | `icu::CaseMapper::fold`                  |  145 MB/s |
| `stringzilla::utf8_uncased_fold`, German       | 4.13 GB/s |   50.1× | `icu::CaseMapper::fold`                  | 84.5 MB/s |
| `stringzilla::utf8_uncased_fold`, Greek        | 2.29 GB/s |   21.5× | `icu::CaseMapper::fold`                  |  109 MB/s |
| `stringzilla::utf8_uncased_fold`, Hebrew       | 4.58 GB/s |   28.8× | `icu::CaseMapper::fold`                  |  163 MB/s |
| `stringzilla::utf8_uncased_fold`, Hindi        | 4.29 GB/s |   15.8× | `icu::CaseMapper::fold`                  |  277 MB/s |
| `stringzilla::utf8_uncased_fold`, Italian      | 7.42 GB/s |   89.9× | `icu::CaseMapper::fold`                  | 84.5 MB/s |
| `stringzilla::utf8_uncased_fold`, Japanese     | 1.42 GB/s |   5.90× | `icu::CaseMapper::fold`                  |  247 MB/s |
| `stringzilla::utf8_uncased_fold`, Korean       | 2.17 GB/s |   9.49× | `icu::CaseMapper::fold`                  |  234 MB/s |
| `stringzilla::utf8_uncased_fold`, Lithuanian   | 1.72 GB/s |   22.7× | `icu::CaseMapper::fold`                  | 77.8 MB/s |
| `stringzilla::utf8_uncased_fold`, Polish       | 2.16 GB/s |   25.7× | `icu::CaseMapper::fold`                  | 86.2 MB/s |
| `stringzilla::utf8_uncased_fold`, Portuguese   | 3.34 GB/s |   38.8× | `icu::CaseMapper::fold`                  | 88.2 MB/s |
| `stringzilla::utf8_uncased_fold`, Russian      | 1.68 GB/s |   14.0× | `icu::CaseMapper::fold`                  |  123 MB/s |
| `stringzilla::utf8_uncased_fold`, Spanish      | 3.92 GB/s |   45.5× | `icu::CaseMapper::fold`                  | 88.2 MB/s |
| `stringzilla::utf8_uncased_fold`, Tamil        | 4.36 GB/s |   16.8× | `icu::CaseMapper::fold`                  |  266 MB/s |
| `stringzilla::utf8_uncased_fold`, Turkish      | 1.94 GB/s |   23.7× | `icu::CaseMapper::fold`                  | 83.6 MB/s |
| `stringzilla::utf8_uncased_fold`, Ukrainian    | 1.58 GB/s |   12.4× | `icu::CaseMapper::fold`                  |  130 MB/s |
| `stringzilla::utf8_uncased_fold`, Vietnamese   | 2.76 GB/s |   27.9× | `icu::CaseMapper::fold`                  |  101 MB/s |
| `stringzilla::utf8_uncased_search`, Arabic     | 13.2 GB/s |   98.8× | `memchr::Finder<icu-fold>`               |  137 MB/s |
| `stringzilla::utf8_uncased_search`, Armenian   |  803 MB/s |   5.64× | `memchr::Finder<icu-fold>`               |  142 MB/s |
| `stringzilla::utf8_uncased_search`, Bengali    | 26.1 GB/s |    110× | `memchr::Finder<icu-fold>`               |  243 MB/s |
| `stringzilla::utf8_uncased_search`, Chinese    | 21.8 GB/s |    111× | `memchr::Finder<icu-fold>`               |  202 MB/s |
| `stringzilla::utf8_uncased_search`, Czech      | 8.86 GB/s |    107× | `memchr::Finder<icu-fold>`               | 85.1 MB/s |
| `stringzilla::utf8_uncased_search`, Dutch      | 7.86 GB/s |    103× | `memchr::Finder<icu-fold>`               | 78.5 MB/s |
| `stringzilla::utf8_uncased_search`, English    | 9.76 GB/s |    136× | `memchr::Finder<icu-fold>`               | 73.5 MB/s |
| `stringzilla::utf8_uncased_search`, Farsi      | 25.3 GB/s |    174× | `memchr::Finder<icu-fold>`               |  149 MB/s |
| `stringzilla::utf8_uncased_search`, French     | 6.64 GB/s |   88.1× | `memchr::Finder<icu-fold>`               | 77.1 MB/s |
| `stringzilla::utf8_uncased_search`, Georgian   | 10.5 GB/s |   71.4× | `memchr::Finder<icu-fold>`               |  151 MB/s |
| `stringzilla::utf8_uncased_search`, German     | 5.98 GB/s |   82.3× | `memchr::Finder<icu-fold>`               | 74.4 MB/s |
| `stringzilla::utf8_uncased_search`, Greek      | 4.79 GB/s |   48.8× | `memchr::Finder<icu-fold>`               |  100 MB/s |
| `stringzilla::utf8_uncased_search`, Hebrew     | 14.6 GB/s |    109× | `memchr::Finder<icu-fold>`               |  136 MB/s |
| `stringzilla::utf8_uncased_search`, Hindi      | 11.7 GB/s |   50.8× | `memchr::Finder<icu-fold>`               |  236 MB/s |
| `stringzilla::utf8_uncased_search`, Italian    | 10.0 GB/s |    129× | `memchr::Finder<icu-fold>`               | 79.1 MB/s |
| `stringzilla::utf8_uncased_search`, Japanese   | 19.2 GB/s |   89.9× | `memchr::Finder<icu-fold>`               |  219 MB/s |
| `stringzilla::utf8_uncased_search`, Korean     | 31.5 GB/s |    180× | `memchr::Finder<icu-fold>`               |  180 MB/s |
| `stringzilla::utf8_uncased_search`, Lithuanian | 11.9 GB/s |    156× | `memchr::Finder<icu-fold>`               | 78.6 MB/s |
| `stringzilla::utf8_uncased_search`, Polish     | 9.73 GB/s |    118× | `memchr::Finder<icu-fold>`               | 84.8 MB/s |
| `stringzilla::utf8_uncased_search`, Portuguese | 10.8 GB/s |    133× | `memchr::Finder<icu-fold>`               | 83.5 MB/s |
| `stringzilla::utf8_uncased_search`, Russian    | 8.37 GB/s |   73.3× | `memchr::Finder<icu-fold>`               |  117 MB/s |
| `stringzilla::utf8_uncased_search`, Spanish    | 7.08 GB/s |   86.9× | `memchr::Finder<icu-fold>`               | 83.5 MB/s |
| `stringzilla::utf8_uncased_search`, Tamil      | 19.2 GB/s |   86.4× | `memchr::Finder<icu-fold>`               |  228 MB/s |
| `stringzilla::utf8_uncased_search`, Turkish    | 10.7 GB/s |    138× | `memchr::Finder<icu-fold>`               | 79.4 MB/s |
| `stringzilla::utf8_uncased_search`, Ukrainian  | 10.9 GB/s |   87.8× | `memchr::Finder<icu-fold>`               |  127 MB/s |
| `stringzilla::utf8_uncased_search`, Vietnamese | 5.15 GB/s |   56.4× | `memchr::Finder<icu-fold>`               | 93.5 MB/s |
| `stringzilla::utf8_norm`, Arabic               |  573 MB/s |   1.27× | `icu::ComposingNormalizer::normalize_to` |  450 MB/s |
| `stringzilla::utf8_norm`, Armenian             |  563 MB/s |   1.19× | `icu::ComposingNormalizer::normalize_to` |  475 MB/s |
| `stringzilla::utf8_norm`, Bengali              |  334 MB/s |   1.30× | `icu::ComposingNormalizer::normalize_to` |  256 MB/s |
| `stringzilla::utf8_norm`, Chinese              |  709 MB/s |   0.95× | `icu::ComposingNormalizer::normalize_to` |  750 MB/s |
| `stringzilla::utf8_norm`, Czech                | 8.38 GB/s |   2.63× | `icu::ComposingNormalizer::normalize_to` | 3.19 GB/s |
| `stringzilla::utf8_norm`, Dutch                | 25.1 GB/s |   7.75× | `icu::ComposingNormalizer::normalize_to` | 3.24 GB/s |
| `stringzilla::utf8_norm`, English              | 11.0 GB/s |   3.52× | `icu::ComposingNormalizer::normalize_to` | 3.13 GB/s |
| `stringzilla::utf8_norm`, Farsi                |  533 MB/s |   1.22× | `icu::ComposingNormalizer::normalize_to` |  438 MB/s |
| `stringzilla::utf8_norm`, French               | 6.09 GB/s |   2.00× | `icu::ComposingNormalizer::normalize_to` | 3.04 GB/s |
| `stringzilla::utf8_norm`, Georgian             |  650 MB/s |   0.99× | `icu::ComposingNormalizer::normalize_to` |  657 MB/s |
| `stringzilla::utf8_norm`, German               | 6.95 GB/s |   2.24× | `icu::ComposingNormalizer::normalize_to` | 3.11 GB/s |
| `stringzilla::utf8_norm`, Greek                |  570 MB/s |   1.18× | `icu::ComposingNormalizer::normalize_to` |  484 MB/s |
| `stringzilla::utf8_norm`, Hebrew               |  536 MB/s |   1.16× | `icu::ComposingNormalizer::normalize_to` |  461 MB/s |
| `stringzilla::utf8_norm`, Hindi                |  574 MB/s |   1.35× | `icu::ComposingNormalizer::normalize_to` |  427 MB/s |
| `stringzilla::utf8_norm`, Italian              | 10.7 GB/s |   3.27× | `icu::ComposingNormalizer::normalize_to` | 3.28 GB/s |
| `stringzilla::utf8_norm`, Japanese             |  683 MB/s |   0.94× | `icu::ComposingNormalizer::normalize_to` |  730 MB/s |
| `stringzilla::utf8_norm`, Korean               |  561 MB/s |   0.90× | `icu::ComposingNormalizer::normalize_to` |  623 MB/s |
| `stringzilla::utf8_norm`, Lithuanian           | 3.75 GB/s |   1.29× | `icu::ComposingNormalizer::normalize_to` | 2.91 GB/s |
| `stringzilla::utf8_norm`, Polish               | 5.84 GB/s |   1.77× | `icu::ComposingNormalizer::normalize_to` | 3.31 GB/s |
| `stringzilla::utf8_norm`, Portuguese           | 14.4 GB/s |   3.98× | `icu::ComposingNormalizer::normalize_to` | 3.61 GB/s |
| `stringzilla::utf8_norm`, Russian              | 5.05 GB/s |   10.4× | `icu::ComposingNormalizer::normalize_to` |  498 MB/s |
| `stringzilla::utf8_norm`, Spanish              | 14.1 GB/s |   4.08× | `icu::ComposingNormalizer::normalize_to` | 3.46 GB/s |
| `stringzilla::utf8_norm`, Tamil                |  504 MB/s |   1.92× | `icu::ComposingNormalizer::normalize_to` |  263 MB/s |
| `stringzilla::utf8_norm`, Turkish              | 6.50 GB/s |   1.99× | `icu::ComposingNormalizer::normalize_to` | 3.26 GB/s |
| `stringzilla::utf8_norm`, Ukrainian            | 2.47 GB/s |   4.99× | `icu::ComposingNormalizer::normalize_to` |  507 MB/s |
| `stringzilla::utf8_norm`, Vietnamese           |  504 MB/s |   0.56× | `icu::ComposingNormalizer::normalize_to` |  894 MB/s |
| `stringzilla::utf8_uncased_order`, Arabic      |  584 MB/s |   4.36× | `icu::CaseMapper::fold_string.eq`        |  134 MB/s |
| `stringzilla::utf8_uncased_order`, Armenian    |  895 MB/s |   6.82× | `icu::CaseMapper::fold_string.eq`        |  131 MB/s |
| `stringzilla::utf8_uncased_order`, Bengali     | 1.04 GB/s |   5.07× | `icu::CaseMapper::fold_string.eq`        |  211 MB/s |
| `stringzilla::utf8_uncased_order`, Chinese     | 3.01 GB/s |   17.2× | `icu::CaseMapper::fold_string.eq`        |  179 MB/s |
| `stringzilla::utf8_uncased_order`, Czech       | 1.32 GB/s |   17.9× | `icu::CaseMapper::fold_string.eq`        | 75.3 MB/s |
| `stringzilla::utf8_uncased_order`, Dutch       | 1.24 GB/s |   17.8× | `icu::CaseMapper::fold_string.eq`        | 71.1 MB/s |
| `stringzilla::utf8_uncased_order`, English     | 1.21 GB/s |   18.0× | `icu::CaseMapper::fold_string.eq`        | 68.6 MB/s |
| `stringzilla::utf8_uncased_order`, Farsi       |  617 MB/s |   4.38× | `icu::CaseMapper::fold_string.eq`        |  141 MB/s |
| `stringzilla::utf8_uncased_order`, French      | 1.05 GB/s |   15.0× | `icu::CaseMapper::fold_string.eq`        | 71.4 MB/s |
| `stringzilla::utf8_uncased_order`, Georgian    | 1.23 GB/s |   8.19× | `icu::CaseMapper::fold_string.eq`        |  154 MB/s |
| `stringzilla::utf8_uncased_order`, German      | 1.21 GB/s |   17.6× | `icu::CaseMapper::fold_string.eq`        | 70.2 MB/s |
| `stringzilla::utf8_uncased_order`, Greek       |  928 MB/s |   9.32× | `icu::CaseMapper::fold_string.eq`        | 99.6 MB/s |
| `stringzilla::utf8_uncased_order`, Hebrew      |  701 MB/s |   5.49× | `icu::CaseMapper::fold_string.eq`        |  128 MB/s |
| `stringzilla::utf8_uncased_order`, Hindi       |  866 MB/s |   4.25× | `icu::CaseMapper::fold_string.eq`        |  204 MB/s |
| `stringzilla::utf8_uncased_order`, Italian     | 1.21 GB/s |   18.0× | `icu::CaseMapper::fold_string.eq`        | 68.6 MB/s |
| `stringzilla::utf8_uncased_order`, Japanese    | 2.72 GB/s |   14.1× | `icu::CaseMapper::fold_string.eq`        |  198 MB/s |
| `stringzilla::utf8_uncased_order`, Korean      |  653 MB/s |   3.59× | `icu::CaseMapper::fold_string.eq`        |  182 MB/s |
| `stringzilla::utf8_uncased_order`, Lithuanian  | 1.14 GB/s |   16.1× | `icu::CaseMapper::fold_string.eq`        | 72.7 MB/s |
| `stringzilla::utf8_uncased_order`, Polish      | 1.25 GB/s |   17.1× | `icu::CaseMapper::fold_string.eq`        | 74.6 MB/s |
| `stringzilla::utf8_uncased_order`, Portuguese  | 1.21 GB/s |   17.5× | `icu::CaseMapper::fold_string.eq`        | 70.4 MB/s |
| `stringzilla::utf8_uncased_order`, Russian     | 1.36 GB/s |   12.1× | `icu::CaseMapper::fold_string.eq`        |  115 MB/s |
| `stringzilla::utf8_uncased_order`, Spanish     | 1.14 GB/s |   16.5× | `icu::CaseMapper::fold_string.eq`        | 70.7 MB/s |
| `stringzilla::utf8_uncased_order`, Tamil       | 1.49 GB/s |   7.48× | `icu::CaseMapper::fold_string.eq`        |  204 MB/s |
| `stringzilla::utf8_uncased_order`, Turkish     | 1.48 GB/s |   20.4× | `icu::CaseMapper::fold_string.eq`        | 74.5 MB/s |
| `stringzilla::utf8_uncased_order`, Ukrainian   | 1.34 GB/s |   12.0× | `icu::CaseMapper::fold_string.eq`        |  115 MB/s |
| `stringzilla::utf8_uncased_order`, Vietnamese  |  962 MB/s |   11.0× | `icu::CaseMapper::fold_string.eq`        | 87.1 MB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `str.casefold.find<per-call fold>`, `regex.finditer<compile+match>`, `str.casefold`, `unicodedata.normalize`, `pyunormalize.normalize`, `str.casefold.eq`, `regex.fullmatch<compile+match>`.

| StringZilla                                    |     Speed | Speedup | Alternative               |     Speed |
| :--------------------------------------------- | --------: | ------: | :------------------------ | --------: |
| `stringzilla.utf8_uncased_fold`, Arabic        | 4.19 GB/s |   15.2× | `icu.CaseMap.foldCase`    |  282 MB/s |
| `stringzilla.utf8_uncased_fold`, Armenian      |  670 MB/s |   2.64× | `icu.CaseMap.foldCase`    |  254 MB/s |
| `stringzilla.utf8_uncased_fold`, Bengali       | 4.21 GB/s |   4.77× | `icu.CaseMap.foldCase`    |  904 MB/s |
| `stringzilla.utf8_uncased_fold`, Chinese       |  423 MB/s |   1.07× | `icu.CaseMap.foldCase`    |  396 MB/s |
| `stringzilla.utf8_uncased_fold`, Czech         | 2.35 GB/s |   6.38× | `icu.CaseMap.foldCase`    |  377 MB/s |
| `stringzilla.utf8_uncased_fold`, Dutch         | 20.9 GB/s |   60.2× | `icu.CaseMap.foldCase`    |  355 MB/s |
| `stringzilla.utf8_uncased_fold`, English       | 19.2 GB/s |   66.4× | `icu.CaseMap.foldCase`    |  296 MB/s |
| `stringzilla.utf8_uncased_fold`, Farsi         | 2.33 GB/s |   6.80× | `icu.CaseMap.foldCase`    |  350 MB/s |
| `stringzilla.utf8_uncased_fold`, French        | 2.73 GB/s |   8.65× | `icu.CaseMap.foldCase`    |  323 MB/s |
| `stringzilla.utf8_uncased_fold`, Georgian      | 1.68 GB/s |   7.44× | `icu.CaseMap.foldCase`    |  231 MB/s |
| `stringzilla.utf8_uncased_fold`, German        | 4.06 GB/s |   17.1× | `icu.CaseMap.foldCase`    |  243 MB/s |
| `stringzilla.utf8_uncased_fold`, Greek         | 2.35 GB/s |   22.3× | `icu.CaseMap.foldCase`    |  108 MB/s |
| `stringzilla.utf8_uncased_fold`, Hebrew        | 4.38 GB/s |   17.6× | `icu.CaseMap.foldCase`    |  254 MB/s |
| `stringzilla.utf8_uncased_fold`, Hindi         | 4.56 GB/s |   5.74× | `icu.CaseMap.foldCase`    |  813 MB/s |
| `stringzilla.utf8_uncased_fold`, Italian       | 6.76 GB/s |   19.5× | `icu.CaseMap.foldCase`    |  355 MB/s |
| `stringzilla.utf8_uncased_fold`, Japanese      | 1.46 GB/s |   3.11× | `icu.CaseMap.foldCase`    |  481 MB/s |
| `stringzilla.utf8_uncased_fold`, Korean        | 2.09 GB/s |   2.81× | `icu.CaseMap.foldCase`    |  762 MB/s |
| `stringzilla.utf8_uncased_fold`, Lithuanian    | 1.61 GB/s |   4.60× | `icu.CaseMap.foldCase`    |  359 MB/s |
| `stringzilla.utf8_uncased_fold`, Polish        | 2.16 GB/s |   6.64× | `icu.CaseMap.foldCase`    |  333 MB/s |
| `stringzilla.utf8_uncased_fold`, Portuguese    | 3.41 GB/s |   10.1× | `icu.CaseMap.foldCase`    |  347 MB/s |
| `stringzilla.utf8_uncased_fold`, Russian       | 1.62 GB/s |   11.5× | `icu.CaseMap.foldCase`    |  144 MB/s |
| `stringzilla.utf8_uncased_fold`, Spanish       | 3.85 GB/s |   11.8× | `icu.CaseMap.foldCase`    |  333 MB/s |
| `stringzilla.utf8_uncased_fold`, Tamil         | 4.18 GB/s |   8.96× | `icu.CaseMap.foldCase`    |  479 MB/s |
| `stringzilla.utf8_uncased_fold`, Turkish       | 1.93 GB/s |   5.91× | `icu.CaseMap.foldCase`    |  334 MB/s |
| `stringzilla.utf8_uncased_fold`, Ukrainian     | 1.55 GB/s |   9.80× | `icu.CaseMap.foldCase`    |  162 MB/s |
| `stringzilla.utf8_uncased_fold`, Vietnamese    | 2.66 GB/s |   11.5× | `icu.CaseMap.foldCase`    |  236 MB/s |
| `stringzilla.utf8_uncased_matches`, Arabic     | 9.78 GB/s |    159× | `icu.StringSearch`        | 63.0 MB/s |
| `stringzilla.utf8_uncased_matches`, Armenian   |  799 MB/s |   9.13× | `icu.StringSearch`        | 87.5 MB/s |
| `stringzilla.utf8_uncased_matches`, Bengali    | 22.2 GB/s |    195× | `icu.StringSearch`        |  116 MB/s |
| `stringzilla.utf8_uncased_matches`, Chinese    | 14.9 GB/s |    227× | `icu.StringSearch`        | 67.2 MB/s |
| `stringzilla.utf8_uncased_matches`, Czech      | 8.44 GB/s |    181× | `icu.StringSearch`        | 47.8 MB/s |
| `stringzilla.utf8_uncased_matches`, Dutch      | 4.95 GB/s |   95.1× | `icu.StringSearch`        | 53.3 MB/s |
| `stringzilla.utf8_uncased_matches`, English    | 7.10 GB/s |    139× | `icu.StringSearch`        | 52.4 MB/s |
| `stringzilla.utf8_uncased_matches`, Farsi      | 19.1 GB/s |    251× | `icu.StringSearch`        | 77.6 MB/s |
| `stringzilla.utf8_uncased_matches`, French     | 6.10 GB/s |    126× | `icu.StringSearch`        | 49.8 MB/s |
| `stringzilla.utf8_uncased_matches`, Georgian   | 9.11 GB/s |   70.0× | `icu.StringSearch`        |  133 MB/s |
| `stringzilla.utf8_uncased_matches`, German     | 4.80 GB/s |   96.2× | `icu.StringSearch`        | 51.1 MB/s |
| `stringzilla.utf8_uncased_matches`, Greek      | 4.38 GB/s |   58.4× | `icu.StringSearch`        | 76.7 MB/s |
| `stringzilla.utf8_uncased_matches`, Hebrew     | 12.1 GB/s |    139× | `icu.StringSearch`        | 89.2 MB/s |
| `stringzilla.utf8_uncased_matches`, Hindi      | 9.29 GB/s |   74.7× | `icu.StringSearch`        |  127 MB/s |
| `stringzilla.utf8_uncased_matches`, Italian    | 8.85 GB/s |    165× | `icu.StringSearch`        | 54.8 MB/s |
| `stringzilla.utf8_uncased_matches`, Japanese   | 14.6 GB/s |    185× | `icu.StringSearch`        | 81.2 MB/s |
| `stringzilla.utf8_uncased_matches`, Korean     | 28.3 GB/s |    556× | `icu.StringSearch`        | 52.1 MB/s |
| `stringzilla.utf8_uncased_matches`, Lithuanian | 11.5 GB/s |    226× | `icu.StringSearch`        | 52.0 MB/s |
| `stringzilla.utf8_uncased_matches`, Polish     | 9.22 GB/s |    182× | `icu.StringSearch`        | 51.9 MB/s |
| `stringzilla.utf8_uncased_matches`, Portuguese | 9.43 GB/s |    181× | `icu.StringSearch`        | 53.5 MB/s |
| `stringzilla.utf8_uncased_matches`, Russian    | 8.27 GB/s |   97.3× | `icu.StringSearch`        | 87.0 MB/s |
| `stringzilla.utf8_uncased_matches`, Spanish    | 6.02 GB/s |    117× | `icu.StringSearch`        | 52.6 MB/s |
| `stringzilla.utf8_uncased_matches`, Tamil      | 18.5 GB/s |    140× | `icu.StringSearch`        |  135 MB/s |
| `stringzilla.utf8_uncased_matches`, Turkish    | 9.77 GB/s |    188× | `icu.StringSearch`        | 53.3 MB/s |
| `stringzilla.utf8_uncased_matches`, Ukrainian  | 10.2 GB/s |    127× | `icu.StringSearch`        | 82.3 MB/s |
| `stringzilla.utf8_uncased_matches`, Vietnamese | 4.62 GB/s |    101× | `icu.StringSearch`        | 47.1 MB/s |
| `stringzilla.utf8_norm`, Arabic                |  475 MB/s |   0.98× | `icu.Normalizer2`         |  482 MB/s |
| `stringzilla.utf8_norm`, Armenian              |  465 MB/s |   0.97× | `icu.Normalizer2`         |  481 MB/s |
| `stringzilla.utf8_norm`, Bengali               |  297 MB/s |   0.77× | `icu.Normalizer2`         |  384 MB/s |
| `stringzilla.utf8_norm`, Chinese               |  554 MB/s |   0.64× | `icu.Normalizer2`         |  871 MB/s |
| `stringzilla.utf8_norm`, Czech                 | 2.13 GB/s |   3.03× | `icu.Normalizer2`         |  721 MB/s |
| `stringzilla.utf8_norm`, Dutch                 | 2.58 GB/s |   3.94× | `icu.Normalizer2`         |  672 MB/s |
| `stringzilla.utf8_norm`, English               | 2.48 GB/s |   3.59× | `icu.Normalizer2`         |  708 MB/s |
| `stringzilla.utf8_norm`, Farsi                 |  452 MB/s |   0.82× | `icu.Normalizer2`         |  554 MB/s |
| `stringzilla.utf8_norm`, French                | 2.05 GB/s |   3.66× | `icu.Normalizer2`         |  574 MB/s |
| `stringzilla.utf8_norm`, Georgian              |  551 MB/s |   0.70× | `icu.Normalizer2`         |  790 MB/s |
| `stringzilla.utf8_norm`, German                | 2.08 GB/s |   2.94× | `icu.Normalizer2`         |  723 MB/s |
| `stringzilla.utf8_norm`, Greek                 |  500 MB/s |   1.00× | `icu.Normalizer2`         |  500 MB/s |
| `stringzilla.utf8_norm`, Hebrew                |  476 MB/s |   1.01× | `icu.Normalizer2`         |  470 MB/s |
| `stringzilla.utf8_norm`, Hindi                 |  513 MB/s |   0.79× | `icu.Normalizer2`         |  649 MB/s |
| `stringzilla.utf8_norm`, Italian               | 2.32 GB/s |   3.59× | `icu.Normalizer2`         |  661 MB/s |
| `stringzilla.utf8_norm`, Japanese              |  587 MB/s |   0.67× | `icu.Normalizer2`         |  878 MB/s |
| `stringzilla.utf8_norm`, Korean                |  450 MB/s |   0.64× | `icu.Normalizer2`         |  700 MB/s |
| `stringzilla.utf8_norm`, Lithuanian            | 1.66 GB/s |   2.35× | `icu.Normalizer2`         |  722 MB/s |
| `stringzilla.utf8_norm`, Polish                | 2.06 GB/s |   2.52× | `icu.Normalizer2`         |  837 MB/s |
| `stringzilla.utf8_norm`, Portuguese            | 2.47 GB/s |   3.85× | `icu.Normalizer2`         |  656 MB/s |
| `stringzilla.utf8_norm`, Russian               | 1.86 GB/s |   3.56× | `icu.Normalizer2`         |  536 MB/s |
| `stringzilla.utf8_norm`, Spanish               | 2.51 GB/s |   3.68× | `icu.Normalizer2`         |  699 MB/s |
| `stringzilla.utf8_norm`, Tamil                 |  444 MB/s |   0.94× | `icu.Normalizer2`         |  473 MB/s |
| `stringzilla.utf8_norm`, Turkish               | 2.09 GB/s |   2.93× | `icu.Normalizer2`         |  730 MB/s |
| `stringzilla.utf8_norm`, Ukrainian             | 1.36 GB/s |   2.62× | `icu.Normalizer2`         |  530 MB/s |
| `stringzilla.utf8_norm`, Vietnamese            |  410 MB/s |   0.79× | `icu.Normalizer2`         |  520 MB/s |
| `stringzilla.utf8_uncased_order`, Arabic       |  220 MB/s |   3.92× | `icu.CaseMap.foldCase.eq` | 56.0 MB/s |
| `stringzilla.utf8_uncased_order`, Armenian     |  287 MB/s |   4.16× | `icu.CaseMap.foldCase.eq` | 69.0 MB/s |
| `stringzilla.utf8_uncased_order`, Bengali      |  420 MB/s |   4.14× | `icu.CaseMap.foldCase.eq` |  101 MB/s |
| `stringzilla.utf8_uncased_order`, Chinese      | 1.21 GB/s |   5.02× | `icu.CaseMap.foldCase.eq` |  248 MB/s |
| `stringzilla.utf8_uncased_order`, Czech        |  199 MB/s |   5.00× | `icu.CaseMap.foldCase.eq` | 39.8 MB/s |
| `stringzilla.utf8_uncased_order`, Dutch        |  194 MB/s |   5.45× | `icu.CaseMap.foldCase.eq` | 35.6 MB/s |
| `stringzilla.utf8_uncased_order`, English      |  183 MB/s |   5.41× | `icu.CaseMap.foldCase.eq` | 33.9 MB/s |
| `stringzilla.utf8_uncased_order`, Farsi        |  206 MB/s |   3.94× | `icu.CaseMap.foldCase.eq` | 52.2 MB/s |
| `stringzilla.utf8_uncased_order`, French       |  180 MB/s |   5.13× | `icu.CaseMap.foldCase.eq` | 35.1 MB/s |
| `stringzilla.utf8_uncased_order`, Georgian     |  486 MB/s |   4.88× | `icu.CaseMap.foldCase.eq` | 99.6 MB/s |
| `stringzilla.utf8_uncased_order`, German       |  210 MB/s |   5.50× | `icu.CaseMap.foldCase.eq` | 38.3 MB/s |
| `stringzilla.utf8_uncased_order`, Greek        |  250 MB/s |   5.01× | `icu.CaseMap.foldCase.eq` | 49.8 MB/s |
| `stringzilla.utf8_uncased_order`, Hebrew       |  222 MB/s |   4.15× | `icu.CaseMap.foldCase.eq` | 53.5 MB/s |
| `stringzilla.utf8_uncased_order`, Hindi        |  337 MB/s |   4.08× | `icu.CaseMap.foldCase.eq` | 82.6 MB/s |
| `stringzilla.utf8_uncased_order`, Italian      |  187 MB/s |   5.19× | `icu.CaseMap.foldCase.eq` | 36.0 MB/s |
| `stringzilla.utf8_uncased_order`, Japanese     | 1.20 GB/s |   5.14× | `icu.CaseMap.foldCase.eq` |  239 MB/s |
| `stringzilla.utf8_uncased_order`, Korean       |  254 MB/s |   3.94× | `icu.CaseMap.foldCase.eq` | 64.4 MB/s |
| `stringzilla.utf8_uncased_order`, Lithuanian   |  224 MB/s |   5.11× | `icu.CaseMap.foldCase.eq` | 43.8 MB/s |
| `stringzilla.utf8_uncased_order`, Polish       |  211 MB/s |   5.19× | `icu.CaseMap.foldCase.eq` | 40.6 MB/s |
| `stringzilla.utf8_uncased_order`, Portuguese   |  167 MB/s |   4.96× | `icu.CaseMap.foldCase.eq` | 33.7 MB/s |
| `stringzilla.utf8_uncased_order`, Russian      |  324 MB/s |   5.71× | `icu.CaseMap.foldCase.eq` | 56.7 MB/s |
| `stringzilla.utf8_uncased_order`, Spanish      |  180 MB/s |   5.11× | `icu.CaseMap.foldCase.eq` | 35.2 MB/s |
| `stringzilla.utf8_uncased_order`, Tamil        |  535 MB/s |   4.40× | `icu.CaseMap.foldCase.eq` |  121 MB/s |
| `stringzilla.utf8_uncased_order`, Turkish      |  229 MB/s |   5.09× | `icu.CaseMap.foldCase.eq` | 45.0 MB/s |
| `stringzilla.utf8_uncased_order`, Ukrainian    |  313 MB/s |   5.45× | `icu.CaseMap.foldCase.eq` | 57.4 MB/s |
| `stringzilla.utf8_uncased_order`, Vietnamese   |  157 MB/s |   4.77× | `icu.CaseMap.foldCase.eq` | 33.0 MB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `std::to_lowercase`, `unicode-normalization::nfc`, `unicase::eq`, `std::to_lowercase.eq`, `pcre2::pre-jit`, `pcre2::jit-on-fly`, `pcre2::no-jit`.

| StringZilla                                    |     Speed | Speedup | Alternative                              |     Speed |
| :--------------------------------------------- | --------: | ------: | :--------------------------------------- | --------: |
| `stringzilla::utf8_uncased_fold`, Arabic       | 1.21 GB/s |   5.96× | `icu::CaseMapper::fold`                  |  208 MB/s |
| `stringzilla::utf8_uncased_fold`, Armenian     |  494 MB/s |   2.34× | `icu::CaseMapper::fold`                  |  211 MB/s |
| `stringzilla::utf8_uncased_fold`, Bengali      | 3.10 GB/s |   9.05× | `icu::CaseMapper::fold`                  |  351 MB/s |
| `stringzilla::utf8_uncased_fold`, Chinese      |  305 MB/s |   1.06× | `icu::CaseMapper::fold`                  |  287 MB/s |
| `stringzilla::utf8_uncased_fold`, Czech        |  793 MB/s |   6.83× | `icu::CaseMapper::fold`                  |  116 MB/s |
| `stringzilla::utf8_uncased_fold`, Dutch        | 8.29 GB/s |   73.5× | `icu::CaseMapper::fold`                  |  116 MB/s |
| `stringzilla::utf8_uncased_fold`, English      | 8.55 GB/s |   82.0× | `icu::CaseMapper::fold`                  |  107 MB/s |
| `stringzilla::utf8_uncased_fold`, Farsi        | 1.34 GB/s |   5.74× | `icu::CaseMapper::fold`                  |  239 MB/s |
| `stringzilla::utf8_uncased_fold`, French       |  796 MB/s |   7.06× | `icu::CaseMapper::fold`                  |  113 MB/s |
| `stringzilla::utf8_uncased_fold`, Georgian     |  423 MB/s |   2.39× | `icu::CaseMapper::fold`                  |  177 MB/s |
| `stringzilla::utf8_uncased_fold`, German       | 1.21 GB/s |   11.3× | `icu::CaseMapper::fold`                  |  110 MB/s |
| `stringzilla::utf8_uncased_fold`, Greek        |  851 MB/s |   6.33× | `icu::CaseMapper::fold`                  |  134 MB/s |
| `stringzilla::utf8_uncased_fold`, Hebrew       | 1.43 GB/s |   7.46× | `icu::CaseMapper::fold`                  |  197 MB/s |
| `stringzilla::utf8_uncased_fold`, Hindi        | 3.34 GB/s |   10.3× | `icu::CaseMapper::fold`                  |  332 MB/s |
| `stringzilla::utf8_uncased_fold`, Italian      | 2.20 GB/s |   20.8× | `icu::CaseMapper::fold`                  |  108 MB/s |
| `stringzilla::utf8_uncased_fold`, Japanese     |  983 MB/s |   3.41× | `icu::CaseMapper::fold`                  |  288 MB/s |
| `stringzilla::utf8_uncased_fold`, Korean       |  990 MB/s |   3.59× | `icu::CaseMapper::fold`                  |  276 MB/s |
| `stringzilla::utf8_uncased_fold`, Lithuanian   |  682 MB/s |   6.83× | `icu::CaseMapper::fold`                  | 99.9 MB/s |
| `stringzilla::utf8_uncased_fold`, Polish       |  774 MB/s |   7.01× | `icu::CaseMapper::fold`                  |  110 MB/s |
| `stringzilla::utf8_uncased_fold`, Portuguese   | 0.99 GB/s |   9.06× | `icu::CaseMapper::fold`                  |  112 MB/s |
| `stringzilla::utf8_uncased_fold`, Russian      |  538 MB/s |   3.50× | `icu::CaseMapper::fold`                  |  154 MB/s |
| `stringzilla::utf8_uncased_fold`, Spanish      | 1.11 GB/s |   10.0× | `icu::CaseMapper::fold`                  |  113 MB/s |
| `stringzilla::utf8_uncased_fold`, Tamil        | 2.87 GB/s |   9.34× | `icu::CaseMapper::fold`                  |  315 MB/s |
| `stringzilla::utf8_uncased_fold`, Turkish      |  711 MB/s |   6.68× | `icu::CaseMapper::fold`                  |  106 MB/s |
| `stringzilla::utf8_uncased_fold`, Ukrainian    |  529 MB/s |   3.23× | `icu::CaseMapper::fold`                  |  164 MB/s |
| `stringzilla::utf8_uncased_fold`, Vietnamese   |  810 MB/s |   6.24× | `icu::CaseMapper::fold`                  |  130 MB/s |
| `stringzilla::utf8_uncased_search`, Arabic     | 6.39 GB/s |   45.7× | `memchr::Finder<icu-fold>`               |  143 MB/s |
| `stringzilla::utf8_uncased_search`, Armenian   |  725 MB/s |   4.69× | `memchr::Finder<icu-fold>`               |  154 MB/s |
| `stringzilla::utf8_uncased_search`, Bengali    | 12.6 GB/s |   53.5× | `memchr::Finder<icu-fold>`               |  240 MB/s |
| `stringzilla::utf8_uncased_search`, Chinese    | 8.41 GB/s |   42.3× | `memchr::Finder<icu-fold>`               |  204 MB/s |
| `stringzilla::utf8_uncased_search`, Czech      | 1.56 GB/s |   18.0× | `memchr::Finder<icu-fold>`               | 88.4 MB/s |
| `stringzilla::utf8_uncased_search`, Dutch      | 2.38 GB/s |   29.8× | `memchr::Finder<icu-fold>`               | 81.9 MB/s |
| `stringzilla::utf8_uncased_search`, English    | 2.64 GB/s |   33.6× | `memchr::Finder<icu-fold>`               | 80.4 MB/s |
| `stringzilla::utf8_uncased_search`, Farsi      | 12.7 GB/s |   76.3× | `memchr::Finder<icu-fold>`               |  170 MB/s |
| `stringzilla::utf8_uncased_search`, French     | 1.96 GB/s |   24.0× | `memchr::Finder<icu-fold>`               | 83.7 MB/s |
| `stringzilla::utf8_uncased_search`, Georgian   | 1.32 GB/s |   8.74× | `memchr::Finder<icu-fold>`               |  155 MB/s |
| `stringzilla::utf8_uncased_search`, German     | 2.12 GB/s |   25.8× | `memchr::Finder<icu-fold>`               | 83.9 MB/s |
| `stringzilla::utf8_uncased_search`, Greek      |  946 MB/s |   8.28× | `memchr::Finder<icu-fold>`               |  114 MB/s |
| `stringzilla::utf8_uncased_search`, Hebrew     | 7.07 GB/s |   50.7× | `memchr::Finder<icu-fold>`               |  143 MB/s |
| `stringzilla::utf8_uncased_search`, Hindi      | 6.37 GB/s |   29.3× | `memchr::Finder<icu-fold>`               |  222 MB/s |
| `stringzilla::utf8_uncased_search`, Italian    | 2.43 GB/s |   30.5× | `memchr::Finder<icu-fold>`               | 81.7 MB/s |
| `stringzilla::utf8_uncased_search`, Japanese   | 6.17 GB/s |   30.9× | `memchr::Finder<icu-fold>`               |  205 MB/s |
| `stringzilla::utf8_uncased_search`, Korean     | 14.5 GB/s |   75.4× | `memchr::Finder<icu-fold>`               |  197 MB/s |
| `stringzilla::utf8_uncased_search`, Lithuanian | 2.24 GB/s |   29.1× | `memchr::Finder<icu-fold>`               | 78.7 MB/s |
| `stringzilla::utf8_uncased_search`, Polish     | 2.24 GB/s |   27.3× | `memchr::Finder<icu-fold>`               | 84.3 MB/s |
| `stringzilla::utf8_uncased_search`, Portuguese | 2.41 GB/s |   28.9× | `memchr::Finder<icu-fold>`               | 85.4 MB/s |
| `stringzilla::utf8_uncased_search`, Russian    | 1.08 GB/s |   8.69× | `memchr::Finder<icu-fold>`               |  127 MB/s |
| `stringzilla::utf8_uncased_search`, Spanish    | 2.34 GB/s |   28.2× | `memchr::Finder<icu-fold>`               | 85.3 MB/s |
| `stringzilla::utf8_uncased_search`, Tamil      | 6.85 GB/s |   34.1× | `memchr::Finder<icu-fold>`               |  206 MB/s |
| `stringzilla::utf8_uncased_search`, Turkish    | 2.47 GB/s |   31.3× | `memchr::Finder<icu-fold>`               | 80.8 MB/s |
| `stringzilla::utf8_uncased_search`, Ukrainian  | 1.71 GB/s |   13.6× | `memchr::Finder<icu-fold>`               |  129 MB/s |
| `stringzilla::utf8_uncased_search`, Vietnamese | 1.27 GB/s |   13.1× | `memchr::Finder<icu-fold>`               | 99.2 MB/s |
| `stringzilla::utf8_norm`, Arabic               |  626 MB/s |   1.66× | `icu::ComposingNormalizer::normalize_to` |  376 MB/s |
| `stringzilla::utf8_norm`, Armenian             |  628 MB/s |   1.66× | `icu::ComposingNormalizer::normalize_to` |  379 MB/s |
| `stringzilla::utf8_norm`, Bengali              |  300 MB/s |   1.40× | `icu::ComposingNormalizer::normalize_to` |  214 MB/s |
| `stringzilla::utf8_norm`, Chinese              |  720 MB/s |   1.38× | `icu::ComposingNormalizer::normalize_to` |  521 MB/s |
| `stringzilla::utf8_norm`, Czech                | 2.46 GB/s |   0.72× | `icu::ComposingNormalizer::normalize_to` | 3.44 GB/s |
| `stringzilla::utf8_norm`, Dutch                | 12.4 GB/s |   3.65× | `icu::ComposingNormalizer::normalize_to` | 3.39 GB/s |
| `stringzilla::utf8_norm`, English              | 11.6 GB/s |   3.39× | `icu::ComposingNormalizer::normalize_to` | 3.43 GB/s |
| `stringzilla::utf8_norm`, Farsi                |  585 MB/s |   1.75× | `icu::ComposingNormalizer::normalize_to` |  334 MB/s |
| `stringzilla::utf8_norm`, French               | 2.39 GB/s |   0.71× | `icu::ComposingNormalizer::normalize_to` | 3.36 GB/s |
| `stringzilla::utf8_norm`, Georgian             |  698 MB/s |   1.34× | `icu::ComposingNormalizer::normalize_to` |  522 MB/s |
| `stringzilla::utf8_norm`, German               | 4.40 GB/s |   1.30× | `icu::ComposingNormalizer::normalize_to` | 3.39 GB/s |
| `stringzilla::utf8_norm`, Greek                |  637 MB/s |   1.71× | `icu::ComposingNormalizer::normalize_to` |  373 MB/s |
| `stringzilla::utf8_norm`, Hebrew               |  592 MB/s |   1.54× | `icu::ComposingNormalizer::normalize_to` |  384 MB/s |
| `stringzilla::utf8_norm`, Hindi                |  550 MB/s |   1.67× | `icu::ComposingNormalizer::normalize_to` |  329 MB/s |
| `stringzilla::utf8_norm`, Italian              | 9.11 GB/s |   2.62× | `icu::ComposingNormalizer::normalize_to` | 3.48 GB/s |
| `stringzilla::utf8_norm`, Japanese             |  717 MB/s |   1.35× | `icu::ComposingNormalizer::normalize_to` |  531 MB/s |
| `stringzilla::utf8_norm`, Korean               |  588 MB/s |   1.27× | `icu::ComposingNormalizer::normalize_to` |  463 MB/s |
| `stringzilla::utf8_norm`, Lithuanian           | 1.82 GB/s |   0.57× | `icu::ComposingNormalizer::normalize_to` | 3.20 GB/s |
| `stringzilla::utf8_norm`, Polish               | 2.08 GB/s |   0.63× | `icu::ComposingNormalizer::normalize_to` | 3.32 GB/s |
| `stringzilla::utf8_norm`, Portuguese           | 3.55 GB/s |   1.02× | `icu::ComposingNormalizer::normalize_to` | 3.48 GB/s |
| `stringzilla::utf8_norm`, Russian              | 2.08 GB/s |   5.56× | `icu::ComposingNormalizer::normalize_to` |  384 MB/s |
| `stringzilla::utf8_norm`, Spanish              | 4.35 GB/s |   1.27× | `icu::ComposingNormalizer::normalize_to` | 3.41 GB/s |
| `stringzilla::utf8_norm`, Tamil                |  381 MB/s |   1.89× | `icu::ComposingNormalizer::normalize_to` |  202 MB/s |
| `stringzilla::utf8_norm`, Turkish              | 2.35 GB/s |   0.69× | `icu::ComposingNormalizer::normalize_to` | 3.39 GB/s |
| `stringzilla::utf8_norm`, Ukrainian            | 1.81 GB/s |   4.67× | `icu::ComposingNormalizer::normalize_to` |  397 MB/s |
| `stringzilla::utf8_norm`, Vietnamese           |  539 MB/s |   0.52× | `icu::ComposingNormalizer::normalize_to` | 1.02 GB/s |
| `stringzilla::utf8_uncased_order`, Arabic      |  619 MB/s |   3.96× | `icu::CaseMapper::fold_string.eq`        |  157 MB/s |
| `stringzilla::utf8_uncased_order`, Armenian    |  925 MB/s |   6.38× | `icu::CaseMapper::fold_string.eq`        |  145 MB/s |
| `stringzilla::utf8_uncased_order`, Bengali     |  956 MB/s |   3.91× | `icu::CaseMapper::fold_string.eq`        |  244 MB/s |
| `stringzilla::utf8_uncased_order`, Chinese     | 3.09 GB/s |   15.5× | `icu::CaseMapper::fold_string.eq`        |  203 MB/s |
| `stringzilla::utf8_uncased_order`, Czech       | 1.16 GB/s |   12.9× | `icu::CaseMapper::fold_string.eq`        | 91.6 MB/s |
| `stringzilla::utf8_uncased_order`, Dutch       | 1.12 GB/s |   13.6× | `icu::CaseMapper::fold_string.eq`        | 84.0 MB/s |
| `stringzilla::utf8_uncased_order`, English     | 1.03 GB/s |   12.8× | `icu::CaseMapper::fold_string.eq`        | 82.4 MB/s |
| `stringzilla::utf8_uncased_order`, Farsi       |  619 MB/s |   3.94× | `icu::CaseMapper::fold_string.eq`        |  157 MB/s |
| `stringzilla::utf8_uncased_order`, French      | 0.99 GB/s |   11.3× | `icu::CaseMapper::fold_string.eq`        | 89.4 MB/s |
| `stringzilla::utf8_uncased_order`, Georgian    | 1.21 GB/s |   8.13× | `icu::CaseMapper::fold_string.eq`        |  153 MB/s |
| `stringzilla::utf8_uncased_order`, German      | 1.04 GB/s |   13.3× | `icu::CaseMapper::fold_string.eq`        | 80.2 MB/s |
| `stringzilla::utf8_uncased_order`, Greek       |  942 MB/s |   8.73× | `icu::CaseMapper::fold_string.eq`        |  108 MB/s |
| `stringzilla::utf8_uncased_order`, Hebrew      |  710 MB/s |   4.72× | `icu::CaseMapper::fold_string.eq`        |  151 MB/s |
| `stringzilla::utf8_uncased_order`, Hindi       |  765 MB/s |   3.27× | `icu::CaseMapper::fold_string.eq`        |  234 MB/s |
| `stringzilla::utf8_uncased_order`, Italian     | 1.01 GB/s |   12.6× | `icu::CaseMapper::fold_string.eq`        | 81.6 MB/s |
| `stringzilla::utf8_uncased_order`, Japanese    | 2.52 GB/s |   12.1× | `icu::CaseMapper::fold_string.eq`        |  214 MB/s |
| `stringzilla::utf8_uncased_order`, Korean      |  607 MB/s |   3.13× | `icu::CaseMapper::fold_string.eq`        |  194 MB/s |
| `stringzilla::utf8_uncased_order`, Lithuanian  | 1.04 GB/s |   12.7× | `icu::CaseMapper::fold_string.eq`        | 83.5 MB/s |
| `stringzilla::utf8_uncased_order`, Polish      | 1.17 GB/s |   13.7× | `icu::CaseMapper::fold_string.eq`        | 87.6 MB/s |
| `stringzilla::utf8_uncased_order`, Portuguese  | 1.02 GB/s |   12.1× | `icu::CaseMapper::fold_string.eq`        | 86.3 MB/s |
| `stringzilla::utf8_uncased_order`, Russian     | 1.43 GB/s |   11.4× | `icu::CaseMapper::fold_string.eq`        |  129 MB/s |
| `stringzilla::utf8_uncased_order`, Spanish     | 1.06 GB/s |   12.5× | `icu::CaseMapper::fold_string.eq`        | 87.1 MB/s |
| `stringzilla::utf8_uncased_order`, Tamil       | 1.40 GB/s |   6.02× | `icu::CaseMapper::fold_string.eq`        |  238 MB/s |
| `stringzilla::utf8_uncased_order`, Turkish     | 1.28 GB/s |   15.1× | `icu::CaseMapper::fold_string.eq`        | 86.5 MB/s |
| `stringzilla::utf8_uncased_order`, Ukrainian   | 1.27 GB/s |   10.2× | `icu::CaseMapper::fold_string.eq`        |  128 MB/s |
| `stringzilla::utf8_uncased_order`, Vietnamese  |  854 MB/s |   8.17× | `icu::CaseMapper::fold_string.eq`        |  104 MB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `str.casefold.find<per-call fold>`, `regex.finditer<compile+match>`, `str.casefold`, `unicodedata.normalize`, `pyunormalize.normalize`, `str.casefold.eq`, `regex.fullmatch<compile+match>`.

| StringZilla                                    |     Speed | Speedup | Alternative               |     Speed |
| :--------------------------------------------- | --------: | ------: | :------------------------ | --------: |
| `stringzilla.utf8_uncased_fold`, Arabic        | 1.20 GB/s |   4.24× | `icu.CaseMap.foldCase`    |  291 MB/s |
| `stringzilla.utf8_uncased_fold`, Armenian      |  490 MB/s |   1.76× | `icu.CaseMap.foldCase`    |  279 MB/s |
| `stringzilla.utf8_uncased_fold`, Bengali       | 3.08 GB/s |   3.76× | `icu.CaseMap.foldCase`    |  840 MB/s |
| `stringzilla.utf8_uncased_fold`, Chinese       |  305 MB/s |   0.73× | `icu.CaseMap.foldCase`    |  415 MB/s |
| `stringzilla.utf8_uncased_fold`, Czech         |  791 MB/s |   2.32× | `icu.CaseMap.foldCase`    |  342 MB/s |
| `stringzilla.utf8_uncased_fold`, Dutch         | 8.14 GB/s |   26.9× | `icu.CaseMap.foldCase`    |  310 MB/s |
| `stringzilla.utf8_uncased_fold`, English       | 8.37 GB/s |   30.8× | `icu.CaseMap.foldCase`    |  279 MB/s |
| `stringzilla.utf8_uncased_fold`, Farsi         | 1.34 GB/s |   4.19× | `icu.CaseMap.foldCase`    |  329 MB/s |
| `stringzilla.utf8_uncased_fold`, French        |  797 MB/s |   2.52× | `icu.CaseMap.foldCase`    |  316 MB/s |
| `stringzilla.utf8_uncased_fold`, Georgian      |  424 MB/s |   1.77× | `icu.CaseMap.foldCase`    |  239 MB/s |
| `stringzilla.utf8_uncased_fold`, German        | 1.20 GB/s |   4.97× | `icu.CaseMap.foldCase`    |  247 MB/s |
| `stringzilla.utf8_uncased_fold`, Greek         |  836 MB/s |   6.68× | `icu.CaseMap.foldCase`    |  125 MB/s |
| `stringzilla.utf8_uncased_fold`, Hebrew        | 1.42 GB/s |   5.55× | `icu.CaseMap.foldCase`    |  263 MB/s |
| `stringzilla.utf8_uncased_fold`, Hindi         | 3.32 GB/s |   4.52× | `icu.CaseMap.foldCase`    |  752 MB/s |
| `stringzilla.utf8_uncased_fold`, Italian       | 2.15 GB/s |   7.11× | `icu.CaseMap.foldCase`    |  309 MB/s |
| `stringzilla.utf8_uncased_fold`, Japanese      |  979 MB/s |   2.06× | `icu.CaseMap.foldCase`    |  475 MB/s |
| `stringzilla.utf8_uncased_fold`, Korean        |  984 MB/s |   1.40× | `icu.CaseMap.foldCase`    |  705 MB/s |
| `stringzilla.utf8_uncased_fold`, Lithuanian    |  681 MB/s |   2.19× | `icu.CaseMap.foldCase`    |  310 MB/s |
| `stringzilla.utf8_uncased_fold`, Polish        |  773 MB/s |   2.58× | `icu.CaseMap.foldCase`    |  300 MB/s |
| `stringzilla.utf8_uncased_fold`, Portuguese    | 0.99 GB/s |   3.36× | `icu.CaseMap.foldCase`    |  302 MB/s |
| `stringzilla.utf8_uncased_fold`, Russian       |  536 MB/s |   3.44× | `icu.CaseMap.foldCase`    |  156 MB/s |
| `stringzilla.utf8_uncased_fold`, Spanish       | 1.10 GB/s |   3.70× | `icu.CaseMap.foldCase`    |  305 MB/s |
| `stringzilla.utf8_uncased_fold`, Tamil         | 2.86 GB/s |   6.32× | `icu.CaseMap.foldCase`    |  463 MB/s |
| `stringzilla.utf8_uncased_fold`, Turkish       |  711 MB/s |   2.34× | `icu.CaseMap.foldCase`    |  303 MB/s |
| `stringzilla.utf8_uncased_fold`, Ukrainian     |  526 MB/s |   2.99× | `icu.CaseMap.foldCase`    |  176 MB/s |
| `stringzilla.utf8_uncased_fold`, Vietnamese    |  807 MB/s |   3.17× | `icu.CaseMap.foldCase`    |  254 MB/s |
| `stringzilla.utf8_uncased_matches`, Arabic     | 5.12 GB/s |    103× | `icu.StringSearch`        | 50.9 MB/s |
| `stringzilla.utf8_uncased_matches`, Armenian   |  723 MB/s |   11.2× | `icu.StringSearch`        | 64.3 MB/s |
| `stringzilla.utf8_uncased_matches`, Bengali    | 11.2 GB/s |    129× | `icu.StringSearch`        | 89.2 MB/s |
| `stringzilla.utf8_uncased_matches`, Chinese    | 6.88 GB/s |    128× | `icu.StringSearch`        | 54.9 MB/s |
| `stringzilla.utf8_uncased_matches`, Czech      | 1.54 GB/s |   42.6× | `icu.StringSearch`        | 36.9 MB/s |
| `stringzilla.utf8_uncased_matches`, Dutch      | 1.88 GB/s |   52.0× | `icu.StringSearch`        | 37.1 MB/s |
| `stringzilla.utf8_uncased_matches`, English    | 2.32 GB/s |   63.1× | `icu.StringSearch`        | 37.6 MB/s |
| `stringzilla.utf8_uncased_matches`, Farsi      | 10.0 GB/s |    176× | `icu.StringSearch`        | 58.2 MB/s |
| `stringzilla.utf8_uncased_matches`, French     | 1.88 GB/s |   51.7× | `icu.StringSearch`        | 37.3 MB/s |
| `stringzilla.utf8_uncased_matches`, Georgian   | 1.30 GB/s |   14.4× | `icu.StringSearch`        | 92.6 MB/s |
| `stringzilla.utf8_uncased_matches`, German     | 1.89 GB/s |   52.3× | `icu.StringSearch`        | 37.0 MB/s |
| `stringzilla.utf8_uncased_matches`, Greek      |  932 MB/s |   16.8× | `icu.StringSearch`        | 55.5 MB/s |
| `stringzilla.utf8_uncased_matches`, Hebrew     | 6.08 GB/s |    102× | `icu.StringSearch`        | 60.8 MB/s |
| `stringzilla.utf8_uncased_matches`, Hindi      | 5.43 GB/s |   61.6× | `icu.StringSearch`        | 90.3 MB/s |
| `stringzilla.utf8_uncased_matches`, Italian    | 2.33 GB/s |   62.4× | `icu.StringSearch`        | 38.2 MB/s |
| `stringzilla.utf8_uncased_matches`, Japanese   | 5.38 GB/s |   84.4× | `icu.StringSearch`        | 65.3 MB/s |
| `stringzilla.utf8_uncased_matches`, Korean     | 13.5 GB/s |    342× | `icu.StringSearch`        | 40.4 MB/s |
| `stringzilla.utf8_uncased_matches`, Lithuanian | 2.23 GB/s |   61.8× | `icu.StringSearch`        | 36.9 MB/s |
| `stringzilla.utf8_uncased_matches`, Polish     | 2.16 GB/s |   59.2× | `icu.StringSearch`        | 37.3 MB/s |
| `stringzilla.utf8_uncased_matches`, Portuguese | 2.33 GB/s |   63.8× | `icu.StringSearch`        | 37.5 MB/s |
| `stringzilla.utf8_uncased_matches`, Russian    | 1.07 GB/s |   17.9× | `icu.StringSearch`        | 61.4 MB/s |
| `stringzilla.utf8_uncased_matches`, Spanish    | 2.18 GB/s |   59.5× | `icu.StringSearch`        | 37.5 MB/s |
| `stringzilla.utf8_uncased_matches`, Tamil      | 6.72 GB/s |   74.0× | `icu.StringSearch`        | 93.0 MB/s |
| `stringzilla.utf8_uncased_matches`, Turkish    | 2.38 GB/s |   63.3× | `icu.StringSearch`        | 38.6 MB/s |
| `stringzilla.utf8_uncased_matches`, Ukrainian  | 1.68 GB/s |   27.8× | `icu.StringSearch`        | 62.0 MB/s |
| `stringzilla.utf8_uncased_matches`, Vietnamese | 1.23 GB/s |   35.2× | `icu.StringSearch`        | 35.9 MB/s |
| `stringzilla.utf8_norm`, Arabic                |  583 MB/s |   1.18× | `icu.Normalizer2`         |  495 MB/s |
| `stringzilla.utf8_norm`, Armenian              |  555 MB/s |   1.08× | `icu.Normalizer2`         |  514 MB/s |
| `stringzilla.utf8_norm`, Bengali               |  292 MB/s |   0.73× | `icu.Normalizer2`         |  399 MB/s |
| `stringzilla.utf8_norm`, Chinese               |  657 MB/s |   0.83× | `icu.Normalizer2`         |  790 MB/s |
| `stringzilla.utf8_norm`, Czech                 | 1.59 GB/s |   2.82× | `icu.Normalizer2`         |  576 MB/s |
| `stringzilla.utf8_norm`, Dutch                 | 3.47 GB/s |   6.80× | `icu.Normalizer2`         |  523 MB/s |
| `stringzilla.utf8_norm`, English               | 3.34 GB/s |   6.59× | `icu.Normalizer2`         |  519 MB/s |
| `stringzilla.utf8_norm`, Farsi                 |  523 MB/s |   1.06× | `icu.Normalizer2`         |  492 MB/s |
| `stringzilla.utf8_norm`, French                | 1.56 GB/s |   2.96× | `icu.Normalizer2`         |  539 MB/s |
| `stringzilla.utf8_norm`, Georgian              |  613 MB/s |   0.82× | `icu.Normalizer2`         |  751 MB/s |
| `stringzilla.utf8_norm`, German                | 2.39 GB/s |   4.65× | `icu.Normalizer2`         |  526 MB/s |
| `stringzilla.utf8_norm`, Greek                 |  562 MB/s |   1.11× | `icu.Normalizer2`         |  509 MB/s |
| `stringzilla.utf8_norm`, Hebrew                |  528 MB/s |   1.11× | `icu.Normalizer2`         |  476 MB/s |
| `stringzilla.utf8_norm`, Hindi                 |  491 MB/s |   0.82× | `icu.Normalizer2`         |  600 MB/s |
| `stringzilla.utf8_norm`, Italian               | 2.99 GB/s |   5.87× | `icu.Normalizer2`         |  522 MB/s |
| `stringzilla.utf8_norm`, Japanese              |  591 MB/s |   0.74× | `icu.Normalizer2`         |  799 MB/s |
| `stringzilla.utf8_norm`, Korean                |  498 MB/s |   0.76× | `icu.Normalizer2`         |  652 MB/s |
| `stringzilla.utf8_norm`, Lithuanian            | 1.31 GB/s |   2.57× | `icu.Normalizer2`         |  521 MB/s |
| `stringzilla.utf8_norm`, Polish                | 1.59 GB/s |   3.03× | `icu.Normalizer2`         |  538 MB/s |
| `stringzilla.utf8_norm`, Portuguese            | 2.05 GB/s |   3.91× | `icu.Normalizer2`         |  536 MB/s |
| `stringzilla.utf8_norm`, Russian               | 1.60 GB/s |   3.21× | `icu.Normalizer2`         |  509 MB/s |
| `stringzilla.utf8_norm`, Spanish               | 2.31 GB/s |   4.46× | `icu.Normalizer2`         |  530 MB/s |
| `stringzilla.utf8_norm`, Tamil                 |  352 MB/s |   0.80× | `icu.Normalizer2`         |  439 MB/s |
| `stringzilla.utf8_norm`, Turkish               | 1.66 GB/s |   3.20× | `icu.Normalizer2`         |  530 MB/s |
| `stringzilla.utf8_norm`, Ukrainian             | 1.32 GB/s |   2.57× | `icu.Normalizer2`         |  526 MB/s |
| `stringzilla.utf8_norm`, Vietnamese            |  501 MB/s |   1.01× | `icu.Normalizer2`         |  497 MB/s |
| `stringzilla.utf8_uncased_order`, Arabic       |  167 MB/s |   3.60× | `icu.CaseMap.foldCase.eq` | 46.3 MB/s |
| `stringzilla.utf8_uncased_order`, Armenian     |  218 MB/s |   3.67× | `icu.CaseMap.foldCase.eq` | 59.4 MB/s |
| `stringzilla.utf8_uncased_order`, Bengali      |  290 MB/s |   3.40× | `icu.CaseMap.foldCase.eq` | 85.4 MB/s |
| `stringzilla.utf8_uncased_order`, Chinese      |  977 MB/s |   4.27× | `icu.CaseMap.foldCase.eq` |  229 MB/s |
| `stringzilla.utf8_uncased_order`, Czech        |  141 MB/s |   4.09× | `icu.CaseMap.foldCase.eq` | 34.6 MB/s |
| `stringzilla.utf8_uncased_order`, Dutch        |  126 MB/s |   4.35× | `icu.CaseMap.foldCase.eq` | 28.9 MB/s |
| `stringzilla.utf8_uncased_order`, English      |  119 MB/s |   4.34× | `icu.CaseMap.foldCase.eq` | 27.4 MB/s |
| `stringzilla.utf8_uncased_order`, Farsi        |  152 MB/s |   3.46× | `icu.CaseMap.foldCase.eq` | 43.8 MB/s |
| `stringzilla.utf8_uncased_order`, French       |  121 MB/s |   4.08× | `icu.CaseMap.foldCase.eq` | 29.6 MB/s |
| `stringzilla.utf8_uncased_order`, Georgian     |  343 MB/s |   3.93× | `icu.CaseMap.foldCase.eq` | 87.3 MB/s |
| `stringzilla.utf8_uncased_order`, German       |  139 MB/s |   4.38× | `icu.CaseMap.foldCase.eq` | 31.8 MB/s |
| `stringzilla.utf8_uncased_order`, Greek        |  188 MB/s |   4.22× | `icu.CaseMap.foldCase.eq` | 44.7 MB/s |
| `stringzilla.utf8_uncased_order`, Hebrew       |  167 MB/s |   3.63× | `icu.CaseMap.foldCase.eq` | 45.9 MB/s |
| `stringzilla.utf8_uncased_order`, Hindi        |  227 MB/s |   3.32× | `icu.CaseMap.foldCase.eq` | 68.2 MB/s |
| `stringzilla.utf8_uncased_order`, Italian      |  126 MB/s |   4.26× | `icu.CaseMap.foldCase.eq` | 29.5 MB/s |
| `stringzilla.utf8_uncased_order`, Japanese     |  913 MB/s |   4.27× | `icu.CaseMap.foldCase.eq` |  214 MB/s |
| `stringzilla.utf8_uncased_order`, Korean       |  180 MB/s |   3.33× | `icu.CaseMap.foldCase.eq` | 54.2 MB/s |
| `stringzilla.utf8_uncased_order`, Lithuanian   |  157 MB/s |   4.25× | `icu.CaseMap.foldCase.eq` | 36.9 MB/s |
| `stringzilla.utf8_uncased_order`, Polish       |  148 MB/s |   4.16× | `icu.CaseMap.foldCase.eq` | 35.5 MB/s |
| `stringzilla.utf8_uncased_order`, Portuguese   |  118 MB/s |   4.17× | `icu.CaseMap.foldCase.eq` | 28.3 MB/s |
| `stringzilla.utf8_uncased_order`, Russian      |  232 MB/s |   4.60× | `icu.CaseMap.foldCase.eq` | 50.5 MB/s |
| `stringzilla.utf8_uncased_order`, Spanish      |  120 MB/s |   4.21× | `icu.CaseMap.foldCase.eq` | 28.5 MB/s |
| `stringzilla.utf8_uncased_order`, Tamil        |  379 MB/s |   3.56× | `icu.CaseMap.foldCase.eq` |  107 MB/s |
| `stringzilla.utf8_uncased_order`, Turkish      |  160 MB/s |   4.19× | `icu.CaseMap.foldCase.eq` | 38.1 MB/s |
| `stringzilla.utf8_uncased_order`, Ukrainian    |  225 MB/s |   4.46× | `icu.CaseMap.foldCase.eq` | 50.5 MB/s |
| `stringzilla.utf8_uncased_order`, Vietnamese   |  110 MB/s |   4.01× | `icu.CaseMap.foldCase.eq` | 27.5 MB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `std::to_lowercase`, `unicode-normalization::nfc`, `pcre2::pre-jit`, `pcre2::jit-on-fly`, `pcre2::no-jit`, `unicase::eq`, `std::to_lowercase.eq`.

| StringZilla                                    |     Speed | Speedup | Alternative                              |     Speed |
| :--------------------------------------------- | --------: | ------: | :--------------------------------------- | --------: |
| `stringzilla::utf8_uncased_fold`, Arabic       | 2.31 GB/s |   6.31× | `icu::CaseMapper::fold`                  |  374 MB/s |
| `stringzilla::utf8_uncased_fold`, Armenian     |  977 MB/s |   2.63× | `icu::CaseMapper::fold`                  |  371 MB/s |
| `stringzilla::utf8_uncased_fold`, Bengali      | 6.59 GB/s |   10.8× | `icu::CaseMapper::fold`                  |  626 MB/s |
| `stringzilla::utf8_uncased_fold`, Chinese      |  605 MB/s |   1.19× | `icu::CaseMapper::fold`                  |  510 MB/s |
| `stringzilla::utf8_uncased_fold`, Czech        | 1.35 GB/s |   7.18× | `icu::CaseMapper::fold`                  |  192 MB/s |
| `stringzilla::utf8_uncased_fold`, Dutch        | 14.9 GB/s |   77.1× | `icu::CaseMapper::fold`                  |  198 MB/s |
| `stringzilla::utf8_uncased_fold`, English      | 15.7 GB/s |   91.9× | `icu::CaseMapper::fold`                  |  175 MB/s |
| `stringzilla::utf8_uncased_fold`, Farsi        | 2.66 GB/s |   6.29× | `icu::CaseMapper::fold`                  |  433 MB/s |
| `stringzilla::utf8_uncased_fold`, French       | 1.39 GB/s |   7.79× | `icu::CaseMapper::fold`                  |  183 MB/s |
| `stringzilla::utf8_uncased_fold`, Georgian     |  810 MB/s |   2.67× | `icu::CaseMapper::fold`                  |  304 MB/s |
| `stringzilla::utf8_uncased_fold`, German       | 2.27 GB/s |   12.9× | `icu::CaseMapper::fold`                  |  180 MB/s |
| `stringzilla::utf8_uncased_fold`, Greek        | 1.79 GB/s |   8.05× | `icu::CaseMapper::fold`                  |  227 MB/s |
| `stringzilla::utf8_uncased_fold`, Hebrew       | 2.83 GB/s |   8.18× | `icu::CaseMapper::fold`                  |  354 MB/s |
| `stringzilla::utf8_uncased_fold`, Hindi        | 7.24 GB/s |   12.8× | `icu::CaseMapper::fold`                  |  577 MB/s |
| `stringzilla::utf8_uncased_fold`, Italian      | 4.07 GB/s |   23.5× | `icu::CaseMapper::fold`                  |  177 MB/s |
| `stringzilla::utf8_uncased_fold`, Japanese     | 2.01 GB/s |   3.97× | `icu::CaseMapper::fold`                  |  518 MB/s |
| `stringzilla::utf8_uncased_fold`, Korean       | 2.01 GB/s |   4.32× | `icu::CaseMapper::fold`                  |  476 MB/s |
| `stringzilla::utf8_uncased_fold`, Lithuanian   | 1.18 GB/s |   7.34× | `icu::CaseMapper::fold`                  |  164 MB/s |
| `stringzilla::utf8_uncased_fold`, Polish       | 1.31 GB/s |   7.18× | `icu::CaseMapper::fold`                  |  187 MB/s |
| `stringzilla::utf8_uncased_fold`, Portuguese   | 1.70 GB/s |   9.15× | `icu::CaseMapper::fold`                  |  190 MB/s |
| `stringzilla::utf8_uncased_fold`, Russian      | 1.05 GB/s |   4.02× | `icu::CaseMapper::fold`                  |  268 MB/s |
| `stringzilla::utf8_uncased_fold`, Spanish      | 1.94 GB/s |   9.98× | `icu::CaseMapper::fold`                  |  199 MB/s |
| `stringzilla::utf8_uncased_fold`, Tamil        | 5.91 GB/s |   10.4× | `icu::CaseMapper::fold`                  |  581 MB/s |
| `stringzilla::utf8_uncased_fold`, Turkish      | 1.21 GB/s |   7.12× | `icu::CaseMapper::fold`                  |  174 MB/s |
| `stringzilla::utf8_uncased_fold`, Ukrainian    | 1.06 GB/s |   3.95× | `icu::CaseMapper::fold`                  |  276 MB/s |
| `stringzilla::utf8_uncased_fold`, Vietnamese   | 1.38 GB/s |   6.70× | `icu::CaseMapper::fold`                  |  211 MB/s |
| `stringzilla::utf8_uncased_search`, Arabic     | 16.8 GB/s |   59.6× | `memchr::Finder<icu-fold>`               |  288 MB/s |
| `stringzilla::utf8_uncased_search`, Armenian   | 1.41 GB/s |   4.91× | `memchr::Finder<icu-fold>`               |  294 MB/s |
| `stringzilla::utf8_uncased_search`, Bengali    | 24.0 GB/s |   54.8× | `memchr::Finder<icu-fold>`               |  448 MB/s |
| `stringzilla::utf8_uncased_search`, Chinese    | 16.8 GB/s |   44.7× | `memchr::Finder<icu-fold>`               |  386 MB/s |
| `stringzilla::utf8_uncased_search`, Czech      | 3.28 GB/s |   21.3× | `memchr::Finder<icu-fold>`               |  157 MB/s |
| `stringzilla::utf8_uncased_search`, Dutch      | 5.66 GB/s |   35.9× | `memchr::Finder<icu-fold>`               |  161 MB/s |
| `stringzilla::utf8_uncased_search`, English    | 6.23 GB/s |   42.4× | `memchr::Finder<icu-fold>`               |  151 MB/s |
| `stringzilla::utf8_uncased_search`, Farsi      | 26.0 GB/s |   84.2× | `memchr::Finder<icu-fold>`               |  316 MB/s |
| `stringzilla::utf8_uncased_search`, French     | 4.49 GB/s |   28.9× | `memchr::Finder<icu-fold>`               |  159 MB/s |
| `stringzilla::utf8_uncased_search`, Georgian   | 2.90 GB/s |   10.4× | `memchr::Finder<icu-fold>`               |  286 MB/s |
| `stringzilla::utf8_uncased_search`, German     | 4.79 GB/s |   32.5× | `memchr::Finder<icu-fold>`               |  151 MB/s |
| `stringzilla::utf8_uncased_search`, Greek      | 2.06 GB/s |   10.4× | `memchr::Finder<icu-fold>`               |  203 MB/s |
| `stringzilla::utf8_uncased_search`, Hebrew     | 20.1 GB/s |   74.6× | `memchr::Finder<icu-fold>`               |  276 MB/s |
| `stringzilla::utf8_uncased_search`, Hindi      | 16.9 GB/s |   41.3× | `memchr::Finder<icu-fold>`               |  419 MB/s |
| `stringzilla::utf8_uncased_search`, Italian    | 6.01 GB/s |   40.2× | `memchr::Finder<icu-fold>`               |  153 MB/s |
| `stringzilla::utf8_uncased_search`, Japanese   | 13.8 GB/s |   36.3× | `memchr::Finder<icu-fold>`               |  389 MB/s |
| `stringzilla::utf8_uncased_search`, Korean     | 29.1 GB/s |   90.0× | `memchr::Finder<icu-fold>`               |  331 MB/s |
| `stringzilla::utf8_uncased_search`, Lithuanian | 5.11 GB/s |   35.8× | `memchr::Finder<icu-fold>`               |  146 MB/s |
| `stringzilla::utf8_uncased_search`, Polish     | 5.13 GB/s |   34.3× | `memchr::Finder<icu-fold>`               |  153 MB/s |
| `stringzilla::utf8_uncased_search`, Portuguese | 5.77 GB/s |   37.7× | `memchr::Finder<icu-fold>`               |  157 MB/s |
| `stringzilla::utf8_uncased_search`, Russian    | 2.21 GB/s |   10.1× | `memchr::Finder<icu-fold>`               |  224 MB/s |
| `stringzilla::utf8_uncased_search`, Spanish    | 5.44 GB/s |   35.1× | `memchr::Finder<icu-fold>`               |  159 MB/s |
| `stringzilla::utf8_uncased_search`, Tamil      | 14.0 GB/s |   38.8× | `memchr::Finder<icu-fold>`               |  368 MB/s |
| `stringzilla::utf8_uncased_search`, Turkish    | 5.81 GB/s |   39.1× | `memchr::Finder<icu-fold>`               |  152 MB/s |
| `stringzilla::utf8_uncased_search`, Ukrainian  | 3.63 GB/s |   16.3× | `memchr::Finder<icu-fold>`               |  228 MB/s |
| `stringzilla::utf8_uncased_search`, Vietnamese | 2.53 GB/s |   14.4× | `memchr::Finder<icu-fold>`               |  180 MB/s |
| `stringzilla::utf8_norm`, Arabic               | 1.14 GB/s |   2.01× | `icu::ComposingNormalizer::normalize_to` |  579 MB/s |
| `stringzilla::utf8_norm`, Armenian             | 1.00 GB/s |   1.79× | `icu::ComposingNormalizer::normalize_to` |  572 MB/s |
| `stringzilla::utf8_norm`, Bengali              |  592 MB/s |   1.55× | `icu::ComposingNormalizer::normalize_to` |  382 MB/s |
| `stringzilla::utf8_norm`, Chinese              | 1.51 GB/s |   2.00× | `icu::ComposingNormalizer::normalize_to` |  774 MB/s |
| `stringzilla::utf8_norm`, Czech                | 15.5 GB/s |   2.60× | `icu::ComposingNormalizer::normalize_to` | 5.94 GB/s |
| `stringzilla::utf8_norm`, Dutch                | 41.9 GB/s |   6.73× | `icu::ComposingNormalizer::normalize_to` | 6.23 GB/s |
| `stringzilla::utf8_norm`, English              | 23.5 GB/s |   4.03× | `icu::ComposingNormalizer::normalize_to` | 5.82 GB/s |
| `stringzilla::utf8_norm`, Farsi                |  983 MB/s |   1.77× | `icu::ComposingNormalizer::normalize_to` |  555 MB/s |
| `stringzilla::utf8_norm`, French               | 13.8 GB/s |   2.48× | `icu::ComposingNormalizer::normalize_to` | 5.57 GB/s |
| `stringzilla::utf8_norm`, Georgian             | 1.26 GB/s |   1.77× | `icu::ComposingNormalizer::normalize_to` |  728 MB/s |
| `stringzilla::utf8_norm`, German               | 17.9 GB/s |   3.14× | `icu::ComposingNormalizer::normalize_to` | 5.71 GB/s |
| `stringzilla::utf8_norm`, Greek                | 1.14 GB/s |   1.83× | `icu::ComposingNormalizer::normalize_to` |  635 MB/s |
| `stringzilla::utf8_norm`, Hebrew               |  985 MB/s |   1.67× | `icu::ComposingNormalizer::normalize_to` |  590 MB/s |
| `stringzilla::utf8_norm`, Hindi                | 1.01 GB/s |   1.96× | `icu::ComposingNormalizer::normalize_to` |  525 MB/s |
| `stringzilla::utf8_norm`, Italian              | 29.5 GB/s |   4.81× | `icu::ComposingNormalizer::normalize_to` | 6.14 GB/s |
| `stringzilla::utf8_norm`, Japanese             | 1.37 GB/s |   1.88× | `icu::ComposingNormalizer::normalize_to` |  750 MB/s |
| `stringzilla::utf8_norm`, Korean               | 1.10 GB/s |   1.65× | `icu::ComposingNormalizer::normalize_to` |  679 MB/s |
| `stringzilla::utf8_norm`, Lithuanian           | 9.51 GB/s |   1.82× | `icu::ComposingNormalizer::normalize_to` | 5.23 GB/s |
| `stringzilla::utf8_norm`, Polish               | 12.4 GB/s |   2.22× | `icu::ComposingNormalizer::normalize_to` | 5.60 GB/s |
| `stringzilla::utf8_norm`, Portuguese           | 19.6 GB/s |   3.22× | `icu::ComposingNormalizer::normalize_to` | 6.10 GB/s |
| `stringzilla::utf8_norm`, Russian              | 11.6 GB/s |   20.7× | `icu::ComposingNormalizer::normalize_to` |  577 MB/s |
| `stringzilla::utf8_norm`, Spanish              | 21.2 GB/s |   3.54× | `icu::ComposingNormalizer::normalize_to` | 6.01 GB/s |
| `stringzilla::utf8_norm`, Tamil                |  887 MB/s |   2.40× | `icu::ComposingNormalizer::normalize_to` |  370 MB/s |
| `stringzilla::utf8_norm`, Turkish              | 13.5 GB/s |   2.38× | `icu::ComposingNormalizer::normalize_to` | 5.66 GB/s |
| `stringzilla::utf8_norm`, Ukrainian            | 5.80 GB/s |   9.86× | `icu::ComposingNormalizer::normalize_to` |  602 MB/s |
| `stringzilla::utf8_norm`, Vietnamese           | 1.04 GB/s |   0.45× | `icu::ComposingNormalizer::normalize_to` | 2.33 GB/s |
| `stringzilla::utf8_uncased_order`, Arabic      | 1.19 GB/s |   4.44× | `icu::CaseMapper::fold_string.eq`        |  274 MB/s |
| `stringzilla::utf8_uncased_order`, Armenian    | 1.70 GB/s |   7.26× | `icu::CaseMapper::fold_string.eq`        |  240 MB/s |
| `stringzilla::utf8_uncased_order`, Bengali     | 1.79 GB/s |   4.40× | `icu::CaseMapper::fold_string.eq`        |  416 MB/s |
| `stringzilla::utf8_uncased_order`, Chinese     | 5.46 GB/s |   16.1× | `icu::CaseMapper::fold_string.eq`        |  348 MB/s |
| `stringzilla::utf8_uncased_order`, Czech       | 2.37 GB/s |   18.1× | `icu::CaseMapper::fold_string.eq`        |  134 MB/s |
| `stringzilla::utf8_uncased_order`, Dutch       | 2.47 GB/s |   20.8× | `icu::CaseMapper::fold_string.eq`        |  122 MB/s |
| `stringzilla::utf8_uncased_order`, English     | 2.39 GB/s |   20.1× | `icu::CaseMapper::fold_string.eq`        |  122 MB/s |
| `stringzilla::utf8_uncased_order`, Farsi       | 1.26 GB/s |   5.07× | `icu::CaseMapper::fold_string.eq`        |  255 MB/s |
| `stringzilla::utf8_uncased_order`, French      | 1.88 GB/s |   14.8× | `icu::CaseMapper::fold_string.eq`        |  130 MB/s |
| `stringzilla::utf8_uncased_order`, Georgian    | 2.28 GB/s |   8.60× | `icu::CaseMapper::fold_string.eq`        |  272 MB/s |
| `stringzilla::utf8_uncased_order`, German      | 2.27 GB/s |   19.4× | `icu::CaseMapper::fold_string.eq`        |  120 MB/s |
| `stringzilla::utf8_uncased_order`, Greek       | 1.52 GB/s |   9.52× | `icu::CaseMapper::fold_string.eq`        |  164 MB/s |
| `stringzilla::utf8_uncased_order`, Hebrew      | 1.29 GB/s |   5.33× | `icu::CaseMapper::fold_string.eq`        |  248 MB/s |
| `stringzilla::utf8_uncased_order`, Hindi       | 1.51 GB/s |   4.16× | `icu::CaseMapper::fold_string.eq`        |  373 MB/s |
| `stringzilla::utf8_uncased_order`, Italian     | 2.32 GB/s |   19.5× | `icu::CaseMapper::fold_string.eq`        |  122 MB/s |
| `stringzilla::utf8_uncased_order`, Japanese    | 4.91 GB/s |   13.4× | `icu::CaseMapper::fold_string.eq`        |  376 MB/s |
| `stringzilla::utf8_uncased_order`, Korean      | 1.21 GB/s |   3.91× | `icu::CaseMapper::fold_string.eq`        |  316 MB/s |
| `stringzilla::utf8_uncased_order`, Lithuanian  | 1.99 GB/s |   15.9× | `icu::CaseMapper::fold_string.eq`        |  128 MB/s |
| `stringzilla::utf8_uncased_order`, Polish      | 2.30 GB/s |   17.9× | `icu::CaseMapper::fold_string.eq`        |  132 MB/s |
| `stringzilla::utf8_uncased_order`, Portuguese  | 2.32 GB/s |   18.5× | `icu::CaseMapper::fold_string.eq`        |  128 MB/s |
| `stringzilla::utf8_uncased_order`, Russian     | 2.43 GB/s |   12.7× | `icu::CaseMapper::fold_string.eq`        |  196 MB/s |
| `stringzilla::utf8_uncased_order`, Spanish     | 2.19 GB/s |   17.4× | `icu::CaseMapper::fold_string.eq`        |  129 MB/s |
| `stringzilla::utf8_uncased_order`, Tamil       | 2.84 GB/s |   7.15× | `icu::CaseMapper::fold_string.eq`        |  406 MB/s |
| `stringzilla::utf8_uncased_order`, Turkish     | 2.73 GB/s |   20.8× | `icu::CaseMapper::fold_string.eq`        |  135 MB/s |
| `stringzilla::utf8_uncased_order`, Ukrainian   | 2.30 GB/s |   12.1× | `icu::CaseMapper::fold_string.eq`        |  195 MB/s |
| `stringzilla::utf8_uncased_order`, Vietnamese  | 1.64 GB/s |   10.8× | `icu::CaseMapper::fold_string.eq`        |  155 MB/s |

> Measured November 27, 2026.

### Python

Also benchmarked: `str.casefold.find<per-call fold>`, `regex.finditer<compile+match>`, `str.casefold`, `unicodedata.normalize`, `pyunormalize.normalize`, `str.casefold.eq`, `regex.fullmatch<compile+match>`.

| StringZilla                                    |     Speed | Speedup | Alternative               |      Speed |
| :--------------------------------------------- | --------: | ------: | :------------------------ | ---------: |
| `stringzilla.utf8_uncased_fold`, Arabic        | 2.30 GB/s |   4.91× | `icu.CaseMap.foldCase`    |   480 MB/s |
| `stringzilla.utf8_uncased_fold`, Armenian      |  975 MB/s |   2.10× | `icu.CaseMap.foldCase`    |   464 MB/s |
| `stringzilla.utf8_uncased_fold`, Bengali       | 6.53 GB/s |   4.45× | `icu.CaseMap.foldCase`    |  1.46 GB/s |
| `stringzilla.utf8_uncased_fold`, Chinese       |  607 MB/s |   0.78× | `icu.CaseMap.foldCase`    |   779 MB/s |
| `stringzilla.utf8_uncased_fold`, Czech         | 1.36 GB/s |   2.42× | `icu.CaseMap.foldCase`    |   574 MB/s |
| `stringzilla.utf8_uncased_fold`, Dutch         | 14.7 GB/s |   29.4× | `icu.CaseMap.foldCase`    |   512 MB/s |
| `stringzilla.utf8_uncased_fold`, English       | 15.4 GB/s |   34.4× | `icu.CaseMap.foldCase`    |   457 MB/s |
| `stringzilla.utf8_uncased_fold`, Farsi         | 2.64 GB/s |   5.20× | `icu.CaseMap.foldCase`    |   520 MB/s |
| `stringzilla.utf8_uncased_fold`, French        | 1.39 GB/s |   2.73× | `icu.CaseMap.foldCase`    |   522 MB/s |
| `stringzilla.utf8_uncased_fold`, Georgian      |  806 MB/s |   1.94× | `icu.CaseMap.foldCase`    |   415 MB/s |
| `stringzilla.utf8_uncased_fold`, German        | 2.35 GB/s |   6.22× | `icu.CaseMap.foldCase`    |   387 MB/s |
| `stringzilla.utf8_uncased_fold`, Greek         | 1.78 GB/s |   9.19× | `icu.CaseMap.foldCase`    |   198 MB/s |
| `stringzilla.utf8_uncased_fold`, Hebrew        | 2.82 GB/s |   6.66× | `icu.CaseMap.foldCase`    |   434 MB/s |
| `stringzilla.utf8_uncased_fold`, Hindi         | 7.13 GB/s |   5.92× | `icu.CaseMap.foldCase`    |  1.21 GB/s |
| `stringzilla.utf8_uncased_fold`, Italian       | 4.04 GB/s |   8.06× | `icu.CaseMap.foldCase`    |   513 MB/s |
| `stringzilla.utf8_uncased_fold`, Japanese      | 1.97 GB/s |   2.37× | `icu.CaseMap.foldCase`    |   851 MB/s |
| `stringzilla.utf8_uncased_fold`, Korean        | 1.95 GB/s |   1.73× | `icu.CaseMap.foldCase`    |  1.13 GB/s |
| `stringzilla.utf8_uncased_fold`, Lithuanian    | 1.17 GB/s |   2.35× | `icu.CaseMap.foldCase`    |   512 MB/s |
| `stringzilla.utf8_uncased_fold`, Polish        | 1.31 GB/s |   2.66× | `icu.CaseMap.foldCase`    |   504 MB/s |
| `stringzilla.utf8_uncased_fold`, Portuguese    | 1.70 GB/s |   3.49× | `icu.CaseMap.foldCase`    |   499 MB/s |
| `stringzilla.utf8_uncased_fold`, Russian       | 1.05 GB/s |   4.17× | `icu.CaseMap.foldCase`    |   258 MB/s |
| `stringzilla.utf8_uncased_fold`, Spanish       | 1.93 GB/s |   3.91× | `icu.CaseMap.foldCase`    |   505 MB/s |
| `stringzilla.utf8_uncased_fold`, Tamil         | 5.89 GB/s |   7.74× | `icu.CaseMap.foldCase`    |   779 MB/s |
| `stringzilla.utf8_uncased_fold`, Turkish       | 1.21 GB/s |   2.42× | `icu.CaseMap.foldCase`    |   509 MB/s |
| `stringzilla.utf8_uncased_fold`, Ukrainian     | 1.08 GB/s |   3.76× | `icu.CaseMap.foldCase`    |   294 MB/s |
| `stringzilla.utf8_uncased_fold`, Vietnamese    | 1.40 GB/s |   3.49× | `icu.CaseMap.foldCase`    |   410 MB/s |
| `stringzilla.utf8_uncased_matches`, Arabic     | 13.1 GB/s |    104× | `icu.StringSearch`        |   129 MB/s |
| `stringzilla.utf8_uncased_matches`, Armenian   | 1.38 GB/s |   7.61× | `icu.StringSearch`        |   186 MB/s |
| `stringzilla.utf8_uncased_matches`, Bengali    | 22.2 GB/s |   96.2× | `icu.StringSearch`        |   237 MB/s |
| `stringzilla.utf8_uncased_matches`, Chinese    | 14.2 GB/s |    105× | `icu.StringSearch`        |   139 MB/s |
| `stringzilla.utf8_uncased_matches`, Czech      | 3.26 GB/s |   32.2× | `icu.StringSearch`        |   104 MB/s |
| `stringzilla.utf8_uncased_matches`, Dutch      | 4.54 GB/s |   43.8× | `icu.StringSearch`        |   106 MB/s |
| `stringzilla.utf8_uncased_matches`, English    | 5.62 GB/s |   51.9× | `icu.StringSearch`        |   111 MB/s |
| `stringzilla.utf8_uncased_matches`, Farsi      | 21.5 GB/s |    145× | `icu.StringSearch`        |   152 MB/s |
| `stringzilla.utf8_uncased_matches`, French     | 4.37 GB/s |   41.9× | `icu.StringSearch`        |   107 MB/s |
| `stringzilla.utf8_uncased_matches`, Georgian   | 2.82 GB/s |   11.1× | `icu.StringSearch`        |   261 MB/s |
| `stringzilla.utf8_uncased_matches`, German     | 4.43 GB/s |   42.3× | `icu.StringSearch`        |   107 MB/s |
| `stringzilla.utf8_uncased_matches`, Greek      | 2.03 GB/s |   13.3× | `icu.StringSearch`        |   157 MB/s |
| `stringzilla.utf8_uncased_matches`, Hebrew     | 15.7 GB/s |   88.2× | `icu.StringSearch`        |   182 MB/s |
| `stringzilla.utf8_uncased_matches`, Hindi      | 13.4 GB/s |   54.9× | `icu.StringSearch`        |   250 MB/s |
| `stringzilla.utf8_uncased_matches`, Italian    | 5.76 GB/s |   54.5× | `icu.StringSearch`        |   108 MB/s |
| `stringzilla.utf8_uncased_matches`, Japanese   | 12.1 GB/s |   77.7× | `icu.StringSearch`        |   159 MB/s |
| `stringzilla.utf8_uncased_matches`, Korean     | 28.0 GB/s |    313× | `icu.StringSearch`        |  91.6 MB/s |
| `stringzilla.utf8_uncased_matches`, Lithuanian | 5.07 GB/s |   52.2× | `icu.StringSearch`        |  99.5 MB/s |
| `stringzilla.utf8_uncased_matches`, Polish     | 4.90 GB/s |   49.0× | `icu.StringSearch`        |   102 MB/s |
| `stringzilla.utf8_uncased_matches`, Portuguese | 5.57 GB/s |   54.3× | `icu.StringSearch`        |   105 MB/s |
| `stringzilla.utf8_uncased_matches`, Russian    | 2.22 GB/s |   14.0× | `icu.StringSearch`        |   162 MB/s |
| `stringzilla.utf8_uncased_matches`, Spanish    | 5.16 GB/s |   49.6× | `icu.StringSearch`        |   107 MB/s |
| `stringzilla.utf8_uncased_matches`, Tamil      | 13.8 GB/s |   53.3× | `icu.StringSearch`        |   264 MB/s |
| `stringzilla.utf8_uncased_matches`, Turkish    | 5.60 GB/s |   52.0× | `icu.StringSearch`        |   110 MB/s |
| `stringzilla.utf8_uncased_matches`, Ukrainian  | 3.59 GB/s |   21.5× | `icu.StringSearch`        |   171 MB/s |
| `stringzilla.utf8_uncased_matches`, Vietnamese | 2.51 GB/s |   27.9× | `icu.StringSearch`        |  91.9 MB/s |
| `stringzilla.utf8_norm`, Arabic                | 1.14 GB/s |   1.10× | `icu.Normalizer2`         |  1.04 GB/s |
| `stringzilla.utf8_norm`, Armenian              | 1.02 GB/s |   0.97× | `icu.Normalizer2`         |  1.05 GB/s |
| `stringzilla.utf8_norm`, Bengali               |  583 MB/s |   0.66× | `icu.Normalizer2`         |   883 MB/s |
| `stringzilla.utf8_norm`, Chinese               | 1.44 GB/s |   0.80× | `icu.Normalizer2`         |  1.79 GB/s |
| `stringzilla.utf8_norm`, Czech                 | 12.7 GB/s |   12.2× | `icu.Normalizer2`         |  1.04 GB/s |
| `stringzilla.utf8_norm`, Dutch                 | 26.7 GB/s |   28.5× | `icu.Normalizer2`         |   959 MB/s |
| `stringzilla.utf8_norm`, English               | 17.7 GB/s |   19.0× | `icu.Normalizer2`         |   954 MB/s |
| `stringzilla.utf8_norm`, Farsi                 |  986 MB/s |   0.87× | `icu.Normalizer2`         |  1.10 GB/s |
| `stringzilla.utf8_norm`, French                | 11.5 GB/s |   12.0× | `icu.Normalizer2`         |   986 MB/s |
| `stringzilla.utf8_norm`, Georgian              | 1.20 GB/s |   0.73× | `icu.Normalizer2`         |  1.64 GB/s |
| `stringzilla.utf8_norm`, German                | 13.9 GB/s |   14.7× | `icu.Normalizer2`         |   966 MB/s |
| `stringzilla.utf8_norm`, Greek                 | 0.98 GB/s |   0.97× | `icu.Normalizer2`         |  1.01 GB/s |
| `stringzilla.utf8_norm`, Hebrew                |  998 MB/s |   1.00× | `icu.Normalizer2`         |   998 MB/s |
| `stringzilla.utf8_norm`, Hindi                 | 1.01 GB/s |   0.65× | `icu.Normalizer2`         |  1.57 GB/s |
| `stringzilla.utf8_norm`, Italian               | 20.5 GB/s |   21.8× | `icu.Normalizer2`         |   963 MB/s |
| `stringzilla.utf8_norm`, Japanese              | 1.22 GB/s |   0.67× | `icu.Normalizer2`         |  1.81 GB/s |
| `stringzilla.utf8_norm`, Korean                | 1.00 GB/s |   0.72× | `icu.Normalizer2`         |  1.40 GB/s |
| `stringzilla.utf8_norm`, Lithuanian            | 8.10 GB/s |   8.22× | `icu.Normalizer2`         |  0.99 GB/s |
| `stringzilla.utf8_norm`, Polish                | 10.6 GB/s |   10.8× | `icu.Normalizer2`         | 1,000 MB/s |
| `stringzilla.utf8_norm`, Portuguese            | 15.3 GB/s |   15.9× | `icu.Normalizer2`         |   987 MB/s |
| `stringzilla.utf8_norm`, Russian               | 9.87 GB/s |   9.56× | `icu.Normalizer2`         |  1.03 GB/s |
| `stringzilla.utf8_norm`, Spanish               | 16.3 GB/s |   17.2× | `icu.Normalizer2`         |   970 MB/s |
| `stringzilla.utf8_norm`, Tamil                 |  879 MB/s |   0.87× | `icu.Normalizer2`         |  0.98 GB/s |
| `stringzilla.utf8_norm`, Turkish               | 11.5 GB/s |   11.3× | `icu.Normalizer2`         |  1.02 GB/s |
| `stringzilla.utf8_norm`, Ukrainian             | 5.29 GB/s |   4.78× | `icu.Normalizer2`         |  1.11 GB/s |
| `stringzilla.utf8_norm`, Vietnamese            | 1.01 GB/s |   1.14× | `icu.Normalizer2`         |   908 MB/s |
| `stringzilla.utf8_uncased_order`, Arabic       |  427 MB/s |   4.20× | `icu.CaseMap.foldCase.eq` |   102 MB/s |
| `stringzilla.utf8_uncased_order`, Armenian     |  533 MB/s |   4.29× | `icu.CaseMap.foldCase.eq` |   124 MB/s |
| `stringzilla.utf8_uncased_order`, Bengali      |  734 MB/s |   3.99× | `icu.CaseMap.foldCase.eq` |   184 MB/s |
| `stringzilla.utf8_uncased_order`, Chinese      | 2.33 GB/s |   5.32× | `icu.CaseMap.foldCase.eq` |   448 MB/s |
| `stringzilla.utf8_uncased_order`, Czech        |  331 MB/s |   4.58× | `icu.CaseMap.foldCase.eq` |  72.3 MB/s |
| `stringzilla.utf8_uncased_order`, Dutch        |  314 MB/s |   5.09× | `icu.CaseMap.foldCase.eq` |  61.7 MB/s |
| `stringzilla.utf8_uncased_order`, English      |  301 MB/s |   5.17× | `icu.CaseMap.foldCase.eq` |  58.2 MB/s |
| `stringzilla.utf8_uncased_order`, Farsi        |  379 MB/s |   4.03× | `icu.CaseMap.foldCase.eq` |  94.1 MB/s |
| `stringzilla.utf8_uncased_order`, French       |  295 MB/s |   4.91× | `icu.CaseMap.foldCase.eq` |  60.0 MB/s |
| `stringzilla.utf8_uncased_order`, Georgian     |  846 MB/s |   4.80× | `icu.CaseMap.foldCase.eq` |   176 MB/s |
| `stringzilla.utf8_uncased_order`, German       |  344 MB/s |   5.09× | `icu.CaseMap.foldCase.eq` |  67.5 MB/s |
| `stringzilla.utf8_uncased_order`, Greek        |  461 MB/s |   4.97× | `icu.CaseMap.foldCase.eq` |  92.7 MB/s |
| `stringzilla.utf8_uncased_order`, Hebrew       |  402 MB/s |   4.12× | `icu.CaseMap.foldCase.eq` |  97.6 MB/s |
| `stringzilla.utf8_uncased_order`, Hindi        |  555 MB/s |   3.80× | `icu.CaseMap.foldCase.eq` |   146 MB/s |
| `stringzilla.utf8_uncased_order`, Italian      |  314 MB/s |   5.07× | `icu.CaseMap.foldCase.eq` |  61.9 MB/s |
| `stringzilla.utf8_uncased_order`, Japanese     | 2.16 GB/s |   5.27× | `icu.CaseMap.foldCase.eq` |   419 MB/s |
| `stringzilla.utf8_uncased_order`, Korean       |  443 MB/s |   3.86× | `icu.CaseMap.foldCase.eq` |   115 MB/s |
| `stringzilla.utf8_uncased_order`, Lithuanian   |  369 MB/s |   4.66× | `icu.CaseMap.foldCase.eq` |  79.4 MB/s |
| `stringzilla.utf8_uncased_order`, Polish       |  354 MB/s |   4.80× | `icu.CaseMap.foldCase.eq` |  73.8 MB/s |
| `stringzilla.utf8_uncased_order`, Portuguese   |  287 MB/s |   4.81× | `icu.CaseMap.foldCase.eq` |  59.6 MB/s |
| `stringzilla.utf8_uncased_order`, Russian      |  560 MB/s |   5.41× | `icu.CaseMap.foldCase.eq` |   104 MB/s |
| `stringzilla.utf8_uncased_order`, Spanish      |  296 MB/s |   4.85× | `icu.CaseMap.foldCase.eq` |  61.0 MB/s |
| `stringzilla.utf8_uncased_order`, Tamil        |  943 MB/s |   4.28× | `icu.CaseMap.foldCase.eq` |   220 MB/s |
| `stringzilla.utf8_uncased_order`, Turkish      |  382 MB/s |   4.74× | `icu.CaseMap.foldCase.eq` |  80.6 MB/s |
| `stringzilla.utf8_uncased_order`, Ukrainian    |  548 MB/s |   5.19× | `icu.CaseMap.foldCase.eq` |   106 MB/s |
| `stringzilla.utf8_uncased_order`, Vietnamese   |  260 MB/s |   4.45× | `icu.CaseMap.foldCase.eq` |  58.4 MB/s |

> Measured November 27, 2026.

## Reproducing

To rerun the benchmarks for all languages:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --bench bench_normalization --features bench_normalization
bin=$(find target/release/deps -name 'bench_normalization-*' -executable -type f | head -1)

for f in leipzig*.txt; do
  [ -f "$f" ] || continue
  echo "=== $f ==="
  STRINGWARS_DATASET="$f" STRINGWARS_TOKENS=file STRINGWARS_FILTER="case-fold" "$bin"
  STRINGWARS_DATASET="$f" STRINGWARS_TOKENS=file STRINGWARS_FILTER="case-fold/" uv run --group normalization normalization/bench.py
done
```

To rerun the benchmarks for all languages:

```bash
for f in leipzig*.txt; do
  [ -f "$f" ] || continue
  echo "=== $f ==="
  STRINGWARS_DATASET="$f" STRINGWARS_TOKENS=file STRINGWARS_FILTER="case-insensitive-find" "$bin"
done
```

---

See [README.md](../README.md) for dataset information and replication instructions.

