# UTF-8 Tokenization & Iteration Benchmarks

Benchmarks for UTF-8 segmentation and codepoint iteration — whitespace, newline, and TR29 word splitting, UTF-8 character counting and decoding, and locating the Nth codepoint — across different languages and hardware platforms.
Different scripts stress UTF-8 processing in different ways.
Sections run from the coarsest splits to the finest units.
Tables below cover:

- __Korean__: 3-byte Hangul syllables with single-byte whitespace between words - representative for tokenization workloads
- __Chinese__: 3-byte CJK characters with rare whitespace - tests raw byte throughput
- __Arabic__: 2-byte Arabic script with regular punctuation - good for newline splitting benchmarks
- __French__: Mixed 1-2 byte Latin with high diacritic density
- __English__: Mostly 1-byte ASCII baseline

Each row is one segmentation or indexing function over one Leipzig corpus language, single-threaded.
Speedup is StringZilla's speed over the alternative's, `–` marks a row without an alternative, `✗` a result that failed its check, and `⋯` a cell not measured on this chip.
Languages without a measurement on a chip have no rows there.

The `utf8_split_newlines` rows split on the forced newline delimiters.
There are 8 characters classified as forced newline delimiters in Unicode.
Five overlap with the ASCII whitespace set: line feed _U+000A_, vertical tab _U+000B_, form feed _U+000C_, carriage return _U+000D_, and the carriage return plus line feed combination _U+000D U+000A_ treated as a single break.
The remaining three are the Next Line control _U+0085_, the line separator _U+2028_, and the paragraph separator _U+2029_.
Unlike the optional break opportunities of UAX#14, these always end a line.

The `utf8_linebreaks` rows mark every UAX#14 position a renderer may wrap.
Mandatory breaks (classes BK, CR, LF, NL — the same forced breaks as the newline rows) are separated from the allowed soft-wrap points.
Around 40 rules (LB1–LB31) govern soft wraps after spaces and hyphens, around CJK ideographs, and East-Asian-Width cases such as LB19.
It emits far more opportunities than the hard newline set.

The `utf8_sentences` rows split TR29 sentences.
UAX#29 sentence boundaries use 12 Sentence_Break classes (STerm, ATerm, Close, SContinue, Sep, CR, LF, Sp, Lower, Upper, OLetter, Numeric, Extend, Format).
Sentences end at `.!?` and the Unicode terminators.
Abbreviations (U.S.A.), decimals (3.14), and a following continuation do not break.

The `utf8_split_whitespaces` rows split on Unicode whitespace.
There are 25 characters classified as whitespace in Unicode.
Six are ASCII separators: horizontal tab _U+0009_, line feed _U+000A_, vertical tab _U+000B_, form feed _U+000C_, carriage return _U+000D_, and space _U+0020_.
Two more are the Next Line control _U+0085_ and the no-break space _U+00A0_.
Then the Ogham space mark _U+1680_, followed by the eleven General Punctuation separators: en quad _U+2000_, em quad _U+2001_, en space _U+2002_, em space _U+2003_, three-per-em space _U+2004_, four-per-em space _U+2005_, six-per-em space _U+2006_, figure space _U+2007_, punctuation space _U+2008_, thin space _U+2009_, and hair space _U+200A_.
The same block adds the line and paragraph separators _U+2028_ and _U+2029_, the narrow no-break space _U+202F_, the medium mathematical space _U+205F_, and the CJK ideographic space _U+3000_.
The zero-width space _U+200B_, despite its name, is not among them — its `White_Space` property is `No`.

The `utf8_wordbreaks` rows find TR29 word boundaries.
UAX#29 word boundaries use 18 Word_Break classes (ALetter, Hebrew_Letter, Numeric, Katakana, ExtendNumLet, MidLetter, MidNum, MidNumLet, Single_Quote, Double_Quote, WSegSpace, Format, Extend, ZWJ, Regional_Indicator, CR, LF, Newline).
Letter and number runs stay together while punctuation and spaces split.
Space-less scripts (Chinese, Japanese, Thai) need a dictionary, hence ICU's `WordSegmenter::new_dictionary`.
`stringzilla::utf8_wordbreaks` emits every boundary segment (tiling the input contiguously), so it is compared only against the baselines that also tile — `split_word_bounds` and ICU — and `std::split_whitespace` and the word-like-only `unicode_words` filter are not alternatives.

The `utf8_graphemes` rows find grapheme clusters.
A grapheme cluster is one user-perceived character: a base plus combining marks, a Hangul L/V/T syllable, a Regional_Indicator pair (flag), or an Extended_Pictographic base joined by ZWJ _U+200D_.
UAX#29 assigns 13 Grapheme_Cluster_Break classes (CR, LF, Control, Extend, ZWJ, Regional_Indicator, Prepend, SpacingMark, L, V, T, LV, LVT).
It breaks between every pair except where rules GB3–GB11 forbid it.

The `find_nth_utf8` rows return the byte offset of the Nth codepoint by scanning lead bytes, targeting the last codepoint so it forces a full-buffer scan.
UTF-8 encodes each codepoint in 1–4 bytes (lead bytes `0xxxxxxx`, `110xxxxx`, `1110xxxx`, `11110xxx`).
CPython stores `str` in a fixed-width representation (PEP 393), so `s[n]` and `len(s)` are O(1) — there is no comparable Python byte scan, so these rows are Rust-only.

## Intel Xeon6 Granite Rapids

### Rust

Also benchmarked: `icu::WhiteSpace.split`, `std::split_whitespace`, `unicode-segmentation::graphemes`, `unicode-segmentation::split_sentence_bounds`, `icu::LineSegmenter::new_dictionary.segment_str`, `std::chars.count`, `std::chars`.

| StringZilla                                    |     Speed | Speedup | Alternative                                      |     Speed |
| :--------------------------------------------- | --------: | ------: | :----------------------------------------------- | --------: |
| `stringzilla::utf8_split_newlines`, English    | 4.79 GB/s |   4.00× | `custom::split<is_unicode_newline>`              | 1.20 GB/s |
| `stringzilla::utf8_split_newlines`, Chinese    | 3.97 GB/s |   3.20× | `custom::split<is_unicode_newline>`              | 1.24 GB/s |
| `stringzilla::utf8_split_newlines`, Arabic     | 4.97 GB/s |   8.22× | `custom::split<is_unicode_newline>`              |  619 MB/s |
| `stringzilla::utf8_split_newlines`, French     | 4.50 GB/s |   5.67× | `custom::split<is_unicode_newline>`              |  813 MB/s |
| `stringzilla::utf8_split_newlines`, Korean     | 4.61 GB/s |   5.45× | `custom::split<is_unicode_newline>`              |  866 MB/s |
| `stringzilla::utf8_linebreaks`, English        |  326 MB/s |   0.90× | `unicode-linebreak::linebreaks`                  |  365 MB/s |
| `stringzilla::utf8_linebreaks`, Chinese        |  261 MB/s |   0.32× | `unicode-linebreak::linebreaks`                  |  812 MB/s |
| `stringzilla::utf8_linebreaks`, Arabic         |  332 MB/s |   0.65× | `unicode-linebreak::linebreaks`                  |  514 MB/s |
| `stringzilla::utf8_linebreaks`, French         |  314 MB/s |   0.85× | `unicode-linebreak::linebreaks`                  |  370 MB/s |
| `stringzilla::utf8_linebreaks`, Korean         |  273 MB/s |   0.41× | `unicode-linebreak::linebreaks`                  |  664 MB/s |
| `stringzilla::utf8_sentences`, English         |  691 MB/s |   2.45× | `icu::SentenceSegmenter.segment_str`             |  282 MB/s |
| `stringzilla::utf8_sentences`, Chinese         |  599 MB/s |   1.95× | `icu::SentenceSegmenter.segment_str`             |  307 MB/s |
| `stringzilla::utf8_sentences`, Arabic          |  655 MB/s |   1.95× | `icu::SentenceSegmenter.segment_str`             |  336 MB/s |
| `stringzilla::utf8_sentences`, French          |  667 MB/s |   2.51× | `icu::SentenceSegmenter.segment_str`             |  266 MB/s |
| `stringzilla::utf8_sentences`, Korean          |  651 MB/s |   2.47× | `icu::SentenceSegmenter.segment_str`             |  263 MB/s |
| `stringzilla::utf8_split_whitespaces`, English | 1.25 GB/s |   3.03× | `std::split<is_whitespace>`                      |  421 MB/s |
| `stringzilla::utf8_split_whitespaces`, Chinese | 2.99 GB/s |   3.16× | `std::split<is_whitespace>`                      |  967 MB/s |
| `stringzilla::utf8_split_whitespaces`, Arabic  | 1.69 GB/s |   2.96× | `std::split<is_whitespace>`                      |  585 MB/s |
| `stringzilla::utf8_split_whitespaces`, French  | 1.27 GB/s |   3.20× | `std::split<is_whitespace>`                      |  407 MB/s |
| `stringzilla::utf8_split_whitespaces`, Korean  | 1.61 GB/s |   2.15× | `std::split<is_whitespace>`                      |  767 MB/s |
| `stringzilla::utf8_wordbreaks`, English        |  504 MB/s |   3.57× | `icu::WordSegmenter::new_dictionary.segment_str` |  141 MB/s |
| `stringzilla::utf8_wordbreaks`, Chinese        |  429 MB/s |   2.90× | `unicode-segmentation::split_word_bounds`        |  148 MB/s |
| `stringzilla::utf8_wordbreaks`, Arabic         |  519 MB/s |   1.85× | `icu::WordSegmenter::new_dictionary.segment_str` |  280 MB/s |
| `stringzilla::utf8_wordbreaks`, French         |  450 MB/s |   3.15× | `icu::WordSegmenter::new_dictionary.segment_str` |  143 MB/s |
| `stringzilla::utf8_wordbreaks`, Korean         |  491 MB/s |   2.19× | `icu::WordSegmenter::new_dictionary.segment_str` |  224 MB/s |
| `stringzilla::utf8_graphemes`, English         |  356 MB/s |   2.05× | `icu::GraphemeClusterSegmenter.segment_str`      |  174 MB/s |
| `stringzilla::utf8_graphemes`, Chinese         |  360 MB/s |   1.44× | `icu::GraphemeClusterSegmenter.segment_str`      |  250 MB/s |
| `stringzilla::utf8_graphemes`, Arabic          |  408 MB/s |   1.76× | `icu::GraphemeClusterSegmenter.segment_str`      |  232 MB/s |
| `stringzilla::utf8_graphemes`, French          |  280 MB/s |   1.53× | `icu::GraphemeClusterSegmenter.segment_str`      |  183 MB/s |
| `stringzilla::utf8_graphemes`, Korean          |  419 MB/s |   1.99× | `icu::GraphemeClusterSegmenter.segment_str`      |  211 MB/s |
| `stringzilla::find_nth_utf8`, English          | 26.9 GB/s |   12.2× | `std::char_indices.nth`                          | 2.20 GB/s |
| `stringzilla::find_nth_utf8`, Chinese          | 26.9 GB/s |   23.4× | `std::char_indices.nth`                          | 1.15 GB/s |
| `stringzilla::find_nth_utf8`, Arabic           | 26.8 GB/s |   34.7× | `std::char_indices.nth`                          |  792 MB/s |
| `stringzilla::find_nth_utf8`, French           | 26.8 GB/s |   21.4× | `std::char_indices.nth`                          | 1.25 GB/s |
| `stringzilla::find_nth_utf8`, Korean           | 26.8 GB/s |   29.4× | `std::char_indices.nth`                          |  935 MB/s |
| `stringzilla::count_utf8`, English             | 25.4 GB/s |   1.00× | `simdutf::count_utf8`                            | 25.5 GB/s |
| `stringzilla::count_utf8`, Chinese             | 25.3 GB/s |   0.99× | `simdutf::count_utf8`                            | 25.6 GB/s |
| `stringzilla::count_utf8`, Arabic              | 25.3 GB/s |   0.99× | `simdutf::count_utf8`                            | 25.6 GB/s |
| `stringzilla::count_utf8`, French              | 25.4 GB/s |   0.99× | `simdutf::count_utf8`                            | 25.8 GB/s |
| `stringzilla::count_utf8`, Korean              | 25.4 GB/s |   0.99× | `simdutf::count_utf8`                            | 25.7 GB/s |
| `stringzilla::sz_utf8_runes.iter`, English     | 1.51 GB/s |   0.54× | `simdutf::convert_utf8_to_utf32`                 | 2.81 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Chinese     | 1.38 GB/s |   0.43× | `simdutf::convert_utf8_to_utf32`                 | 3.21 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Arabic      | 1.34 GB/s |   0.46× | `simdutf::convert_utf8_to_utf32`                 | 2.90 GB/s |
| `stringzilla::sz_utf8_runes.iter`, French      |  937 MB/s |   0.38× | `simdutf::convert_utf8_to_utf32`                 | 2.44 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Korean      | 1.35 GB/s |   0.38× | `simdutf::convert_utf8_to_utf32`                 | 3.55 GB/s |

> Measured November 27, 2026.

### Python

| StringZilla                                   |     Speed | Speedup | Alternative         |     Speed |
| :-------------------------------------------- | --------: | ------: | :------------------ | --------: |
| `stringzilla.utf8_split_newlines`, English    | 2.49 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Chinese    | 2.03 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Arabic     | 2.79 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, French     | 2.25 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Korean     | 2.39 GB/s |       – | –                   |         – |
| `stringzilla.utf8_linebreaks`, English        |  134 MB/s |   1.77× | `icu.BreakIterator` | 75.8 MB/s |
| `stringzilla.utf8_linebreaks`, Chinese        | 89.4 MB/s |   1.16× | `icu.BreakIterator` | 76.9 MB/s |
| `stringzilla.utf8_linebreaks`, Arabic         |  188 MB/s |   1.28× | `icu.BreakIterator` |  146 MB/s |
| `stringzilla.utf8_linebreaks`, French         |  135 MB/s |   1.72× | `icu.BreakIterator` | 78.6 MB/s |
| `stringzilla.utf8_linebreaks`, Korean         | 89.9 MB/s |   1.24× | `icu.BreakIterator` | 72.5 MB/s |
| `stringzilla.utf8_sentences`, English         |  591 MB/s |   2.64× | `icu.BreakIterator` |  224 MB/s |
| `stringzilla.utf8_sentences`, Chinese         |  526 MB/s |   1.02× | `icu.BreakIterator` |  515 MB/s |
| `stringzilla.utf8_sentences`, Arabic          |  599 MB/s |   1.23× | `icu.BreakIterator` |  485 MB/s |
| `stringzilla.utf8_sentences`, French          |  584 MB/s |   2.52× | `icu.BreakIterator` |  232 MB/s |
| `stringzilla.utf8_sentences`, Korean          |  569 MB/s |   0.97× | `icu.BreakIterator` |  585 MB/s |
| `stringzilla.utf8_split_whitespaces`, English |  196 MB/s |   5.82× | `regex.finditer`    | 33.7 MB/s |
| `stringzilla.utf8_split_whitespaces`, Chinese | 1.30 GB/s |   5.10× | `regex.finditer`    |  261 MB/s |
| `stringzilla.utf8_split_whitespaces`, Arabic  |  323 MB/s |   5.42× | `regex.finditer`    | 59.7 MB/s |
| `stringzilla.utf8_split_whitespaces`, French  |  206 MB/s |   6.00× | `regex.finditer`    | 34.4 MB/s |
| `stringzilla.utf8_split_whitespaces`, Korean  |  304 MB/s |   5.41× | `regex.finditer`    | 56.2 MB/s |
| `stringzilla.utf8_wordbreaks`, English        | 92.7 MB/s |   2.00× | `icu.BreakIterator` | 46.5 MB/s |
| `stringzilla.utf8_wordbreaks`, Chinese        | 91.4 MB/s |   5.70× | `icu.BreakIterator` | 16.0 MB/s |
| `stringzilla.utf8_wordbreaks`, Arabic         |  143 MB/s |   1.63× | `icu.BreakIterator` | 87.7 MB/s |
| `stringzilla.utf8_wordbreaks`, French         | 93.1 MB/s |   1.95× | `icu.BreakIterator` | 47.8 MB/s |
| `stringzilla.utf8_wordbreaks`, Korean         |  132 MB/s |   2.88× | `icu.BreakIterator` | 45.9 MB/s |
| `stringzilla.utf8_graphemes`, English         | 35.6 MB/s |   1.45× | `icu.BreakIterator` | 24.6 MB/s |
| `stringzilla.utf8_graphemes`, Chinese         | 76.7 MB/s |   1.21× | `icu.BreakIterator` | 63.3 MB/s |
| `stringzilla.utf8_graphemes`, Arabic          | 58.8 MB/s |   1.30× | `icu.BreakIterator` | 45.3 MB/s |
| `stringzilla.utf8_graphemes`, French          | 34.8 MB/s |   1.32× | `icu.BreakIterator` | 26.4 MB/s |
| `stringzilla.utf8_graphemes`, Korean          | 76.0 MB/s |   1.21× | `icu.BreakIterator` | 62.9 MB/s |
| `stringzilla.utf8_count`, English             | 24.6 GB/s |   29.3× | `str.decode.len`    |  861 MB/s |
| `stringzilla.utf8_count`, Chinese             | 24.6 GB/s |   27.2× | `str.decode.len`    |  928 MB/s |
| `stringzilla.utf8_count`, Arabic              | 24.7 GB/s |   48.5× | `str.decode.len`    |  521 MB/s |
| `stringzilla.utf8_count`, French              | 24.8 GB/s |   37.9× | `str.decode.len`    |  670 MB/s |
| `stringzilla.utf8_count`, Korean              | 24.7 GB/s |   45.9× | `str.decode.len`    |  551 MB/s |

> Measured November 27, 2026.

## AWS Graviton4

### Rust

Also benchmarked: `icu::WhiteSpace.split`, `std::split_whitespace`, `unicode-segmentation::graphemes`, `unicode-segmentation::split_sentence_bounds`, `icu::LineSegmenter::new_dictionary.segment_str`, `std::chars.count`, `std::chars`.

| StringZilla                                    |     Speed | Speedup | Alternative                                      |     Speed |
| :--------------------------------------------- | --------: | ------: | :----------------------------------------------- | --------: |
| `stringzilla::utf8_split_newlines`, English    | 2.04 GB/s |   2.57× | `custom::split<is_unicode_newline>`              |  814 MB/s |
| `stringzilla::utf8_split_newlines`, Chinese    | 1.77 GB/s |   1.38× | `custom::split<is_unicode_newline>`              | 1.29 GB/s |
| `stringzilla::utf8_split_newlines`, Arabic     | 2.33 GB/s |   3.21× | `custom::split<is_unicode_newline>`              |  745 MB/s |
| `stringzilla::utf8_split_newlines`, French     | 1.88 GB/s |   2.67× | `custom::split<is_unicode_newline>`              |  720 MB/s |
| `stringzilla::utf8_split_newlines`, Korean     | 2.08 GB/s |   2.14× | `custom::split<is_unicode_newline>`              |  992 MB/s |
| `stringzilla::utf8_linebreaks`, English        |  100 MB/s |   0.46× | `unicode-linebreak::linebreaks`                  |  220 MB/s |
| `stringzilla::utf8_linebreaks`, Chinese        | 85.3 MB/s |   0.15× | `unicode-linebreak::linebreaks`                  |  566 MB/s |
| `stringzilla::utf8_linebreaks`, Arabic         |  102 MB/s |   0.26× | `unicode-linebreak::linebreaks`                  |  389 MB/s |
| `stringzilla::utf8_linebreaks`, French         |  101 MB/s |   0.44× | `unicode-linebreak::linebreaks`                  |  227 MB/s |
| `stringzilla::utf8_linebreaks`, Korean         | 85.0 MB/s |   0.16× | `unicode-linebreak::linebreaks`                  |  533 MB/s |
| `stringzilla::utf8_sentences`, English         |  278 MB/s |   1.37× | `icu::SentenceSegmenter.segment_str`             |  203 MB/s |
| `stringzilla::utf8_sentences`, Chinese         |  292 MB/s |   1.10× | `icu::SentenceSegmenter.segment_str`             |  266 MB/s |
| `stringzilla::utf8_sentences`, Arabic          |  278 MB/s |   1.02× | `icu::SentenceSegmenter.segment_str`             |  272 MB/s |
| `stringzilla::utf8_sentences`, French          |  252 MB/s |   1.25× | `icu::SentenceSegmenter.segment_str`             |  201 MB/s |
| `stringzilla::utf8_sentences`, Korean          |  296 MB/s |   1.20× | `icu::SentenceSegmenter.segment_str`             |  246 MB/s |
| `stringzilla::utf8_split_whitespaces`, English |  482 MB/s |   0.99× | `std::split<is_whitespace>`                      |  486 MB/s |
| `stringzilla::utf8_split_whitespaces`, Chinese | 1.39 GB/s |   1.33× | `std::split<is_whitespace>`                      | 1.05 GB/s |
| `stringzilla::utf8_split_whitespaces`, Arabic  |  646 MB/s |   0.93× | `std::split<is_whitespace>`                      |  693 MB/s |
| `stringzilla::utf8_split_whitespaces`, French  |  476 MB/s |   1.00× | `std::split<is_whitespace>`                      |  475 MB/s |
| `stringzilla::utf8_split_whitespaces`, Korean  |  647 MB/s |   0.74× | `std::split<is_whitespace>`                      |  878 MB/s |
| `stringzilla::utf8_wordbreaks`, English        | 60.0 MB/s |   0.50× | `icu::WordSegmenter::new_dictionary.segment_str` |  120 MB/s |
| `stringzilla::utf8_wordbreaks`, Chinese        | 55.1 MB/s |   0.40× | `unicode-segmentation::split_word_bounds`        |  139 MB/s |
| `stringzilla::utf8_wordbreaks`, Arabic         | 57.4 MB/s |   0.25× | `icu::WordSegmenter::new_dictionary.segment_str` |  231 MB/s |
| `stringzilla::utf8_wordbreaks`, French         | 56.9 MB/s |   0.46× | `icu::WordSegmenter::new_dictionary.segment_str` |  123 MB/s |
| `stringzilla::utf8_wordbreaks`, Korean         | 56.5 MB/s |   0.25× | `unicode-segmentation::split_word_bounds`        |  224 MB/s |
| `stringzilla::utf8_graphemes`, English         |  102 MB/s |   0.69× | `icu::GraphemeClusterSegmenter.segment_str`      |  148 MB/s |
| `stringzilla::utf8_graphemes`, Chinese         |  205 MB/s |   0.92× | `icu::GraphemeClusterSegmenter.segment_str`      |  223 MB/s |
| `stringzilla::utf8_graphemes`, Arabic          |  140 MB/s |   0.69× | `icu::GraphemeClusterSegmenter.segment_str`      |  202 MB/s |
| `stringzilla::utf8_graphemes`, French          |  102 MB/s |   0.70× | `icu::GraphemeClusterSegmenter.segment_str`      |  146 MB/s |
| `stringzilla::utf8_graphemes`, Korean          |  170 MB/s |   0.83× | `icu::GraphemeClusterSegmenter.segment_str`      |  204 MB/s |
| `stringzilla::find_nth_utf8`, English          | 12.6 GB/s |   11.4× | `std::char_indices.nth`                          | 1.11 GB/s |
| `stringzilla::find_nth_utf8`, Chinese          | 12.6 GB/s |   16.6× | `std::char_indices.nth`                          |  778 MB/s |
| `stringzilla::find_nth_utf8`, Arabic           | 12.7 GB/s |   13.4× | `std::char_indices.nth`                          |  974 MB/s |
| `stringzilla::find_nth_utf8`, French           | 12.7 GB/s |   13.7× | `std::char_indices.nth`                          |  948 MB/s |
| `stringzilla::find_nth_utf8`, Korean           | 12.8 GB/s |   19.0× | `std::char_indices.nth`                          |  689 MB/s |
| `stringzilla::count_utf8`, English             | 17.2 GB/s |   0.54× | `simdutf::count_utf8`                            | 31.6 GB/s |
| `stringzilla::count_utf8`, Chinese             | 17.3 GB/s |   0.54× | `simdutf::count_utf8`                            | 32.3 GB/s |
| `stringzilla::count_utf8`, Arabic              | 17.3 GB/s |   0.54× | `simdutf::count_utf8`                            | 32.3 GB/s |
| `stringzilla::count_utf8`, French              | 17.4 GB/s |   0.54× | `simdutf::count_utf8`                            | 32.3 GB/s |
| `stringzilla::count_utf8`, Korean              | 17.4 GB/s |   0.54× | `simdutf::count_utf8`                            | 32.5 GB/s |
| `stringzilla::sz_utf8_runes.iter`, English     | 1.33 GB/s |   0.32× | `simdutf::convert_utf8_to_utf32`                 | 4.21 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Chinese     |  777 MB/s |   0.40× | `simdutf::convert_utf8_to_utf32`                 | 1.88 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Arabic      |  629 MB/s |   0.37× | `simdutf::convert_utf8_to_utf32`                 | 1.66 GB/s |
| `stringzilla::sz_utf8_runes.iter`, French      |  637 MB/s |   0.49× | `simdutf::convert_utf8_to_utf32`                 | 1.27 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Korean      |  492 MB/s |   0.28× | `simdutf::convert_utf8_to_utf32`                 | 1.70 GB/s |

> Measured November 27, 2026.

### Python

| StringZilla                                   |     Speed | Speedup | Alternative         |     Speed |
| :-------------------------------------------- | --------: | ------: | :------------------ | --------: |
| `stringzilla.utf8_split_newlines`, English    | 1.24 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Chinese    | 1.05 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Arabic     | 1.51 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, French     | 1.15 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Korean     | 1.23 GB/s |       – | –                   |         – |
| `stringzilla.utf8_linebreaks`, English        | 61.6 MB/s |   0.95× | `icu.BreakIterator` | 64.7 MB/s |
| `stringzilla.utf8_linebreaks`, Chinese        | 44.0 MB/s |   0.81× | `icu.BreakIterator` | 54.5 MB/s |
| `stringzilla.utf8_linebreaks`, Arabic         | 74.6 MB/s |   0.66× | `icu.BreakIterator` |  113 MB/s |
| `stringzilla.utf8_linebreaks`, French         | 62.8 MB/s |   0.93× | `icu.BreakIterator` | 67.3 MB/s |
| `stringzilla.utf8_linebreaks`, Korean         | 43.4 MB/s |   0.84× | `icu.BreakIterator` | 51.9 MB/s |
| `stringzilla.utf8_sentences`, English         |  258 MB/s |   1.17× | `icu.BreakIterator` |  221 MB/s |
| `stringzilla.utf8_sentences`, Chinese         |  263 MB/s |   0.64× | `icu.BreakIterator` |  409 MB/s |
| `stringzilla.utf8_sentences`, Arabic          |  261 MB/s |   0.70× | `icu.BreakIterator` |  372 MB/s |
| `stringzilla.utf8_sentences`, French          |  235 MB/s |   1.04× | `icu.BreakIterator` |  226 MB/s |
| `stringzilla.utf8_sentences`, Korean          |  275 MB/s |   0.59× | `icu.BreakIterator` |  464 MB/s |
| `stringzilla.utf8_split_whitespaces`, English |  119 MB/s |   5.08× | `regex.finditer`    | 23.3 MB/s |
| `stringzilla.utf8_split_whitespaces`, Chinese |  737 MB/s |   3.84× | `regex.finditer`    |  192 MB/s |
| `stringzilla.utf8_split_whitespaces`, Arabic  |  191 MB/s |   4.71× | `regex.finditer`    | 40.6 MB/s |
| `stringzilla.utf8_split_whitespaces`, French  |  122 MB/s |   5.04× | `regex.finditer`    | 24.2 MB/s |
| `stringzilla.utf8_split_whitespaces`, Korean  |  183 MB/s |   4.66× | `regex.finditer`    | 39.2 MB/s |
| `stringzilla.utf8_wordbreaks`, English        | 33.1 MB/s |   0.87× | `icu.BreakIterator` | 38.0 MB/s |
| `stringzilla.utf8_wordbreaks`, Chinese        | 32.0 MB/s |   2.00× | `icu.BreakIterator` | 16.0 MB/s |
| `stringzilla.utf8_wordbreaks`, Arabic         | 39.7 MB/s |   0.59× | `icu.BreakIterator` | 67.1 MB/s |
| `stringzilla.utf8_wordbreaks`, French         | 32.8 MB/s |   0.82× | `icu.BreakIterator` | 39.8 MB/s |
| `stringzilla.utf8_wordbreaks`, Korean         | 38.4 MB/s |   1.08× | `icu.BreakIterator` | 35.6 MB/s |
| `stringzilla.utf8_graphemes`, English         | 20.8 MB/s |   1.17× | `icu.BreakIterator` | 17.7 MB/s |
| `stringzilla.utf8_graphemes`, Chinese         | 50.7 MB/s |   1.12× | `icu.BreakIterator` | 45.1 MB/s |
| `stringzilla.utf8_graphemes`, Arabic          | 35.1 MB/s |   1.11× | `icu.BreakIterator` | 31.7 MB/s |
| `stringzilla.utf8_graphemes`, French          | 21.4 MB/s |   1.16× | `icu.BreakIterator` | 18.4 MB/s |
| `stringzilla.utf8_graphemes`, Korean          | 46.6 MB/s |   1.07× | `icu.BreakIterator` | 43.4 MB/s |
| `stringzilla.utf8_count`, English             | 17.4 GB/s |   2.83× | `str.decode.len`    | 6.14 GB/s |
| `stringzilla.utf8_count`, Chinese             | 17.4 GB/s |   15.7× | `str.decode.len`    | 1.11 GB/s |
| `stringzilla.utf8_count`, Arabic              | 17.4 GB/s |   22.2× | `str.decode.len`    |  805 MB/s |
| `stringzilla.utf8_count`, French              | 17.4 GB/s |   13.1× | `str.decode.len`    | 1.33 GB/s |
| `stringzilla.utf8_count`, Korean              | 17.4 GB/s |   19.9× | `str.decode.len`    |  899 MB/s |

> Measured November 27, 2026.

## Apple M5 Pro CPU

### Rust

Also benchmarked: `icu::WhiteSpace.split`, `std::split_whitespace`, `unicode-segmentation::graphemes`, `unicode-segmentation::split_sentence_bounds`, `icu::LineSegmenter::new_dictionary.segment_str`, `std::chars.count`, `std::chars`.

| StringZilla                                    |     Speed | Speedup | Alternative                                      |     Speed |
| :--------------------------------------------- | --------: | ------: | :----------------------------------------------- | --------: |
| `stringzilla::utf8_split_newlines`, English    | 3.36 GB/s |   1.81× | `custom::split<is_unicode_newline>`              | 1.85 GB/s |
| `stringzilla::utf8_split_newlines`, Chinese    | 2.93 GB/s |   1.33× | `custom::split<is_unicode_newline>`              | 2.21 GB/s |
| `stringzilla::utf8_split_newlines`, Arabic     | 3.84 GB/s |   3.16× | `custom::split<is_unicode_newline>`              | 1.22 GB/s |
| `stringzilla::utf8_split_newlines`, French     | 3.10 GB/s |   2.24× | `custom::split<is_unicode_newline>`              | 1.38 GB/s |
| `stringzilla::utf8_split_newlines`, Korean     | 3.23 GB/s |   2.04× | `custom::split<is_unicode_newline>`              | 1.58 GB/s |
| `stringzilla::utf8_linebreaks`, English        |  247 MB/s |   0.87× | `unicode-linebreak::linebreaks`                  |  283 MB/s |
| `stringzilla::utf8_linebreaks`, Chinese        |  204 MB/s |   0.28× | `unicode-linebreak::linebreaks`                  |  725 MB/s |
| `stringzilla::utf8_linebreaks`, Arabic         |  253 MB/s |   0.32× | `unicode-linebreak::linebreaks`                  |  792 MB/s |
| `stringzilla::utf8_linebreaks`, French         |  245 MB/s |   0.84× | `unicode-linebreak::linebreaks`                  |  292 MB/s |
| `stringzilla::utf8_linebreaks`, Korean         |  198 MB/s |   0.29× | `unicode-linebreak::linebreaks`                  |  681 MB/s |
| `stringzilla::utf8_sentences`, English         |  457 MB/s |   1.12× | `icu::SentenceSegmenter.segment_str`             |  408 MB/s |
| `stringzilla::utf8_sentences`, Chinese         |  573 MB/s |   1.04× | `icu::SentenceSegmenter.segment_str`             |  550 MB/s |
| `stringzilla::utf8_sentences`, Arabic          |  530 MB/s |   1.14× | `icu::SentenceSegmenter.segment_str`             |  464 MB/s |
| `stringzilla::utf8_sentences`, French          |  422 MB/s |   1.12× | `icu::SentenceSegmenter.segment_str`             |  378 MB/s |
| `stringzilla::utf8_sentences`, Korean          |  565 MB/s |   1.26× | `icu::SentenceSegmenter.segment_str`             |  449 MB/s |
| `stringzilla::utf8_split_whitespaces`, English |  810 MB/s |   1.10× | `std::split<is_whitespace>`                      |  738 MB/s |
| `stringzilla::utf8_split_whitespaces`, Chinese | 2.10 GB/s |   1.30× | `std::split<is_whitespace>`                      | 1.62 GB/s |
| `stringzilla::utf8_split_whitespaces`, Arabic  | 1.08 GB/s |   1.01× | `std::split<is_whitespace>`                      | 1.07 GB/s |
| `stringzilla::utf8_split_whitespaces`, French  |  796 MB/s |   1.16× | `std::split<is_whitespace>`                      |  684 MB/s |
| `stringzilla::utf8_split_whitespaces`, Korean  | 1.06 GB/s |   0.75× | `std::split<is_whitespace>`                      | 1.40 GB/s |
| `stringzilla::utf8_wordbreaks`, English        |  390 MB/s |   1.82× | `icu::WordSegmenter::new_dictionary.segment_str` |  214 MB/s |
| `stringzilla::utf8_wordbreaks`, Chinese        |  293 MB/s |   1.17× | `unicode-segmentation::split_word_bounds`        |  251 MB/s |
| `stringzilla::utf8_wordbreaks`, Arabic         |  323 MB/s |   0.84× | `icu::WordSegmenter::new_dictionary.segment_str` |  385 MB/s |
| `stringzilla::utf8_wordbreaks`, French         |  312 MB/s |   1.45× | `icu::WordSegmenter::new_dictionary.segment_str` |  216 MB/s |
| `stringzilla::utf8_wordbreaks`, Korean         |  321 MB/s |   0.78× | `icu::WordSegmenter::new_dictionary.segment_str` |  413 MB/s |
| `stringzilla::utf8_graphemes`, English         |  195 MB/s |   0.73× | `icu::GraphemeClusterSegmenter.segment_str`      |  267 MB/s |
| `stringzilla::utf8_graphemes`, Chinese         |  349 MB/s |   0.78× | `icu::GraphemeClusterSegmenter.segment_str`      |  445 MB/s |
| `stringzilla::utf8_graphemes`, Arabic          |  248 MB/s |   0.73× | `icu::GraphemeClusterSegmenter.segment_str`      |  341 MB/s |
| `stringzilla::utf8_graphemes`, French          |  178 MB/s |   0.65× | `icu::GraphemeClusterSegmenter.segment_str`      |  273 MB/s |
| `stringzilla::utf8_graphemes`, Korean          |  255 MB/s |   0.68× | `icu::GraphemeClusterSegmenter.segment_str`      |  373 MB/s |
| `stringzilla::find_nth_utf8`, English          | 40.5 GB/s |   14.6× | `std::char_indices.nth`                          | 2.78 GB/s |
| `stringzilla::find_nth_utf8`, Chinese          | 40.6 GB/s |   36.5× | `std::char_indices.nth`                          | 1.11 GB/s |
| `stringzilla::find_nth_utf8`, Arabic           | 41.1 GB/s |   62.7× | `std::char_indices.nth`                          |  671 MB/s |
| `stringzilla::find_nth_utf8`, French           | 40.5 GB/s |   22.1× | `std::char_indices.nth`                          | 1.83 GB/s |
| `stringzilla::find_nth_utf8`, Korean           | 41.2 GB/s |   43.2× | `std::char_indices.nth`                          |  976 MB/s |
| `stringzilla::count_utf8`, English             | 98.4 GB/s |   1.48× | `simdutf::count_utf8`                            | 66.3 GB/s |
| `stringzilla::count_utf8`, Chinese             | 98.7 GB/s |   1.48× | `simdutf::count_utf8`                            | 66.6 GB/s |
| `stringzilla::count_utf8`, Arabic              | 97.8 GB/s |   1.46× | `simdutf::count_utf8`                            | 66.9 GB/s |
| `stringzilla::count_utf8`, French              | 97.4 GB/s |   1.47× | `simdutf::count_utf8`                            | 66.2 GB/s |
| `stringzilla::count_utf8`, Korean              | 97.7 GB/s |   1.46× | `simdutf::count_utf8`                            | 66.8 GB/s |
| `stringzilla::sz_utf8_runes.iter`, English     | 1.93 GB/s |   0.24× | `simdutf::convert_utf8_to_utf32`                 | 7.95 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Chinese     | 1.03 GB/s |   0.33× | `simdutf::convert_utf8_to_utf32`                 | 3.12 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Arabic      |  897 MB/s |   0.33× | `simdutf::convert_utf8_to_utf32`                 | 2.67 GB/s |
| `stringzilla::sz_utf8_runes.iter`, French      |  482 MB/s |   0.22× | `simdutf::convert_utf8_to_utf32`                 | 2.12 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Korean      |  711 MB/s |   0.27× | `simdutf::convert_utf8_to_utf32`                 | 2.60 GB/s |

> Measured November 27, 2026.

### Python

| StringZilla                                   |     Speed | Speedup | Alternative         |     Speed |
| :-------------------------------------------- | --------: | ------: | :------------------ | --------: |
| `stringzilla.utf8_split_newlines`, English    | 2.44 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Chinese    | 2.10 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Arabic     | 2.90 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, French     | 2.22 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Korean     | 2.37 GB/s |       – | –                   |         – |
| `stringzilla.utf8_linebreaks`, English        |  156 MB/s |   1.21× | `icu.BreakIterator` |  129 MB/s |
| `stringzilla.utf8_linebreaks`, Chinese        |  110 MB/s |   0.85× | `icu.BreakIterator` |  130 MB/s |
| `stringzilla.utf8_linebreaks`, Arabic         |  186 MB/s |   0.82× | `icu.BreakIterator` |  227 MB/s |
| `stringzilla.utf8_linebreaks`, French         |  156 MB/s |   1.17× | `icu.BreakIterator` |  133 MB/s |
| `stringzilla.utf8_linebreaks`, Korean         |  105 MB/s |   0.87× | `icu.BreakIterator` |  120 MB/s |
| `stringzilla.utf8_sentences`, English         |  436 MB/s |   1.13× | `icu.BreakIterator` |  387 MB/s |
| `stringzilla.utf8_sentences`, Chinese         |  531 MB/s |   0.72× | `icu.BreakIterator` |  740 MB/s |
| `stringzilla.utf8_sentences`, Arabic          |  503 MB/s |   0.75× | `icu.BreakIterator` |  666 MB/s |
| `stringzilla.utf8_sentences`, French          |  397 MB/s |   1.00× | `icu.BreakIterator` |  398 MB/s |
| `stringzilla.utf8_sentences`, Korean          |  528 MB/s |   0.66× | `icu.BreakIterator` |  801 MB/s |
| `stringzilla.utf8_split_whitespaces`, English |  269 MB/s |   4.58× | `regex.finditer`    | 58.8 MB/s |
| `stringzilla.utf8_split_whitespaces`, Chinese | 1.37 GB/s |   3.42× | `regex.finditer`    |  410 MB/s |
| `stringzilla.utf8_split_whitespaces`, Arabic  |  422 MB/s |   4.29× | `regex.finditer`    | 98.5 MB/s |
| `stringzilla.utf8_split_whitespaces`, French  |  271 MB/s |   4.45× | `regex.finditer`    | 60.9 MB/s |
| `stringzilla.utf8_split_whitespaces`, Korean  |  399 MB/s |   4.06× | `regex.finditer`    | 98.2 MB/s |
| `stringzilla.utf8_wordbreaks`, English        |  133 MB/s |   1.59× | `icu.BreakIterator` | 83.8 MB/s |
| `stringzilla.utf8_wordbreaks`, Chinese        |  120 MB/s |   4.12× | `icu.BreakIterator` | 29.1 MB/s |
| `stringzilla.utf8_wordbreaks`, Arabic         |  165 MB/s |   1.14× | `icu.BreakIterator` |  144 MB/s |
| `stringzilla.utf8_wordbreaks`, French         |  124 MB/s |   1.45× | `icu.BreakIterator` | 85.3 MB/s |
| `stringzilla.utf8_wordbreaks`, Korean         |  156 MB/s |   1.95× | `icu.BreakIterator` | 80.0 MB/s |
| `stringzilla.utf8_graphemes`, English         | 53.2 MB/s |   1.21× | `icu.BreakIterator` | 43.8 MB/s |
| `stringzilla.utf8_graphemes`, Chinese         |  120 MB/s |   1.09× | `icu.BreakIterator` |  110 MB/s |
| `stringzilla.utf8_graphemes`, Arabic          | 83.5 MB/s |   1.09× | `icu.BreakIterator` | 76.3 MB/s |
| `stringzilla.utf8_graphemes`, French          | 48.7 MB/s |   1.09× | `icu.BreakIterator` | 44.5 MB/s |
| `stringzilla.utf8_graphemes`, Korean          | 98.3 MB/s |   0.93× | `icu.BreakIterator` |  106 MB/s |
| `stringzilla.utf8_count`, English             | 97.5 GB/s |   23.5× | `str.decode.len`    | 4.15 GB/s |
| `stringzilla.utf8_count`, Chinese             | 97.2 GB/s |   46.2× | `str.decode.len`    | 2.11 GB/s |
| `stringzilla.utf8_count`, Arabic              | 97.7 GB/s |   82.3× | `str.decode.len`    | 1.19 GB/s |
| `stringzilla.utf8_count`, French              | 97.1 GB/s |   51.6× | `str.decode.len`    | 1.88 GB/s |
| `stringzilla.utf8_count`, Korean              | 96.7 GB/s |   84.6× | `str.decode.len`    | 1.14 GB/s |

> Measured November 27, 2026.

## Intel Core i9-13950HX

### Rust

Also benchmarked: `icu::WhiteSpace.split`, `std::split_whitespace`, `unicode-segmentation::graphemes`, `unicode-segmentation::split_sentence_bounds`, `icu::LineSegmenter::new_dictionary.segment_str`, `std::chars.count`.

| StringZilla                                    |     Speed | Speedup | Alternative                                      |     Speed |
| :--------------------------------------------- | --------: | ------: | :----------------------------------------------- | --------: |
| `stringzilla::utf8_split_newlines`, English    | 3.85 GB/s |   2.66× | `custom::split<is_unicode_newline>`              | 1.45 GB/s |
| `stringzilla::utf8_split_newlines`, Chinese    | 3.18 GB/s |   1.96× | `custom::split<is_unicode_newline>`              | 1.62 GB/s |
| `stringzilla::utf8_split_newlines`, Arabic     | 4.66 GB/s |   5.49× | `custom::split<is_unicode_newline>`              |  869 MB/s |
| `stringzilla::utf8_split_newlines`, French     | 3.51 GB/s |   3.32× | `custom::split<is_unicode_newline>`              | 1.06 GB/s |
| `stringzilla::utf8_split_newlines`, Korean     | 3.88 GB/s |   3.34× | `custom::split<is_unicode_newline>`              | 1.16 GB/s |
| `stringzilla::utf8_linebreaks`, English        |  317 MB/s |   0.67× | `unicode-linebreak::linebreaks`                  |  475 MB/s |
| `stringzilla::utf8_linebreaks`, Chinese        |  256 MB/s |   0.25× | `unicode-linebreak::linebreaks`                  | 1.01 GB/s |
| `stringzilla::utf8_linebreaks`, Arabic         |  329 MB/s |   0.50× | `unicode-linebreak::linebreaks`                  |  662 MB/s |
| `stringzilla::utf8_linebreaks`, French         |  308 MB/s |   0.65× | `unicode-linebreak::linebreaks`                  |  472 MB/s |
| `stringzilla::utf8_linebreaks`, Korean         |  274 MB/s |   0.32× | `unicode-linebreak::linebreaks`                  |  868 MB/s |
| `stringzilla::utf8_sentences`, English         |  626 MB/s |   1.85× | `icu::SentenceSegmenter.segment_str`             |  339 MB/s |
| `stringzilla::utf8_sentences`, Chinese         |  685 MB/s |   1.73× | `icu::SentenceSegmenter.segment_str`             |  397 MB/s |
| `stringzilla::utf8_sentences`, Arabic          |  660 MB/s |   1.56× | `icu::SentenceSegmenter.segment_str`             |  422 MB/s |
| `stringzilla::utf8_sentences`, French          |  646 MB/s |   1.96× | `icu::SentenceSegmenter.segment_str`             |  330 MB/s |
| `stringzilla::utf8_sentences`, Korean          |  695 MB/s |   2.04× | `icu::SentenceSegmenter.segment_str`             |  341 MB/s |
| `stringzilla::utf8_split_whitespaces`, English |  611 MB/s |   1.04× | `std::split<is_whitespace>`                      |  585 MB/s |
| `stringzilla::utf8_split_whitespaces`, Chinese | 2.02 GB/s |   1.64× | `std::split<is_whitespace>`                      | 1.23 GB/s |
| `stringzilla::utf8_split_whitespaces`, Arabic  |  802 MB/s |   1.03× | `std::split<is_whitespace>`                      |  781 MB/s |
| `stringzilla::utf8_split_whitespaces`, French  |  612 MB/s |   1.11× | `std::split<is_whitespace>`                      |  553 MB/s |
| `stringzilla::utf8_split_whitespaces`, Korean  |  801 MB/s |   0.76× | `std::split<is_whitespace>`                      | 1.03 GB/s |
| `stringzilla::utf8_wordbreaks`, English        |  489 MB/s |   2.71× | `icu::WordSegmenter::new_dictionary.segment_str` |  181 MB/s |
| `stringzilla::utf8_wordbreaks`, Chinese        |  332 MB/s |   1.73× | `unicode-segmentation::split_word_bounds`        |  192 MB/s |
| `stringzilla::utf8_wordbreaks`, Arabic         |  358 MB/s |   1.01× | `icu::WordSegmenter::new_dictionary.segment_str` |  356 MB/s |
| `stringzilla::utf8_wordbreaks`, French         |  352 MB/s |   1.89× | `icu::WordSegmenter::new_dictionary.segment_str` |  187 MB/s |
| `stringzilla::utf8_wordbreaks`, Korean         |  370 MB/s |   1.21× | `unicode-segmentation::split_word_bounds`        |  305 MB/s |
| `stringzilla::utf8_graphemes`, English         |  395 MB/s |   1.56× | `icu::GraphemeClusterSegmenter.segment_str`      |  253 MB/s |
| `stringzilla::utf8_graphemes`, Chinese         |  504 MB/s |   1.49× | `icu::GraphemeClusterSegmenter.segment_str`      |  338 MB/s |
| `stringzilla::utf8_graphemes`, Arabic          |  474 MB/s |   1.45× | `icu::GraphemeClusterSegmenter.segment_str`      |  327 MB/s |
| `stringzilla::utf8_graphemes`, French          |  273 MB/s |   1.09× | `icu::GraphemeClusterSegmenter.segment_str`      |  251 MB/s |
| `stringzilla::utf8_graphemes`, Korean          |  495 MB/s |   1.68× | `icu::GraphemeClusterSegmenter.segment_str`      |  294 MB/s |
| `stringzilla::find_nth_utf8`, English          | 42.1 GB/s |   14.4× | `std::char_indices.nth`                          | 2.92 GB/s |
| `stringzilla::find_nth_utf8`, Chinese          | 42.4 GB/s |   29.1× | `std::char_indices.nth`                          | 1.46 GB/s |
| `stringzilla::find_nth_utf8`, Arabic           | 42.7 GB/s |   41.4× | `std::char_indices.nth`                          | 1.03 GB/s |
| `stringzilla::find_nth_utf8`, French           | 41.1 GB/s |   25.3× | `std::char_indices.nth`                          | 1.63 GB/s |
| `stringzilla::find_nth_utf8`, Korean           | 42.5 GB/s |   35.6× | `std::char_indices.nth`                          | 1.20 GB/s |
| `stringzilla::count_utf8`, English             | 43.3 GB/s |   0.99× | `simdutf::count_utf8`                            | 43.9 GB/s |
| `stringzilla::count_utf8`, Chinese             | 42.9 GB/s |   1.00× | `simdutf::count_utf8`                            | 42.8 GB/s |
| `stringzilla::count_utf8`, Arabic              | 43.5 GB/s |   0.98× | `simdutf::count_utf8`                            | 44.3 GB/s |
| `stringzilla::count_utf8`, French              | 42.1 GB/s |   0.97× | `simdutf::count_utf8`                            | 43.6 GB/s |
| `stringzilla::count_utf8`, Korean              | 43.7 GB/s |   1.01× | `simdutf::count_utf8`                            | 43.4 GB/s |
| `stringzilla::sz_utf8_runes.iter`, English     | 1.79 GB/s |   0.39× | `std::chars`                                     | 4.60 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Chinese     |  977 MB/s |   0.42× | `std::chars`                                     | 2.29 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Arabic      |  898 MB/s |   0.41× | `simdutf::convert_utf8_to_utf32`                 | 2.13 GB/s |
| `stringzilla::sz_utf8_runes.iter`, French      |  757 MB/s |   0.34× | `std::chars`                                     | 2.15 GB/s |
| `stringzilla::sz_utf8_runes.iter`, Korean      | 0.98 GB/s |   0.50× | `simdutf::convert_utf8_to_utf32`                 | 1.96 GB/s |

> Measured December 11, 2026.

### Python

Also benchmarked: `grapheme.graphemes`.

| StringZilla                                   |     Speed | Speedup | Alternative         |     Speed |
| :-------------------------------------------- | --------: | ------: | :------------------ | --------: |
| `stringzilla.utf8_split_newlines`, English    | 2.11 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Chinese    | 1.71 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Arabic     | 2.62 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, French     | 1.91 GB/s |       – | –                   |         – |
| `stringzilla.utf8_split_newlines`, Korean     | 2.11 GB/s |       – | –                   |         – |
| `stringzilla.utf8_linebreaks`, English        |  131 MB/s |   1.30× | `icu.BreakIterator` |  100 MB/s |
| `stringzilla.utf8_linebreaks`, Chinese        | 85.5 MB/s |   0.84× | `icu.BreakIterator` |  101 MB/s |
| `stringzilla.utf8_linebreaks`, Arabic         |  178 MB/s |   0.94× | `icu.BreakIterator` |  190 MB/s |
| `stringzilla.utf8_linebreaks`, French         |  133 MB/s |   1.28× | `icu.BreakIterator` |  104 MB/s |
| `stringzilla.utf8_linebreaks`, Korean         | 86.5 MB/s |   0.91× | `icu.BreakIterator` | 95.3 MB/s |
| `stringzilla.utf8_sentences`, English         |  574 MB/s |   1.81× | `icu.BreakIterator` |  317 MB/s |
| `stringzilla.utf8_sentences`, Chinese         |  576 MB/s |   0.86× | `icu.BreakIterator` |  666 MB/s |
| `stringzilla.utf8_sentences`, Arabic          |  589 MB/s |   0.93× | `icu.BreakIterator` |  635 MB/s |
| `stringzilla.utf8_sentences`, French          |  554 MB/s |   1.72× | `icu.BreakIterator` |  323 MB/s |
| `stringzilla.utf8_sentences`, Korean          |  611 MB/s |   0.78× | `icu.BreakIterator` |  788 MB/s |
| `stringzilla.utf8_split_whitespaces`, English |  166 MB/s |   4.05× | `regex.finditer`    | 41.0 MB/s |
| `stringzilla.utf8_split_whitespaces`, Chinese | 1.05 GB/s |   3.28× | `regex.finditer`    |  327 MB/s |
| `stringzilla.utf8_split_whitespaces`, Arabic  |  264 MB/s |   3.69× | `regex.finditer`    | 71.5 MB/s |
| `stringzilla.utf8_split_whitespaces`, French  |  172 MB/s |   4.04× | `regex.finditer`    | 42.4 MB/s |
| `stringzilla.utf8_split_whitespaces`, Korean  |  255 MB/s |   3.66× | `regex.finditer`    | 69.7 MB/s |
| `stringzilla.utf8_wordbreaks`, English        | 88.4 MB/s |   1.41× | `icu.BreakIterator` | 62.7 MB/s |
| `stringzilla.utf8_wordbreaks`, Chinese        | 83.7 MB/s |   4.09× | `icu.BreakIterator` | 20.4 MB/s |
| `stringzilla.utf8_wordbreaks`, Arabic         |  122 MB/s |   1.08× | `icu.BreakIterator` |  113 MB/s |
| `stringzilla.utf8_wordbreaks`, French         | 84.0 MB/s |   1.31× | `icu.BreakIterator` | 64.0 MB/s |
| `stringzilla.utf8_wordbreaks`, Korean         |  119 MB/s |   2.01× | `icu.BreakIterator` | 59.4 MB/s |
| `stringzilla.utf8_graphemes`, English         | 34.6 MB/s |   1.02× | `icu.BreakIterator` | 33.9 MB/s |
| `stringzilla.utf8_graphemes`, Chinese         | 81.7 MB/s |   0.96× | `icu.BreakIterator` | 85.3 MB/s |
| `stringzilla.utf8_graphemes`, Arabic          | 59.1 MB/s |   0.98× | `icu.BreakIterator` | 60.3 MB/s |
| `stringzilla.utf8_graphemes`, French          | 34.2 MB/s |   1.00× | `icu.BreakIterator` | 34.3 MB/s |
| `stringzilla.utf8_graphemes`, Korean          | 78.3 MB/s |   0.93× | `icu.BreakIterator` | 83.9 MB/s |
| `stringzilla.utf8_count`, English             | 42.1 GB/s |   28.7× | `str.decode.len`    | 1.47 GB/s |
| `stringzilla.utf8_count`, Chinese             | 41.9 GB/s |   34.4× | `str.decode.len`    | 1.22 GB/s |
| `stringzilla.utf8_count`, Arabic              | 42.2 GB/s |   59.8× | `str.decode.len`    |  722 MB/s |
| `stringzilla.utf8_count`, French              | 43.7 GB/s |   46.8× | `str.decode.len`    |  957 MB/s |
| `stringzilla.utf8_count`, Korean              | 43.4 GB/s |   61.8× | `str.decode.len`    |  720 MB/s |

> Measured December 11, 2026.

## Reproducing

To rerun the benchmarks for all languages:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --bench bench_tokenization --features bench_tokenization
bin=$(find target/release/deps -name 'bench_tokenization-*' -executable -type f | head -1)

for f in leipzig*.txt; do
  [ -f "$f" ] || continue
  echo "=== $f ==="
  STRINGWARS_DATASET="$f" STRINGWARS_TOKENS=file STRINGWARS_FILTER="tokenize" "$bin"
done
```

---

See [README.md](../README.md) for dataset information and replication instructions.
