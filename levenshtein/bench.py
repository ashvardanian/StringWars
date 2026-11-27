"""String-similarity benchmarks in Python, reported in CUPS. Mirrors `levenshtein/bench.rs`.

StringZilla scores unit-cost Levenshtein distances through `LevenshteinEngine`.

Run from the repository root, configured only through `STRINGWARS_*` variables:

    STRINGWARS_DATASET=README.md uv run --group levenshtein levenshtein/bench.py
"""

import argparse
import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import editdistance
import edlib
import jellyfish
import Levenshtein as python_levenshtein
import numpy as np
import polyleven
import stringzilla as sz
from nltk.metrics.distance import edit_distance as nltk_edit_distance
from rapidfuzz.distance import Levenshtein as rapidfuzz_levenshtein

from devices import cuda, metal, rocm
from stringwars import (
    Bytes,
    GpuDevice,
    MeasureSpec,
    Settings,
    Threads,
    batch_size,
    finish,
    gpu_batch_size,
    gpu_devices,
    log_dataset,
    log_timing_overhead,
    measure,
    note_unavailable,
    pass_over,
    print_machine,
    print_settings,
    read_settings,
    resolve_dataset,
    thread_pool,
)

# RAPIDS cuDF is outside the suite's dependency group, so its rows are optional.
try:
    import cudf
    import cupy as cp

    CUDF_AVAILABLE = True
except ImportError:
    CUDF_AVAILABLE = False


def crossproduct_side(pairs_per_batch: int, token_count: int) -> int:
    """Square cross-product side for `pairs_per_batch` pairs and `token_count` available tokens.

    A ``side × side`` cross-product holds about `pairs_per_batch` pairs, clamped so the query slice
    ``[0, side)`` and candidate slice ``[side, 2×side)`` are disjoint, i.e. ``2 * side <= token_count``.
    """
    target = max(1, round(pairs_per_batch**0.5))
    max_side = token_count // 2
    return max(1, min(target, max_side))


def crossproduct_metrics(
    query_lengths: np.ndarray,
    candidate_lengths: np.ndarray,
    query_byte_lengths: np.ndarray,
    candidate_byte_lengths: np.ndarray,
    side: int,
) -> tuple[int, Bytes]:
    """True aggregate cells and bytes spanned by a ``side × side`` cross-product.

    Cells = ``sum(query_lengths[:side]) * sum(candidate_lengths[:side])`` — the real number of
    matrix cells the dense cross-product fills. Bytes = the UTF-8 bytes fed to the kernel,
    ``sum(query_byte_lengths[:side]) + sum(candidate_byte_lengths[:side])``. The length arrays are
    either codepoint counts (UTF-8 metric) or byte counts (binary metric).
    """
    sum_query = int(query_lengths[:side].sum())
    sum_candidate = int(candidate_lengths[:side].sum())
    total_cells = sum_query * sum_candidate
    total_bytes = Bytes(int(query_byte_lengths[:side].sum()) + int(candidate_byte_lengths[:side].sum()))
    return total_cells, total_bytes


def measure_pairwise_baseline(
    settings: Settings,
    name: str,
    scalar_function: Callable[[Any, Any], Any],
    queries: Sequence[str],
    candidates: Sequence[str],
    total_cells: int,
    total_bytes: Bytes,
) -> None:
    """One pass scores every query/candidate pair, so the pair mixture cancels exactly."""
    work = MeasureSpec(unit="cups", elements=total_cells, total_bytes=total_bytes)
    measure(settings, name, work, pass_over(scalar_function, queries, candidates))


@dataclass(frozen=True)
class DeviceVariant:
    """A named benchmark variant for one device configuration, with its cross-product side."""

    label: str
    side: int
    concurrency: Threads = Threads(1)
    gpu: GpuDevice | None = None


def build_device_variants(settings: Settings, token_count: int, gpus: list[GpuDevice]) -> list[DeviceVariant]:
    """Single-core, all-cores, and each selected GPU, with per-variant sides.

    Each variant scales ``STRINGWARS_BATCH_PER_CORE`` by its own core count: a CPU core is one core, a
    GPU streaming multiprocessor is one core. The cross-product side is ``round(sqrt(pairs_per_batch))``
    clamped to the available tokens. Mirrors the Rust side derivation.
    """
    cpu_cores = settings.threads
    variants = [
        DeviceVariant("1cpu", crossproduct_side(batch_size(settings, 1), token_count)),
        DeviceVariant(f"{cpu_cores}cpu", crossproduct_side(batch_size(settings, cpu_cores), token_count), cpu_cores),
    ]
    for gpu in gpus:
        print(f"- GPU device: {gpu.label}")
        side = crossproduct_side(gpu_batch_size(settings, gpu), token_count)
        variants.append(DeviceVariant(gpu.label, side, gpu=gpu))
    return variants


def benchmark_levenshtein(
    settings: Settings,
    tokens: Sequence[str],
    device_variants: list[DeviceVariant],
    symbol: str,
    byte_lengths: np.ndarray,
    metric_lengths: np.ndarray,
) -> None:
    """Cross-product rows of `LevenshteinEngine.distances` for one symbol, `bytes` or `runes`.

    Each variant prepares the `[0, side)` queries once and scores the `[side, 2×side)` candidates into
    a preallocated `(side, side)` matrix. The multi-core row runs one engine per pool thread, each holding
    its share of the queries; a GPU row checks its first round against a host engine before timing.
    """
    for variant in device_variants:
        name = f"uniform/stringzilla.LevenshteinEngine.distances<{symbol},{variant.label}>"
        if not settings.selects(name):
            continue
        side = variant.side
        queries = tokens[0:side]
        candidates = sz.Strings(tokens[side : 2 * side])
        cells, total_bytes = crossproduct_metrics(
            metric_lengths, metric_lengths[side:], byte_lengths, byte_lengths[side:], side
        )
        work = MeasureSpec(unit="cups", elements=cells, total_bytes=total_bytes, concurrency=variant.concurrency)

        if variant.gpu is not None:
            benchmark_levenshtein_gpu(settings, name, variant.gpu, queries, candidates, symbol, work)
            continue

        threads = variant.concurrency
        chunk = -(-side // threads)
        tasks = []
        for first in range(0, side, chunk):
            share = queries[first : first + chunk]
            engine = sz.LevenshteinEngine(sz.Strings(share), symbol=symbol)
            distances = np.zeros((len(share), side), dtype=np.uintp)
            tasks.append(functools.partial(engine.distances, candidates, distances))
        if threads == 1:
            measure(settings, name, work, tasks[0])
            continue
        configure = functools.partial(sz.configure_thread_cpu, sz.capabilities_enabled_cpu())
        with thread_pool(threads, configure) as run_all:
            measure(settings, name, work, functools.partial(run_all, tasks))


def benchmark_levenshtein_gpu(
    settings: Settings,
    name: str,
    device: GpuDevice,
    queries: Sequence[str],
    candidates: sz.Strings,
    symbol: str,
    work: MeasureSpec,
) -> None:
    """One GPU distances row, the candidates copied into the device's tape and the matrix in managed memory."""
    capabilities, stream = device.capabilities, device.stream
    try:
        engine = sz.LevenshteinEngine(sz.Strings(queries), symbol=symbol, capabilities=capabilities, stream=stream)
    except Exception as error:  # a device that declines these inputs skips its own row
        note_unavailable(name, str(error))
        return
    device_candidates = candidates.copy(capabilities, stream)
    shape = (len(queries), len(candidates))
    match device.vendor:
        case "cuda":
            distances = cuda.managed_array(shape, np.uintp)
        case "rocm":
            distances = rocm.managed_array(shape, np.uintp)
        case "metal":
            distances = metal.managed_array(shape, np.uintp, capabilities, stream)

    def one_round() -> None:
        engine.distances(device_candidates, distances, stream=stream)
        sz.synchronize(capabilities, stream)

    one_round()
    expected = np.zeros(shape, dtype=np.uintp)
    sz.LevenshteinEngine(sz.Strings(queries), symbol=symbol).distances(candidates, expected)
    if not np.array_equal(distances, expected):
        raise SystemExit(f"{name} disagrees with the host engine on its first round")
    measure(settings, name, work, one_round)


def benchmark_edit_distance_baselines(
    settings: Settings,
    tokens: Sequence[str],
    baseline_side: int,
    codepoint_lengths: np.ndarray,
    byte_lengths: np.ndarray,
    gpus: list[GpuDevice],
) -> None:
    """Third-party edit-distance baselines along the single-CPU cross-product diagonal, and cuDF over each
    GPU's whole cross-product."""

    queries = tokens[0:baseline_side]
    candidates = tokens[baseline_side : 2 * baseline_side]
    query_codepoints = codepoint_lengths[:baseline_side]
    candidate_codepoints = codepoint_lengths[baseline_side : 2 * baseline_side]
    query_bytes = byte_lengths[:baseline_side]
    candidate_bytes = byte_lengths[baseline_side : 2 * baseline_side]

    def run(
        name: str, scalar_function: Callable[[Any, Any], int], length_metric: tuple[np.ndarray, np.ndarray]
    ) -> None:
        name = f"levenshtein/{name}"
        if not settings.selects(name):
            return
        # These baselines score the diagonal pairs, not a cross-product, so the work is
        # summed pairwise: cells are len(query_i) * len(candidate_i) under whichever
        # length metric the library uses, bytes are what is actually fed to the kernel.
        query_lengths, candidate_lengths = length_metric
        total_cells = int((query_lengths * candidate_lengths).sum())
        total_bytes = Bytes(int(query_bytes.sum()) + int(candidate_bytes.sum()))
        # A baseline that declines these inputs skips its own row rather than aborting the suite:
        # `edlib` rejects any pair whose combined alphabet exceeds 256 symbols, as multilingual corpora do.
        try:
            measure_pairwise_baseline(
                settings,
                name,
                scalar_function,
                queries,
                candidates,
                total_cells,
                total_bytes,
            )
        except Exception as baseline_error:
            note_unavailable(name, str(baseline_error))

    codepoint_metric = (query_codepoints, candidate_codepoints)
    byte_metric = (query_bytes, candidate_bytes)

    def edlib_distance(first_string: str, second_string: str) -> int:
        distance: int = edlib.align(first_string, second_string, mode="NW", task="distance")["editDistance"]
        return distance

    run("rapidfuzz.Levenshtein.distance", rapidfuzz_levenshtein.distance, codepoint_metric)
    run("Levenshtein.distance", python_levenshtein.distance, codepoint_metric)
    run("jellyfish.levenshtein_distance", jellyfish.levenshtein_distance, codepoint_metric)
    run("editdistance.eval", editdistance.eval, codepoint_metric)
    run("nltk.edit_distance", nltk_edit_distance, codepoint_metric)
    run("edlib.align", edlib_distance, byte_metric)
    run("polyleven.levenshtein", polyleven.levenshtein, byte_metric)

    # cuDF scores aligned pairs rather than a matrix, so it gets the GPU cross-product laid out as rows.
    for gpu in gpus:
        if gpu.vendor != "cuda":
            continue
        if not CUDF_AVAILABLE:
            note_unavailable(f"levenshtein/cudf.edit_distance<{gpu.label}>", "cudf not installed")
            continue
        cuda.select_device(gpu.ordinal)
        batch = gpu_batch_size(settings, gpu)
        name = f"levenshtein/cudf.edit_distance<{gpu.label},batch={batch}>"
        if settings.selects(name):
            side = crossproduct_side(batch, len(tokens))
            _benchmark_cudf_edit_distance(
                settings,
                name,
                tokens[0:side],
                tokens[side : 2 * side],
                codepoint_lengths[0:side],
                codepoint_lengths[side : 2 * side],
                byte_lengths[0:side],
                byte_lengths[side : 2 * side],
            )


def _benchmark_cudf_edit_distance(
    settings: Settings,
    name: str,
    queries: Sequence[str],
    candidates: Sequence[str],
    query_codepoints: np.ndarray,
    candidate_codepoints: np.ndarray,
    query_bytes: np.ndarray,
    candidate_bytes: np.ndarray,
) -> None:
    """cuDF's GPU edit distance over every query and candidate pair, laid out as aligned rows and checked
    against StringZilla's rune distances before timing; the timed body launches and synchronizes."""
    side = len(queries)
    query_series = cudf.Series(queries).repeat(side).reset_index(drop=True)
    candidate_series = cudf.concat([cudf.Series(candidates)] * side, ignore_index=True)
    cells, total_bytes = crossproduct_metrics(
        query_codepoints, candidate_codepoints, query_bytes, candidate_bytes, side
    )
    reference = np.zeros((side, side), dtype=np.uintp)
    sz.LevenshteinEngine(sz.Strings(queries), symbol="runes").distances(sz.Strings(candidates), reference)
    if not np.array_equal(query_series.str.edit_distance(candidate_series).to_arrow().to_numpy(), reference.ravel()):
        raise SystemExit(f"{name} disagrees with StringZilla's rune distances")

    def compute() -> None:
        query_series.str.edit_distance(candidate_series)  # timed: cuDF allocates its output column
        cp.cuda.runtime.deviceSynchronize()

    measure(settings, name, MeasureSpec(unit="cups", elements=cells, total_bytes=total_bytes), compute)


def perform_uniform_benchmarks(
    settings: Settings,
    tokens: Sequence[str],
    device_variants: list[DeviceVariant],
    codepoint_lengths: np.ndarray,
    byte_lengths: np.ndarray,
    gpus: list[GpuDevice],
) -> None:
    """Uniform-cost group: classic Levenshtein (match=0, mismatch=1, open=1, extend=1)."""
    benchmark_edit_distance_baselines(settings, tokens, device_variants[0].side, codepoint_lengths, byte_lengths, gpus)
    # The binary metric counts byte cells, the rune metric codepoint cells.
    benchmark_levenshtein(settings, tokens, device_variants, "bytes", byte_lengths, byte_lengths)
    benchmark_levenshtein(settings, tokens, device_variants, "runes", byte_lengths, codepoint_lengths)


def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

    print_machine({"StringZilla": f"{sz.__version__} with {sz.capabilities_enabled_cpu().name}"})
    settings = read_settings("levenshtein")
    print_settings(settings)
    dataset = resolve_dataset(settings)
    tokens = dataset.text_tokens()
    log_dataset(dataset)
    log_timing_overhead(settings)

    if len(tokens) < 2:
        raise SystemExit("Dataset must contain at least two tokens for the cross-product")

    token_count = len(tokens)

    # Per-token length metrics, computed once and sliced per variant.
    codepoint_lengths = np.fromiter((len(token) for token in tokens), dtype=np.int64, count=token_count)
    byte_lengths = np.fromiter(map(len, dataset.tokens), dtype=np.int64, count=token_count)

    gpus = gpu_devices(settings)
    device_variants = build_device_variants(settings, token_count, gpus)

    print("Benchmark configuration (all-pairs cross-product):")
    for variant in device_variants:
        side = variant.side
        print(f"- <{variant.label}>: {side}×{side} cross-product ({side * side:,} pairs)")
    print(f"- Tokens available: {token_count:,}")
    print()

    print("# uniform")
    perform_uniform_benchmarks(settings, tokens, device_variants, codepoint_lengths, byte_lengths, gpus)

    return finish()


if __name__ == "__main__":
    raise SystemExit(main())
