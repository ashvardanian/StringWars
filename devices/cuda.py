"""The CUDA runtime calls the harness makes beside StringZilla's own, loaded at run time, so a box without CUDA
imports this module all the same. Mirrors `cuda.rs`."""

import ctypes
import ctypes.util
import math
import weakref
from typing import Any

import numpy as np

# CuPy is outside the suite's dependency group, so it is optional.
try:
    import cupy

    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False


def select_device(device_index: int) -> bool:
    """Points the CUDA runtime at `device_index`, so later allocations and third-party GPU libraries
    land on the device whose ordinal a row is named after. CuPy keeps its own current device, and
    cuDF allocates through it, so it is asked first and the runtime is only driven directly when
    CuPy is absent. Returns False when CUDA is unavailable or the ordinal does not exist."""
    try:
        if CUPY_AVAILABLE:
            cupy.cuda.Device(device_index).use()
            return True
    except Exception:  # no such device
        pass

    for candidate in ["libcudart.so", "libcudart.so.12", ctypes.util.find_library("cudart")]:
        if not candidate:
            continue
        try:
            library = ctypes.CDLL(candidate)
        except OSError:
            continue
        return library.cudaSetDevice(ctypes.c_int(device_index)) == 0
    return False


def multiprocessor_count(device_index: int = 0) -> int | None:
    """Number of streaming multiprocessors on the given CUDA device, queried straight from the
    CUDA runtime via ctypes (no cupy/torch needed). Each SM is counted as one core for batch
    sizing (an SM, not a warp or an individual CUDA core). Returns None when CUDA is unavailable
    or the query fails, so callers fall back to `FALLBACK_GPU_MULTIPROCESSORS`. Attribute id 16
    is `cudaDevAttrMultiProcessorCount`.
    """
    candidates = ["libcudart.so", "libcudart.so.12", ctypes.util.find_library("cudart")]
    multiprocessor_count_attribute = 16
    for candidate in candidates:
        if not candidate:
            continue
        try:
            library = ctypes.CDLL(candidate)
        except OSError:
            continue
        count = ctypes.c_int(0)
        status = library.cudaDeviceGetAttribute(
            ctypes.byref(count),
            ctypes.c_int(multiprocessor_count_attribute),
            ctypes.c_int(device_index),
        )
        if status == 0 and count.value > 0:
            return count.value
    return None


def managed_array(shape: tuple[int, ...], dtype: Any) -> Any:
    """A NumPy array over CUDA managed memory, which both the host and the GPU engines address, freed
    with the array. A GPU engine's outputs must sit there: a host NumPy buffer is out of its reach."""
    size = max(1, math.prod(shape) * np.dtype(dtype).itemsize)
    for candidate in ["libcudart.so", "libcudart.so.12", ctypes.util.find_library("cudart")]:
        if not candidate:
            continue
        try:
            library = ctypes.CDLL(candidate)
        except OSError:
            continue
        pointer = ctypes.c_void_p()
        attach_global = 1  # `cudaMemAttachGlobal`
        if library.cudaMallocManaged(ctypes.byref(pointer), ctypes.c_size_t(size), attach_global) != 0:
            raise MemoryError(f"cudaMallocManaged refused {size} bytes")
        memory = (ctypes.c_byte * size).from_address(pointer.value)
        array = np.frombuffer(memory, dtype=dtype, count=math.prod(shape)).reshape(shape)
        weakref.finalize(array, library.cudaFree, pointer)
        return array
    raise MemoryError("no CUDA runtime to allocate managed memory from")
