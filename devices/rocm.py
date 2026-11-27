"""The HIP runtime calls the harness makes beside StringZilla's own, loaded at run time, so a box without ROCm
imports this module all the same. Mirrors `rocm.rs`."""

import ctypes
import ctypes.util
import functools
import math
import weakref
from typing import Any


@functools.cache
def runtime() -> ctypes.CDLL | None:
    """The HIP runtime library, or None where ROCm is absent."""
    for candidate in ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", ctypes.util.find_library("amdhip64")]:
        if not candidate:
            continue
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def select_device(device_index: int) -> bool:
    """Points the HIP runtime at `device_index`, so later managed allocations land on the device whose ordinal
    a row is named after. Returns False when ROCm is unavailable or the ordinal does not exist."""
    library = runtime()
    return library is not None and library.hipSetDevice(ctypes.c_int(device_index)) == 0


def compute_unit_count(device_index: int = 0) -> int | None:
    """Number of compute units on the given HIP device, each counted as one core for batch sizing, or None when
    ROCm is unavailable or the query fails. Attribute id 63 is `hipDeviceAttributeMultiprocessorCount`."""
    library = runtime()
    if library is None:
        return None
    count = ctypes.c_int(0)
    status = library.hipDeviceGetAttribute(ctypes.byref(count), ctypes.c_int(63), ctypes.c_int(device_index))
    return count.value if status == 0 and count.value > 0 else None


def managed_array(shape: tuple[int, ...], dtype: Any) -> Any:
    """A NumPy array over HIP managed memory, which both the host and the GPU engines address, freed with the
    array. A GPU engine's outputs must sit there: a host NumPy buffer is out of its reach."""
    import numpy as np

    library = runtime()
    if library is None:
        raise MemoryError("no HIP runtime to allocate managed memory from")
    size = max(1, math.prod(shape) * np.dtype(dtype).itemsize)
    pointer = ctypes.c_void_p()
    attach_global = 1  # `hipMemAttachGlobal`
    if library.hipMallocManaged(ctypes.byref(pointer), ctypes.c_size_t(size), attach_global) != 0:
        raise MemoryError(f"hipMallocManaged refused {size} bytes")
    memory = (ctypes.c_byte * size).from_address(pointer.value)
    array = np.frombuffer(memory, dtype=dtype, count=math.prod(shape)).reshape(shape)
    weakref.finalize(array, library.hipFree, pointer)
    return array
