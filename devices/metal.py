"""The Metal facts and memory the harness needs beside StringZilla's own calls. Mirrors `metal.rs`."""

import ctypes
import math
from typing import Any


def core_count(device_index: int = 0) -> int | None:
    """Number of GPU cores on the given Apple GPU, each counted as one core for batch sizing, or None when the
    query fails. Metal reports no core count, so it comes from the `gpu-core-count` property of the device's
    `AGXAccelerator` entry in the IORegistry."""
    iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
    foundation = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    iokit.IOServiceMatching.restype = ctypes.c_void_p
    iokit.IOIteratorNext.restype = ctypes.c_uint32
    iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
    foundation.CFStringCreateWithCString.restype = ctypes.c_void_p
    foundation.CFNumberGetValue.restype = ctypes.c_bool
    iterator = ctypes.c_uint32(0)
    matching = ctypes.c_void_p(iokit.IOServiceMatching(b"AGXAccelerator"))
    if iokit.IOServiceGetMatchingServices(0, matching, ctypes.byref(iterator)) != 0:
        return None
    entry = iokit.IOIteratorNext(iterator)
    for _ in range(device_index):
        iokit.IOObjectRelease(entry)
        entry = iokit.IOIteratorNext(iterator)
    iokit.IOObjectRelease(iterator)
    if not entry:
        return None
    utf8_encoding = 0x08000100  # `kCFStringEncodingUTF8`
    key = ctypes.c_void_p(foundation.CFStringCreateWithCString(None, b"gpu-core-count", utf8_encoding))
    number = ctypes.c_void_p(iokit.IORegistryEntryCreateCFProperty(entry, key, None, 0))
    foundation.CFRelease(key)
    iokit.IOObjectRelease(entry)
    if not number.value:
        return None
    count = ctypes.c_int64(0)
    signed_64_bit = 4  # `kCFNumberSInt64Type`
    read = foundation.CFNumberGetValue(number, signed_64_bit, ctypes.byref(count))
    foundation.CFRelease(number)
    return count.value if read and count.value > 0 else None


def managed_array(shape: tuple[int, ...], dtype: Any, capabilities: Any, stream: int) -> Any:
    """A NumPy array over StringZilla's Metal shared buffers on the device of `stream`, the only memory its Metal
    engines address. The binding exposes no allocator, so the array borrows the tape of a zeroed `Strings.copy`,
    which lives as long as the array."""
    import numpy as np
    import stringzilla as sz

    size = max(1, math.prod(shape) * np.dtype(dtype).itemsize)
    tape = sz.Strings([bytes(size)]).copy(capabilities, stream)
    memory = (ctypes.c_byte * size).from_address(tape.tape_address)
    memory.tape = tape
    return np.frombuffer(memory, dtype=dtype, count=math.prod(shape)).reshape(shape)
