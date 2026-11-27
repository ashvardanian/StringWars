//! The CUDA runtime calls the harness makes beside StringZilla's own, mirrored by `cuda.py`.
//! The runtime is the one StringZilla's `cuda` feature links.

/// Points the CUDA runtime at `ordinal`, so later allocations and third-party GPU libraries land on
/// the device whose ordinal a row is named after. Returns false when CUDA is unavailable or the
/// ordinal does not exist.
#[cfg(feature = "cuda")]
pub fn select_device(ordinal: usize) -> bool {
    extern "C" {
        fn cudaSetDevice(device: i32) -> i32;
    }
    unsafe { cudaSetDevice(ordinal as i32) == 0 }
}

/// Without the CUDA feature there is no device to select.
#[cfg(not(feature = "cuda"))]
pub fn select_device(_ordinal: usize) -> bool {
    false
}

/// Number of streaming multiprocessors on the given CUDA device, queried from the CUDA runtime.
/// Each SM is counted as one core for batch sizing (an SM, not a warp or an individual CUDA core).
/// Returns None when CUDA is unavailable or the query fails, so callers fall back to a default
/// core count. The attribute id 16 is `cudaDevAttrMultiProcessorCount`.
#[cfg(feature = "cuda")]
pub fn multiprocessor_count(ordinal: usize) -> Option<usize> {
    extern "C" {
        fn cudaDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> i32;
    }
    const MULTIPROCESSOR_COUNT_ATTRIBUTE: i32 = 16;
    let mut count: i32 = 0;
    let status = unsafe {
        cudaDeviceGetAttribute(&mut count, MULTIPROCESSOR_COUNT_ATTRIBUTE, ordinal as i32)
    };
    (status == 0 && count > 0).then_some(count as usize)
}

/// Without the CUDA feature there is no device to query, so callers use their fallback core count.
#[cfg(not(feature = "cuda"))]
pub fn multiprocessor_count(_ordinal: usize) -> Option<usize> {
    None
}
