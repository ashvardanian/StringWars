//! The HIP runtime calls the harness makes beside StringZilla's own, mirrored by `rocm.py`.
//! The runtime is the one StringZilla's `rocm` feature links.

/// Points the HIP runtime at `ordinal`, so later allocations land on the device whose ordinal a row
/// is named after. Returns false when ROCm is unavailable or the ordinal does not exist.
#[cfg(feature = "rocm")]
pub fn select_device(ordinal: usize) -> bool {
    extern "C" {
        fn hipSetDevice(device: i32) -> i32;
    }
    unsafe { hipSetDevice(ordinal as i32) == 0 }
}

/// Without the ROCm feature there is no device to select.
#[cfg(not(feature = "rocm"))]
pub fn select_device(_ordinal: usize) -> bool {
    false
}

/// Number of compute units on the given HIP device, each counted as one core for batch sizing, or
/// None when ROCm is unavailable or the query fails. The attribute id 63 is
/// `hipDeviceAttributeMultiprocessorCount`.
#[cfg(feature = "rocm")]
pub fn compute_unit_count(ordinal: usize) -> Option<usize> {
    extern "C" {
        fn hipDeviceGetAttribute(value: *mut i32, attribute: i32, device: i32) -> i32;
    }
    const COMPUTE_UNIT_COUNT_ATTRIBUTE: i32 = 63;
    let mut count: i32 = 0;
    let status =
        unsafe { hipDeviceGetAttribute(&mut count, COMPUTE_UNIT_COUNT_ATTRIBUTE, ordinal as i32) };
    (status == 0 && count > 0).then_some(count as usize)
}

/// Without the ROCm feature there is no device to query, so callers use their fallback core count.
#[cfg(not(feature = "rocm"))]
pub fn compute_unit_count(_ordinal: usize) -> Option<usize> {
    None
}
