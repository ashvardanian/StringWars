//! The Metal facts the harness reads beside StringZilla's own calls, mirrored by `metal.py`.
//! Engine memory needs nothing here, as `UnifiedAllocator` places it in Metal's shared buffers.

#[cfg(feature = "metal")]
use std::ffi::{c_char, c_void};

/// Number of GPU cores on the given Apple GPU, each counted as one core for batch sizing, or None
/// when the query fails. Metal reports no core count, so it comes from the `gpu-core-count`
/// property of the device's `AGXAccelerator` entry in the IORegistry.
#[cfg(feature = "metal")]
pub fn core_count(ordinal: usize) -> Option<usize> {
    #[link(name = "IOKit", kind = "framework")]
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingServices(
            port: u32,
            matching: *mut c_void,
            iterator: *mut u32,
        ) -> i32;
        fn IOIteratorNext(iterator: u32) -> u32;
        fn IOObjectRelease(object: u32) -> i32;
        fn IORegistryEntryCreateCFProperty(
            entry: u32,
            key: *const c_void,
            allocator: *const c_void,
            options: u32,
        ) -> *const c_void;
        fn CFStringCreateWithCString(
            allocator: *const c_void,
            text: *const c_char,
            encoding: u32,
        ) -> *const c_void;
        fn CFNumberGetValue(number: *const c_void, kind: isize, value: *mut i64) -> u8;
        fn CFRelease(object: *const c_void);
    }
    const UTF8_ENCODING: u32 = 0x0800_0100; // `kCFStringEncodingUTF8`
    const SIGNED_64_BIT: isize = 4; // `kCFNumberSInt64Type`
    unsafe {
        let matching = IOServiceMatching(c"AGXAccelerator".as_ptr());
        let mut iterator = 0;
        if IOServiceGetMatchingServices(0, matching, &mut iterator) != 0 {
            return None;
        }
        let mut entry = IOIteratorNext(iterator);
        for _ in 0..ordinal {
            IOObjectRelease(entry);
            entry = IOIteratorNext(iterator);
        }
        IOObjectRelease(iterator);
        if entry == 0 {
            return None;
        }
        let key =
            CFStringCreateWithCString(std::ptr::null(), c"gpu-core-count".as_ptr(), UTF8_ENCODING);
        let property = IORegistryEntryCreateCFProperty(entry, key, std::ptr::null(), 0);
        CFRelease(key);
        IOObjectRelease(entry);
        if property.is_null() {
            return None;
        }
        let mut count: i64 = 0;
        let read = CFNumberGetValue(property, SIGNED_64_BIT, &mut count);
        CFRelease(property);
        (read != 0 && count > 0).then_some(count as usize)
    }
}

/// Without the Metal feature there is no device to query, so callers use their fallback core count.
#[cfg(not(feature = "metal"))]
pub fn core_count(_ordinal: usize) -> Option<usize> {
    None
}
