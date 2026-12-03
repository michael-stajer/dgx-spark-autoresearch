//! One managed allocation per native tensor. GB10 CPU/GPU share these bytes.
use anyhow::{Result, ensure};
use std::{ffi::c_void, ptr::NonNull};
unsafe extern "C" {
    fn spark_resident_alloc(bytes: usize, out: *mut *mut c_void) -> i32;
    fn spark_resident_stats(calls: *mut usize, bytes: *mut usize);
    fn spark_resident_free(ptr: *mut c_void) -> i32;
}
#[derive(Debug)]
pub struct NativeBytes {
    ptr: NonNull<u8>,
    len: usize,
}
impl NativeBytes {
    pub fn load(
        bytes: usize,
        mut fill: impl FnMut(&mut dyn FnMut(u64, &[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<Self> {
        ensure!(bytes > 0, "empty resident tensor");
        let mut ptr = std::ptr::null_mut();
        let status = unsafe { spark_resident_alloc(bytes, &mut ptr) };
        ensure!(status == 0, "resident CUDA allocation failed:{status}");
        let out = Self {
            ptr: NonNull::new(ptr.cast())
                .ok_or_else(|| anyhow::anyhow!("null managed allocation"))?,
            len: bytes,
        };
        let mut written = 0usize;
        fill(&mut |offset, chunk| {
            ensure!(
                offset == written as u64
                    && !chunk.is_empty()
                    && written.checked_add(chunk.len()).is_some_and(|n| n <= bytes),
                "noncontiguous resident transfer"
            );
            // CUDA allocation is CPU-addressable. Initialize before exposing a Rust slice.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    out.ptr.as_ptr().add(written),
                    chunk.len(),
                );
            }
            written += chunk.len();
            Ok(())
        })?;
        ensure!(written == bytes, "incomplete resident transfer");
        Ok(out)
    }
    pub fn as_slice(&self) -> &[u8] {
        // The loader initializes every byte; callers only receive immutable borrows.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}
impl Drop for NativeBytes {
    fn drop(&mut self) {
        unsafe {
            spark_resident_free(self.ptr.as_ptr().cast());
        }
    }
}

pub fn stats() -> (usize, usize) {
    let (mut calls, mut bytes) = (0, 0);
    unsafe {
        spark_resident_stats(&mut calls, &mut bytes);
    }
    (calls, bytes)
}
