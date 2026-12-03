//! One managed allocation per native tensor. GB10 CPU/GPU share these bytes.
use anyhow::{Context, Result, ensure};
use std::{ffi::c_void, ptr::NonNull};
unsafe extern "C" {
    fn spark_resident_alloc(bytes: usize, out: *mut *mut c_void) -> i32;
    fn spark_resident_stats(calls: *mut usize, bytes: *mut usize);
    fn spark_resident_free(ptr: *mut c_void) -> i32;
}
#[derive(Debug)]
struct Allocation {
    ptr: NonNull<u8>,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        unsafe {
            spark_resident_free(self.ptr.as_ptr().cast());
        }
    }
}
#[derive(Debug)]
pub struct NativeBytes {
    allocation: std::sync::Arc<Allocation>,
    offset: usize,
    len: usize,
}
impl NativeBytes {
    pub fn allocation_bytes(lengths: &[usize]) -> Result<usize> {
        ensure!(!lengths.is_empty(), "empty resident arena");
        let mut total = 0usize;
        for len in lengths {
            ensure!(*len > 0, "empty resident tensor");
            total = total.checked_add(255).context("arena alignment overflow")? & !255;
            total = total.checked_add(*len).context("arena size overflow")?;
        }
        Ok(total)
    }
    pub fn load(
        bytes: usize,
        mut fill: impl FnMut(&mut dyn FnMut(u64, &[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<Self> {
        Self::load_many(&[bytes], |_, sink| fill(sink))?
            .pop()
            .context("resident tensor missing")
    }
    /// All snapshots share one allocation; none is exposed before every fill succeeds.
    pub fn load_many(
        lengths: &[usize],
        mut fill: impl FnMut(usize, &mut dyn FnMut(u64, &[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<Vec<Self>> {
        let total = Self::allocation_bytes(lengths)?;
        let mut ptr = std::ptr::null_mut();
        let code = unsafe { spark_resident_alloc(total, &mut ptr) };
        ensure!(code == 0, "resident CUDA arena allocation failed:{code}");
        let allocation = std::sync::Arc::new(Allocation {
            ptr: NonNull::new(ptr.cast()).context("null resident arena")?,
        });
        let mut out = Vec::with_capacity(lengths.len());
        let mut offset = 0usize;
        for (index, len) in lengths.iter().copied().enumerate() {
            offset = offset.checked_add(255).context("arena offset overflow")? & !255;
            let mut written = 0usize;
            fill(index, &mut |position, chunk| {
                ensure!(
                    position == written as u64
                        && !chunk.is_empty()
                        && written.checked_add(chunk.len()).is_some_and(|n| n <= len),
                    "noncontiguous resident transfer"
                );
                // The allocation owns total bytes; checked aligned regions never overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        chunk.as_ptr(),
                        allocation.ptr.as_ptr().add(offset + written),
                        chunk.len(),
                    );
                }
                written += chunk.len();
                Ok(())
            })?;
            ensure!(written == len, "incomplete resident transfer");
            out.push(Self {
                allocation: allocation.clone(),
                offset,
                len,
            });
            offset = offset.checked_add(len).context("arena offset overflow")?;
        }
        Ok(out)
    }
    pub fn as_slice(&self) -> &[u8] {
        // Every region is fully initialized before load_many publishes any borrow.
        unsafe {
            std::slice::from_raw_parts(self.allocation.ptr.as_ptr().add(self.offset), self.len)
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
