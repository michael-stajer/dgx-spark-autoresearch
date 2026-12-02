//! Native GB10 wrappers. Host transfers synchronize before releasing borrowed slices.

use std::ffi::c_void;
use std::marker::PhantomData;

use anyhow::{Result, bail};

#[allow(non_camel_case_types)]
pub type sq_stream_t = *mut c_void;
#[allow(non_camel_case_types)]
pub type sq_cublas_t = *mut c_void;

unsafe extern "C" {
    fn sq_graph_begin(st: sq_stream_t) -> i32;
    fn sq_graph_end(st: sq_stream_t, out: *mut *mut c_void) -> i32;
    fn sq_graph_launch(graph: *mut c_void, st: sq_stream_t) -> i32;
    fn sq_graph_destroy(graph: *mut c_void) -> i32;
    pub fn sq_argmax_f32(
        x: *const f32,
        scores: *mut f32,
        ids: *mut u32,
        out: *mut u32,
        rows: i32,
        cols: i32,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    pub fn sq_cuda_free(ptr: *mut c_void) -> i32;
    pub fn sq_cuda_memcpy_h2d(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_cuda_memcpy_d2h(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_stream_create(st: *mut sq_stream_t) -> i32;
    pub fn sq_stream_sync(st: sq_stream_t) -> i32;
    pub fn sq_stream_destroy(st: sq_stream_t) -> i32;
    pub fn sq_cublas_create(h: *mut sq_cublas_t, st: sq_stream_t) -> i32;
    pub fn sq_cublas_destroy(h: sq_cublas_t) -> i32;
    pub fn sq_gemm_f16(
        h: sq_cublas_t,
        a: *const u16,
        b: *const u16,
        c: *mut u16,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn sq_rmsnorm_f16(
        x: *const u16,
        w: *const u16,
        y: *mut u16,
        rows: i32,
        d: i32,
        eps: f32,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_device_info(
        major: *mut i32,
        minor: *mut i32,
        free: *mut usize,
        total: *mut usize,
    ) -> i32;
    pub fn sq_qk_cache_position(
        qkv: *mut u16,
        qw: *const u16,
        kw: *const u16,
        kc: *mut u16,
        vc: *mut u16,
        b: i32,
        pos: *const u32,
        cap: i32,
        nq: i32,
        nkv: i32,
        theta: f32,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_qk_cache(
        qkv: *mut u16,
        qw: *const u16,
        kw: *const u16,
        kc: *mut u16,
        vc: *mut u16,
        b: i32,
        pos: i32,
        cap: i32,
        nq: i32,
        nkv: i32,
        theta: f32,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_attention_position(
        qkv: *const u16,
        kc: *const u16,
        vc: *const u16,
        out: *mut u16,
        b: i32,
        pos: *const u32,
        cap: i32,
        nq: i32,
        nkv: i32,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_attention(
        qkv: *const u16,
        kc: *const u16,
        vc: *const u16,
        out: *mut u16,
        b: i32,
        pos: i32,
        cap: i32,
        nq: i32,
        nkv: i32,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_logits(
        h: sq_cublas_t,
        a: *const u16,
        w: *const u16,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub fn sq_swiglu_packed_f16(
        gate_up: *const u16,
        out: *mut u16,
        rows: i32,
        inter: i32,
        st: sq_stream_t,
    ) -> i32;
    pub fn sq_residual_add_f16(dst: *mut u16, src: *const u16, n: usize, st: sq_stream_t) -> i32;
}

#[inline]
pub fn check(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        bail!("CUDA/cuBLAS error in {op}: code={code}")
    }
}

/// Validate one visible GB10 before any model allocation. RAM is a shared pool.
pub fn enforce_gb10_guard() -> Result<serde_json::Value> {
    anyhow::ensure!(
        std::env::var_os("CUDA_DEVICE_MODALITY").is_none(),
        "Unset CUDA_DEVICE_MODALITY on GB10"
    );
    let (mut major, mut minor, mut free, mut total) = (0, 0, 0, 0);
    check(
        unsafe { sq_device_info(&mut major, &mut minor, &mut free, &mut total) },
        "require one visible SM12.1 GB10",
    )?;
    let available = available_bytes()?;
    anyhow::ensure!(
        available >= 15 * 1024 * 1024 * 1024,
        "Need 15 GiB available shared RAM before loading Qwen"
    );
    Ok(
        serde_json::json!({"compute_capability":[major,minor],"cuda_free_bytes":free,"cuda_total_bytes":total,"host_available_bytes":available}),
    )
}
pub fn available_bytes() -> Result<usize> {
    let text = std::fs::read_to_string("/proc/meminfo")?;
    let kib = text
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|s| s.split_whitespace().next())
        .ok_or_else(|| anyhow::anyhow!("No MemAvailable"))?
        .parse::<usize>()?;
    Ok(kib * 1024)
}

pub struct CudaStream(sq_stream_t);
unsafe impl Send for CudaStream {}

impl CudaStream {
    pub fn new() -> Result<Self> {
        let mut s = std::ptr::null_mut();
        check(unsafe { sq_stream_create(&mut s) }, "stream_create")?;
        Ok(Self(s))
    }
    pub fn raw(&self) -> sq_stream_t {
        self.0
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { sq_stream_sync(self.0) }, "stream_sync")
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sq_stream_destroy(self.0);
            }
        }
    }
}

pub struct CublasHandle(sq_cublas_t);
unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub fn new(st: &CudaStream) -> Result<Self> {
        let mut h = std::ptr::null_mut();
        check(
            unsafe { sq_cublas_create(&mut h, st.raw()) },
            "cublas_create",
        )?;
        Ok(Self(h))
    }
    pub fn raw(&self) -> sq_cublas_t {
        self.0
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sq_cublas_destroy(self.0);
            }
        }
    }
}

pub struct DeviceBuf<T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}
unsafe impl<T: Send> Send for DeviceBuf<T> {}

impl<T> DeviceBuf<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        let bytes = len
            .max(1)
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| anyhow::anyhow!("allocation overflow"))?;
        let mut raw = std::ptr::null_mut();
        check(unsafe { sq_cuda_malloc(&mut raw, bytes) }, "cudaMalloc")?;
        Ok(Self {
            ptr: raw.cast(),
            len,
            _marker: PhantomData,
        })
    }
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn copy_from_host(&mut self, src: &[T], st: &CudaStream) -> Result<()> {
        anyhow::ensure!(src.len() <= self.len, "host upload exceeds buffer");
        let bytes = std::mem::size_of_val(src);
        check(
            unsafe { sq_cuda_memcpy_h2d(self.ptr.cast(), src.as_ptr().cast(), bytes, st.raw()) },
            "memcpy_h2d",
        )
    }
    pub fn copy_to_host(&self, dst: &mut [T], st: &CudaStream) -> Result<()> {
        anyhow::ensure!(dst.len() <= self.len, "host download exceeds buffer");
        let bytes = std::mem::size_of_val(dst);
        check(
            unsafe {
                sq_cuda_memcpy_d2h(dst.as_mut_ptr().cast(), self.ptr.cast(), bytes, st.raw())
            },
            "memcpy_d2h",
        )
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = sq_cuda_free(self.ptr.cast());
            }
        }
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;
    #[test]
    fn exact_selection_ties_boundaries_and_nonfinite() -> Result<()> {
        enforce_gb10_guard()?;
        let st = CudaStream::new()?;
        for cols in [1usize, 31, 256, 1024, 1025, 151936] {
            for rows in [1usize, 4, 8] {
                let mut x: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i * 37) % 101) as f32 - 50.)
                    .collect();
                for row in 0..rows {
                    x[row * cols + cols - 1] = 100.;
                    x[row * cols + cols / 2] = 100.;
                }
                let parts = cols.div_ceil(1024);
                let mut input = DeviceBuf::alloc(x.len())?;
                let mut scores = DeviceBuf::alloc(rows * parts)?;
                let mut ids = DeviceBuf::alloc(rows * parts)?;
                let mut out = DeviceBuf::alloc(rows)?;
                let mut run = |x: &[f32]| -> Result<Vec<u32>> {
                    input.copy_from_host(x, &st)?;
                    check(
                        unsafe {
                            sq_argmax_f32(
                                input.as_ptr(),
                                scores.as_mut_ptr(),
                                ids.as_mut_ptr(),
                                out.as_mut_ptr(),
                                rows as i32,
                                cols as i32,
                                st.raw(),
                            )
                        },
                        "selection test",
                    )?;
                    let mut result = vec![0; rows];
                    out.copy_to_host(&mut result, &st)?;
                    Ok(result)
                };
                let reference = |x: &[f32]| -> Vec<u32> {
                    x.chunks(cols)
                        .map(|r| {
                            if r.iter().any(|v| !v.is_finite()) {
                                return u32::MAX;
                            }
                            let mut id = 0;
                            for k in 1..r.len() {
                                if r[k] > r[id] {
                                    id = k;
                                }
                            }
                            id as u32
                        })
                        .collect()
                };
                assert_eq!(run(&x)?, reference(&x));
                x.fill(-0.);
                x[cols - 1] = 0.;
                assert_eq!(run(&x)?, reference(&x));
                x.fill(-f32::MAX);
                assert_eq!(run(&x)?, reference(&x));
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    for offset in [0, cols / 2, cols - 1] {
                        x.fill(-1.);
                        x[(rows - 1) * cols + offset] = bad;
                        assert_eq!(run(&x)?, reference(&x));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Captured same-stream operations over fixed engine-owned buffers.
pub struct CudaGraph(*mut c_void);
unsafe impl Send for CudaGraph {}
impl CudaGraph {
    pub fn begin(st: sq_stream_t) -> Result<()> {
        check(unsafe { sq_graph_begin(st) }, "graph capture begin")
    }
    pub fn finish(st: sq_stream_t) -> Result<Self> {
        let mut graph = std::ptr::null_mut();
        check(unsafe { sq_graph_end(st, &mut graph) }, "graph instantiate")?;
        Ok(Self(graph))
    }
    pub fn launch(&self, st: sq_stream_t) -> Result<()> {
        check(unsafe { sq_graph_launch(self.0, st) }, "graph replay")
    }
}
impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe {
            let _ = sq_graph_destroy(self.0);
        }
    }
}
