#include "v4_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <float.h>

// ============================================================================
// Low-level SM_121a helpers
// ============================================================================

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ __half2 cvt_fp4x2_to_half2(uint32_t byte_val) {
    uint32_t out;
    uint16_t b16 = (uint16_t)(byte_val & 0xFFu);
    asm("{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(out)
        : "h"(b16));
    return *reinterpret_cast<__half2*>(&out);
}

__device__ __forceinline__ void cvt_fp4x8_to_h2x4(
    uint32_t u, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    uint32_t r0, r1, r2, r3;
    asm(
        "{\n\t"
        ".reg .b16 lo, hi;\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {lo, hi}, %4;\n\t"
        "mov.b16 {b0, b1}, lo;\n\t"
        "mov.b16 {b2, b3}, hi;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(u));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// CUDA runtime wrappers
// ============================================================================

extern "C" {

int v4_cuda_set_device(int dev) {
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    return (int)cudaSetDevice(dev);
}

void* v4_cuda_malloc(size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[cuda] cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
        return nullptr;
    }
    return p;
}

void v4_cuda_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

int v4_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

static uint8_t* g_h2d_stage = nullptr;
static size_t   g_h2d_stage_pos = 0;
static constexpr size_t H2D_STAGE_CAP = 1024 * 1024; // 1 MB pinned ring buffer

int v4_cuda_memcpy_h2d_async_staged(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    if (!g_h2d_stage) {
        if (cudaHostAlloc(&g_h2d_stage, H2D_STAGE_CAP, cudaHostAllocDefault) != cudaSuccess) {
            return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        }
    }
    size_t aligned = (bytes + 15) & ~size_t(15);
    if (aligned > H2D_STAGE_CAP) {
        return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    }
    if (g_h2d_stage_pos + aligned > H2D_STAGE_CAP) {
        g_h2d_stage_pos = 0;
    }
    uint8_t* slot = g_h2d_stage + g_h2d_stage_pos;
    g_h2d_stage_pos += aligned;
    memcpy(slot, src, bytes);
    return (int)cudaMemcpyAsync(dst, slot, bytes, cudaMemcpyHostToDevice, stream);
}

int v4_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int v4_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
}

int v4_cuda_memset_async(void* ptr, int val, size_t bytes, cudaStream_t stream) {
    return (int)cudaMemsetAsync(ptr, val, bytes, stream);
}

cudaStream_t v4_cuda_stream_create(void) {
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    return s;
}

__global__ void l2_prefetch_kernel(const char* p, size_t bytes) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 128;
    size_t step = (size_t)gridDim.x * blockDim.x * 128;
    for (; i < bytes; i += step) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + i));
}
int v4_l2_prefetch(const void* p, size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return 0;
    l2_prefetch_kernel<<<16, 256, 0, stream>>>((const char*)p, bytes);
    return (int)cudaGetLastError();
}

int v4_cuda_stream_sync(cudaStream_t stream) { return (int)cudaStreamSynchronize(stream); }
int v4_cuda_device_sync(void) { return (int)cudaDeviceSynchronize(); }

int v4_cuda_check_last_error(const char* tag) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[cuda] error at %s: %s\n", tag, cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}


int v4_cuda_stream_begin_capture(cudaStream_t stream) {
    return (int)cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
}

V4CudaGraphExec v4_cuda_stream_end_capture_instantiate(cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess || !graph) {
        fprintf(stderr, "[cuda] cudaStreamEndCapture failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        fprintf(stderr, "[cuda] cudaGraphInstantiate failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    return (V4CudaGraphExec)exec;
}

int v4_cuda_graph_launch(V4CudaGraphExec exec, cudaStream_t stream) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)exec, stream);
}

void v4_cuda_graph_exec_destroy(V4CudaGraphExec exec) {
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec);
}

} // extern "C"

__global__ void f32_to_bf16_copy_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

extern "C" void v4_f32_to_bf16_inplace(void* ptr, size_t n, cudaStream_t stream) {
    __nv_bfloat16* tmp = nullptr;
    cudaMalloc(&tmp, n * sizeof(__nv_bfloat16));
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    f32_to_bf16_copy_kernel<<<blocks, threads, 0, stream>>>((const float*)ptr, tmp, n);
    cudaMemcpyAsync(ptr, tmp, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
    cudaStreamSynchronize(stream);
    cudaFree(tmp);
}

__global__ void quantize_bf16_to_fp8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ in,
    uint8_t* __restrict__ out,
    float* __restrict__ scales,
    int rows, int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* r_in = in + (size_t)row * cols;
    uint8_t* r_out = out + (size_t)row * cols;
    float amax = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        amax = fmaxf(amax, fabsf(__bfloat162float(r_in[c])));
    }
    __shared__ float sm[32];
    int lane = tid & 31, wid = tid >> 5;
    amax = warp_reduce_max(amax);
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float max_val = sm[0];
    float sc = (max_val > 1e-12f) ? (max_val / 448.0f) : 1.0f;
    float inv_sc = 1.0f / sc;
    if (tid == 0) scales[row] = sc;
    for (int c = tid; c < cols; c += blockDim.x) {
        float v = __bfloat162float(r_in[c]) * inv_sc;
        __nv_fp8_e4m3 q(v);
        r_out[c] = q.__x;
    }
}

extern "C" void v4_quantize_bf16_to_fp8_rowwise(
    const void* d_in_bf16, uint8_t* d_out_fp8, float* d_out_scale,
    int rows, int cols, cudaStream_t stream) {
    quantize_bf16_to_fp8_rowwise_kernel<<<rows, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_in_bf16, d_out_fp8, d_out_scale, rows, cols);
}

__global__ void copy_bufs_batched_kernel(
    void* const* __restrict__ dsts,
    const void* const* __restrict__ srcs,
    const size_t* __restrict__ bytes_arr,
    int n_bufs
) {
    int bi = blockIdx.x;
    if (bi >= n_bufs) return;
    size_t n_vec = bytes_arr[bi] >> 4; // all compressor buffers are 16-byte aligned multiples of 16B
    uint4* dst = reinterpret_cast<uint4*>(dsts[bi]);
    const uint4* src = reinterpret_cast<const uint4*>(srcs[bi]);
    for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

extern "C" void v4_copy_bufs_batched(
    void* const* d_dsts, const void* const* d_srcs, const size_t* d_bytes,
    int n_bufs, cudaStream_t stream) {
    if (n_bufs <= 0) return;
    copy_bufs_batched_kernel<<<n_bufs, 256, 0, stream>>>(d_dsts, d_srcs, d_bytes, n_bufs);
}

// ============================================================================
// 1. Precompute interleaved RoPE (standard or YaRN)
// ============================================================================

__global__ void precompute_rope_kernel(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int max_seq, int rope_dim,
    float base_theta, int orig_max_pos, float factor, float beta_fast, float beta_slow
) {
    int half = rope_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_seq * half) return;
    int pos = idx / half;
    int d = idx % half;

    float freq = 1.0f / powf(base_theta, (2.0f * (float)d) / (float)rope_dim);
    if (orig_max_pos > 0) {
        float two_pi = 6.28318530717958647692f;
        auto find_dim = [&](float num_rot) {
            return ((float)rope_dim * logf((float)orig_max_pos / (num_rot * two_pi))) / (2.0f * logf(base_theta));
        };
        float low = fmaxf(floorf(find_dim(beta_fast)), 0.0f);
        float high = fminf(ceilf(find_dim(beta_slow)), (float)(rope_dim - 1));
        if (low == high) high += 0.001f;
        float ramp = fminf(fmaxf(((float)d - low) / (high - low), 0.0f), 1.0f);
        float smooth = 1.0f - ramp;
        freq = (freq / factor) * (1.0f - smooth) + freq * smooth;
    }
    float angle = (float)pos * freq;
    cos_out[idx] = cosf(angle);
    sin_out[idx] = sinf(angle);
}

extern "C" void v4_precompute_rope(
    float* d_cos, float* d_sin,
    int max_seq, int rope_dim,
    float base_theta, int orig_max_pos, float factor, float beta_fast, float beta_slow,
    cudaStream_t stream) {
    int total = max_seq * (rope_dim >> 1);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    precompute_rope_kernel<<<blocks, threads, 0, stream>>>(
        d_cos, d_sin, max_seq, rope_dim, base_theta, orig_max_pos, factor, beta_fast, beta_slow);
}

// ============================================================================
// 2. Embed + HC expand
// ============================================================================

__global__ void embed_hc_expand_kernel(
    const __nv_bfloat16* __restrict__ embed_w,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ h_out,
    int B, int dim, int hc_mult
) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= dim) return;
    int tid = tok_ids[b];
    __nv_bfloat16 v = embed_w[(size_t)tid * dim + d];
    #pragma unroll
    for (int c = 0; c < hc_mult; ++c) {
        h_out[((size_t)b * hc_mult + c) * dim + d] = v;
    }
}

extern "C" void v4_embed_hc_expand(
    const void* embed_w, const int32_t* d_tok_ids, void* d_h,
    int B, int dim, int hc_mult, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((dim + 255) / 256, B);
    embed_hc_expand_kernel<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)embed_w, d_tok_ids, (__nv_bfloat16*)d_h, B, dim, hc_mult);
}

// ============================================================================
// 3. Hyper-Connections pre + Sinkhorn (exact to 0731_model.py / kernel.py)
// ============================================================================

// Parallel 96-block (24 rows x 4 k-splits = 2 exact waves on 48 SMs, ZERO wave tail!) HC pre
static float* g_hc_split_buf = nullptr; // [64 * 100] (96 row-splits + 4 sq-splits per token)

static void ensure_hc_scratch() {
    if (!g_hc_split_buf) {
        cudaMalloc(&g_hc_split_buf, 4096 * 100 * sizeof(float));
    }
}

template <int M_TOK>
__global__ void hc_mix_dot_4split_kernel(
    const __nv_bfloat16* __restrict__ h_in,  // [M_TOK, 16384]
    const __nv_bfloat16* __restrict__ hc_fn, // [24, 16384] BF16 (converted from FP32 once at load!)
    float* __restrict__ split_out,           // [M_TOK, 100]
    int n_flat
) {
    int blk = blockIdx.x; // 0..95
    int row = blk >> 2;   // 0..23
    int ks  = blk & 3;    // 0..3
    int tid = threadIdx.x;
    int chunk = n_flat >> 2; // 4096
    int i_start = ks * chunk;
    int i_end   = i_start + chunk;
    const __nv_bfloat16* fn_row = hc_fn + (size_t)row * n_flat;

    float acc[M_TOK];
    float sq[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) { acc[m] = 0.0f; sq[m] = 0.0f; }

    for (int i = i_start + tid * 8; i < i_end; i += blockDim.x * 8) {
        uint4 fv = __ldg(reinterpret_cast<const uint4*>(fn_row + i));
        const __nv_bfloat162* fb = reinterpret_cast<const __nv_bfloat162*>(&fv);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(h_in + (size_t)m * n_flat + i));
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __nv_bfloat162 ha = __hmul2(xb[0], fb[0]);
            __nv_bfloat162 hb = __hmul2(xb[1], fb[1]);
            ha = __hfma2(xb[2], fb[2], ha);
            hb = __hfma2(xb[3], fb[3], hb);
            float2 fa = __bfloat1622float2(ha);
            float2 fb2 = __bfloat1622float2(hb);
            acc[m] += fa.x + fa.y + fb2.x + fb2.y;
            if (row == 0) {
                __nv_bfloat162 sa = __hmul2(xb[0], xb[0]);
                __nv_bfloat162 sb = __hmul2(xb[1], xb[1]);
                sa = __hfma2(xb[2], xb[2], sa);
                sb = __hfma2(xb[3], xb[3], sb);
                float2 sfa = __bfloat1622float2(sa);
                float2 sfb = __bfloat1622float2(sb);
                sq[m] += sfa.x + sfa.y + sfb.x + sfb.y;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float tot = block_reduce_sum(acc[m]);
        if (tid == 0) split_out[m * 100 + blk] = tot;
        if (row == 0) {
            float stot = block_reduce_sum(sq[m]);
            if (tid == 0) split_out[m * 100 + 96 + ks] = stot;
        }
    }
}

__global__ void hc_sinkhorn_finish_kernel(
    const float* __restrict__ split_in, // [B, 100]
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int n_flat, int hc_mult, int sinkhorn_iters, float norm_eps, float hc_eps
) {
    int b = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float* sb = split_in + b * 100;
    float sq_sum = sb[96] + sb[97] + sb[98] + sb[99];
    float rsqrt_val = rsqrtf(sq_sum / (float)n_flat + norm_eps);
    float mixes[24];
    for (int r = 0; r < 24; ++r) {
        mixes[r] = (sb[r * 4] + sb[r * 4 + 1] + sb[r * 4 + 2] + sb[r * 4 + 3]) * rsqrt_val;
    }

    float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
    for (int j = 0; j < hc_mult; ++j) {
        pre_out[b * hc_mult + j] = 1.0f / (1.0f + expf(-(mixes[j] * s0 + hc_base[j]))) + hc_eps;
        post_out[b * hc_mult + j] = 2.0f / (1.0f + expf(-(mixes[j + hc_mult] * s1 + hc_base[j + hc_mult])));
    }
    float comb[4][4];
    for (int i = 0; i < 4; ++i) {
        float rmax = -FLT_MAX;
        for (int j = 0; j < 4; ++j) {
            float v = mixes[8 + i * 4 + j] * s2 + hc_base[8 + i * 4 + j];
            comb[i][j] = v;
            rmax = fmaxf(rmax, v);
        }
        float rsum = 0.0f;
        for (int j = 0; j < 4; ++j) {
            comb[i][j] = expf(comb[i][j] - rmax);
            rsum += comb[i][j];
        }
        for (int j = 0; j < 4; ++j) comb[i][j] = comb[i][j] / rsum + hc_eps;
    }
    for (int j = 0; j < 4; ++j) {
        float csum = comb[0][j] + comb[1][j] + comb[2][j] + comb[3][j] + hc_eps;
        float inv = 1.0f / csum;
        for (int i = 0; i < 4; ++i) comb[i][j] *= inv;
    }
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        for (int i = 0; i < 4; ++i) {
            float rsum = comb[i][0] + comb[i][1] + comb[i][2] + comb[i][3] + hc_eps;
            float inv = 1.0f / rsum;
            for (int j = 0; j < 4; ++j) comb[i][j] *= inv;
        }
        for (int j = 0; j < 4; ++j) {
            float csum = comb[0][j] + comb[1][j] + comb[2][j] + comb[3][j] + hc_eps;
            float inv = 1.0f / csum;
            for (int i = 0; i < 4; ++i) comb[i][j] *= inv;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) comb_out[b * 16 + i * 4 + j] = comb[i][j];
    }
}

// 1-launch Tensor Core HC prefill dot+sq kernel (replaces 320 <12> launches on B=3840 -> -0.75s on 7.4K TTFT!)
template <int MT>
__global__ void __launch_bounds__(64, 8) hc_mix_mma_prefill_kernel(
    const __nv_bfloat16* __restrict__ h_in,  // [B, 16384] BF16
    const __nv_bfloat16* __restrict__ hc_fn, // [24, 16384] BF16
    float* __restrict__ split_out,           // [B, 100] F32
    int B, int n_flat
) {
    int ks    = blockIdx.x;          // 0..3
    int blk_m = blockIdx.y * (MT * 8);
    int wid   = threadIdx.x >> 5;    // 0 or 1 (rows 0..15 and 16..23)
    int lane  = threadIdx.x & 31;
    int g     = lane >> 2;           // 0..7
    int t     = lane & 3;            // 0..3
    int row0  = wid * 16 + g;
    int row1  = row0 + 8;

    int chunk   = n_flat >> 2;       // 4096
    int k_start = ks * chunk;

    __shared__ __nv_bfloat16 sm_x[MT * 8][72];
    __shared__ float sm_sq[MT * 8];
    if (threadIdx.x < MT * 8) sm_sq[threadIdx.x] = 0.0f;
    __syncthreads();

    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    const __nv_bfloat16* w0_base = (row0 < 24) ? (hc_fn + (size_t)row0 * n_flat + k_start) : hc_fn;
    const __nv_bfloat16* w1_base = (row1 < 24) ? (hc_fn + (size_t)row1 * n_flat + k_start) : hc_fn;

    for (int k_sub = 0; k_sub < chunk; k_sub += 64) {
        // 64 threads load MT*8 x 64 bf16 = MT*64 uint4s AND accumulate sq_sum!
        for (int idx = threadIdx.x; idx < MT * 8 * 8; idx += 64) {
            int xm = idx >> 3;
            int xv = idx & 7;
            int gm = blk_m + xm;
            uint4 val = (gm < B) ? __ldg(reinterpret_cast<const uint4*>(h_in + (size_t)gm * n_flat + k_start + k_sub + (xv << 3)))
                                 : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x[xm][xv << 3]) = val;
            float sq = 0.0f;
            if (gm < B) {
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&val);
                __nv_bfloat162 s0 = __hmul2(xb[0], xb[0]);
                __nv_bfloat162 s1 = __hmul2(xb[1], xb[1]);
                s0 = __hfma2(xb[2], xb[2], s0);
                s1 = __hfma2(xb[3], xb[3], s1);
                float2 f0 = __bfloat1622float2(s0);
                float2 f1 = __bfloat1622float2(s1);
                sq = f0.x + f0.y + f1.x + f1.y;
            }
            // All 32 lanes must participate in __shfl_down_sync on SM_121 (even when B % 32 != 0)!
            sq += __shfl_down_sync(0xffffffff, sq, 4);
            sq += __shfl_down_sync(0xffffffff, sq, 2);
            sq += __shfl_down_sync(0xffffffff, sq, 1);
            if (gm < B && xv == 0) sm_sq[xm] += sq;
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int k0 = k_sub + step * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(w0_base + k0 + t * 2);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(w1_base + k0 + t * 2);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(w0_base + k0 + 8 + t * 2);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(w1_base + k0 + 8 + t * 2);
            int k_sm = step * 16;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_x[mt * 8 + g][k_sm + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_x[mt * 8 + g][k_sm + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m0 = blk_m + mt * 8 + t * 2;
        int m1 = m0 + 1;
        if (m0 < B) {
            if (row0 < 24) split_out[m0 * 100 + row0 * 4 + ks] = acc[mt][0];
            if (row1 < 24) split_out[m0 * 100 + row1 * 4 + ks] = acc[mt][2];
        }
        if (m1 < B) {
            if (row0 < 24) split_out[m1 * 100 + row0 * 4 + ks] = acc[mt][1];
            if (row1 < 24) split_out[m1 * 100 + row1 * 4 + ks] = acc[mt][3];
        }
    }
    if (threadIdx.x < MT * 8) {
        int gm = blk_m + threadIdx.x;
        if (gm < B) split_out[gm * 100 + 96 + ks] = sm_sq[threadIdx.x];
    }
}

extern "C" void v4_hc_pre_sinkhorn(
    const void* d_h, const float* hc_fn, const float* hc_scale, const float* hc_base,
    float* d_pre, float* d_post, float* d_comb,
    int B, int dim, int hc_mult, int sinkhorn_iters, float norm_eps, float hc_eps,
    cudaStream_t stream) {
    ensure_hc_scratch();
    int n_flat = hc_mult * dim;
    const __nv_bfloat16* H = (const __nv_bfloat16*)d_h;
    const __nv_bfloat16* FN = (const __nv_bfloat16*)hc_fn;
    if (B >= 32 && n_flat == 16384) {
        dim3 g_hc(4, (B + 31) / 32);
        hc_mix_mma_prefill_kernel<4><<<g_hc, 64, 0, stream>>>(H, FN, g_hc_split_buf, B, n_flat);
    } else {
    int done = 0;
    while (done < B) {
        int rem = B - done;
        const __nv_bfloat16* hb = H + (size_t)done * n_flat;
        float* sb = g_hc_split_buf + done * 100;
        if (rem >= 12) {
            hc_mix_dot_4split_kernel<12><<<96, 256, 0, stream>>>(hb, FN, sb, n_flat);
            done += 12;
        } else if (rem >= 6) {
            hc_mix_dot_4split_kernel<6><<<96, 256, 0, stream>>>(hb, FN, sb, n_flat);
            done += 6;
        } else if (rem >= 5) {
            hc_mix_dot_4split_kernel<5><<<96, 256, 0, stream>>>(hb, FN, sb, n_flat);
            done += 5;
        } else if (rem >= 4) {
            hc_mix_dot_4split_kernel<4><<<96, 256, 0, stream>>>(hb, FN, sb, n_flat);
            done += 4;
        } else if (rem >= 2) {
            hc_mix_dot_4split_kernel<2><<<96, 256, 0, stream>>>(hb, FN, sb, n_flat);
            done += 2;
        } else {
            hc_mix_dot_4split_kernel<1><<<96, 256, 0, stream>>>(hb, FN, sb, n_flat);
            done += 1;
        }
    }
    }
    hc_sinkhorn_finish_kernel<<<B, 32, 0, stream>>>(
        g_hc_split_buf, hc_scale, hc_base, d_pre, d_post, d_comb,
        n_flat, hc_mult, sinkhorn_iters, norm_eps, hc_eps);
}

// ============================================================================
// 4. Fused HC pre-reduce + RMSNorm
// ============================================================================

__global__ void hc_reduce_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h_in, // [B, 4, dim]
    const float* __restrict__ pre,          // [B, 4]
    const __nv_bfloat16* __restrict__ w,    // [dim]
    __nv_bfloat16* __restrict__ out,        // [B, dim]
    int dim, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float p0 = pre[b * 4 + 0];
    float p1 = pre[b * 4 + 1];
    float p2 = pre[b * 4 + 2];
    float p3 = pre[b * 4 + 3];
    const __nv_bfloat16* h0 = h_in + ((size_t)b * 4 + 0) * dim;
    const __nv_bfloat16* h1 = h_in + ((size_t)b * 4 + 1) * dim;
    const __nv_bfloat16* h2 = h_in + ((size_t)b * 4 + 2) * dim;
    const __nv_bfloat16* h3 = h_in + ((size_t)b * 4 + 3) * dim;

    // Cache reduced values in registers (dim=4096 / 256 threads = 16 vals/thread)
    float vals[16];
    float sq = 0.0f;
    int cnt = 0;
    for (int d = tid; d < dim; d += blockDim.x) {
        float y = p0 * __bfloat162float(h0[d]) + p1 * __bfloat162float(h1[d])
                + p2 * __bfloat162float(h2[d]) + p3 * __bfloat162float(h3[d]);
        // Match PyTorch: hc_pre returns bf16 before RMSNorm
        y = __bfloat162float(__float2bfloat16(y));
        vals[cnt++] = y;
        sq = fmaf(y, y, sq);
    }
    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / (float)dim + eps);

    __nv_bfloat16* y_out = out + (size_t)b * dim;
    cnt = 0;
    for (int d = tid; d < dim; d += blockDim.x) {
        float yn = vals[cnt++] * inv_rms * __bfloat162float(w[d]);
        y_out[d] = __float2bfloat16(yn);
    }
}

extern "C" void v4_hc_reduce_rmsnorm(
    const void* d_h, const float* d_pre, const void* norm_w, void* d_out,
    int B, int dim, int hc_mult, float eps, cudaStream_t stream) {
    (void)hc_mult;
    hc_reduce_rmsnorm_kernel<<<B, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_h, d_pre, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)d_out, dim, eps);
}

// ============================================================================
// 5. Fused HC post + RoCE RX add
// ============================================================================

__global__ void hc_post_add_kernel(
    const __nv_bfloat16* __restrict__ x_local, // [B, dim]
    const __nv_bfloat16* __restrict__ rx_peer, // [B, dim] or NULL
    const __nv_bfloat16* __restrict__ h_in,    // [B, 4, dim]
    __nv_bfloat16* __restrict__ h_out,         // [B, 4, dim]
    const float* __restrict__ post,            // [B, 4]
    const float* __restrict__ comb,            // [B, 4, 4]
    int B, int dim
) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= dim) return;

    float x = __bfloat162float(x_local[(size_t)b * dim + d]);
    if (rx_peer != nullptr) {
        uint16_t raw_rx;
        const uint16_t* rx_u16 = reinterpret_cast<const uint16_t*>(rx_peer + (size_t)b * dim + d);
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(raw_rx) : "l"(rx_u16));
        __nv_bfloat16 bf_rx = *reinterpret_cast<__nv_bfloat16*>(&raw_rx);
        x += __bfloat162float(bf_rx);
    }
    const __nv_bfloat16* hb = h_in + (size_t)b * 4 * dim;
    float r0 = __bfloat162float(hb[0 * dim + d]);
    float r1 = __bfloat162float(hb[1 * dim + d]);
    float r2 = __bfloat162float(hb[2 * dim + d]);
    float r3 = __bfloat162float(hb[3 * dim + d]);

    const float* pb = post + b * 4;
    const float* cb = comb + b * 16; // cb[r*4 + c]
    __nv_bfloat16* ob = h_out + (size_t)b * 4 * dim;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float y = pb[c] * x
                + cb[0 * 4 + c] * r0
                + cb[1 * 4 + c] * r1
                + cb[2 * 4 + c] * r2
                + cb[3 * 4 + c] * r3;
        ob[c * dim + d] = __float2bfloat16(y);
    }
}

extern "C" void v4_hc_post_add(
    const void* d_x_local, const void* d_rx_peer,
    const void* d_h_in, void* d_h_out,
    const float* d_post, const float* d_comb,
    int B, int dim, int hc_mult, cudaStream_t stream) {
    (void)hc_mult;
    dim3 block(256);
    dim3 grid((dim + 255) / 256, B);
    hc_post_add_kernel<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)d_x_local, (const __nv_bfloat16*)d_rx_peer,
        (const __nv_bfloat16*)d_h_in, (__nv_bfloat16*)d_h_out,
        d_post, d_comb, B, dim);
}

// ============================================================================
// 6. Fused HC head + final RMSNorm, and HC mean store for DSpark
// ============================================================================

__global__ void hc_head_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ h_in, // [B, 4, dim]
    const float* __restrict__ hc_fn,        // [4, 16384]
    const float* __restrict__ hc_scale,     // [1]
    const float* __restrict__ hc_base,      // [4]
    const __nv_bfloat16* __restrict__ w,    // [dim]
    __nv_bfloat16* __restrict__ out,        // [B, dim]
    int dim, float norm_eps, float hc_eps,
    __nv_bfloat16* __restrict__ xpre        // optional [B, dim] pre-norm hc_head output (confidence head input)
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int n_flat = 4 * dim;
    const __nv_bfloat16* x = h_in + (size_t)b * n_flat;

    float sq = 0.0f;
    for (int i = tid; i < n_flat; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        sq = fmaf(v, v, sq);
    }
    float total_sq = block_reduce_sum(sq);
    float rsqrt_val = rsqrtf(total_sq / (float)n_flat + norm_eps);

    __shared__ float pre[4];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (wid < 4) {
        const float* fn_row = hc_fn + (size_t)wid * n_flat;
        float acc = 0.0f;
        for (int i = lane; i < n_flat; i += 32) {
            acc = fmaf(__bfloat162float(x[i]), fn_row[i], acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            float m = acc * rsqrt_val;
            pre[wid] = 1.0f / (1.0f + expf(-(m * hc_scale[0] + hc_base[wid]))) + hc_eps;
        }
    }
    __syncthreads();

    float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    float vals[16];
    float sq2 = 0.0f;
    int cnt = 0;
    for (int d = tid; d < dim; d += blockDim.x) {
        float y = p0 * __bfloat162float(x[0 * dim + d])
                + p1 * __bfloat162float(x[1 * dim + d])
                + p2 * __bfloat162float(x[2 * dim + d])
                + p3 * __bfloat162float(x[3 * dim + d]);
        y = __bfloat162float(__float2bfloat16(y));
        vals[cnt++] = y;
        sq2 = fmaf(y, y, sq2);
        if (xpre) xpre[(size_t)b * dim + d] = __float2bfloat16(y);
    }
    float total_sq2 = block_reduce_sum(sq2);
    float inv_rms = rsqrtf(total_sq2 / (float)dim + norm_eps);
    __nv_bfloat16* y_out = out + (size_t)b * dim;
    cnt = 0;
    for (int d = tid; d < dim; d += blockDim.x) {
        y_out[d] = __float2bfloat16(vals[cnt++] * inv_rms * __bfloat162float(w[d]));
    }
}

extern "C" void v4_hc_head_rmsnorm(
    const void* d_h, const float* hc_fn, const float* hc_scale, const float* hc_base,
    const void* norm_w, void* d_out,
    int B, int dim, int hc_mult, float norm_eps, float hc_eps, cudaStream_t stream) {
    (void)hc_mult;
    hc_head_rmsnorm_kernel<<<B, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_h, hc_fn, hc_scale, hc_base,
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)d_out, dim, norm_eps, hc_eps, nullptr);
}

extern "C" void v4_hc_head_rmsnorm_pre(
    const void* d_h, const float* hc_fn, const float* hc_scale, const float* hc_base,
    const void* norm_w, void* d_out, void* d_xpre,
    int B, int dim, int hc_mult, float norm_eps, float hc_eps, cudaStream_t stream) {
    (void)hc_mult;
    hc_head_rmsnorm_kernel<<<B, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_h, hc_fn, hc_scale, hc_base,
        (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)d_out, dim, norm_eps, hc_eps,
        (__nv_bfloat16*)d_xpre);
}

// DSpark confidence logit per draft row: w . [xpre_row | markov_w1[tok_prev]] (fp32 accumulate).
__global__ void dspark_confidence_kernel(
    const __nv_bfloat16* __restrict__ xpre, const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ markov_w1, const int32_t* __restrict__ tok_prev,
    float* __restrict__ conf, int dim, int rank
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* x = xpre + (size_t)r * dim;
    const __nv_bfloat16* e = markov_w1 + (size_t)tok_prev[r] * rank;
    float acc = 0.f;
    for (int d = tid; d < dim; d += blockDim.x) acc = fmaf(__bfloat162float(w[d]), __bfloat162float(x[d]), acc);
    for (int k = tid; k < rank; k += blockDim.x) acc = fmaf(__bfloat162float(w[dim + k]), __bfloat162float(e[k]), acc);
    float tot = block_reduce_sum(acc);
    if (tid == 0) conf[r] = tot;
}

extern "C" void v4_dspark_confidence(
    const void* d_xpre, const void* d_w, const void* d_markov_w1, const int32_t* d_tok_prev,
    float* d_conf, int rows, int dim, int rank, cudaStream_t stream) {
    dspark_confidence_kernel<<<rows, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_xpre, (const __nv_bfloat16*)d_w, (const __nv_bfloat16*)d_markov_w1,
        d_tok_prev, d_conf, dim, rank);
}

__global__ void hc_mean_store_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    __nv_bfloat16* __restrict__ main_hidden,
    int B, int dim, int slot, int n_slots
) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= dim) return;
    const __nv_bfloat16* hb = h_in + (size_t)b * 4 * dim;
    float s = 0.25f * (__bfloat162float(hb[0 * dim + d])
                     + __bfloat162float(hb[1 * dim + d])
                     + __bfloat162float(hb[2 * dim + d])
                     + __bfloat162float(hb[3 * dim + d]));
    main_hidden[((size_t)b * n_slots + slot) * dim + d] = __float2bfloat16(s);
}

extern "C" void v4_hc_mean_store(
    const void* d_h, void* d_main_hidden,
    int B, int dim, int hc_mult, int slot, int n_slots, cudaStream_t stream) {
    (void)hc_mult;
    dim3 block(256);
    dim3 grid((dim + 255) / 256, B);
    hc_mean_store_kernel<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)d_h, (__nv_bfloat16*)d_main_hidden, B, dim, slot, n_slots);
}

// ============================================================================
// 7. General RMSNorm BF16
// ============================================================================

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int dim, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* x = in + (size_t)b * dim;
    __nv_bfloat16* y = out + (size_t)b * dim;
    float sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float v = __bfloat162float(x[d]);
        sq = fmaf(v, v, sq);
    }
    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / (float)dim + eps);
    for (int d = tid; d < dim; d += blockDim.x) {
        y[d] = __float2bfloat16(__bfloat162float(x[d]) * inv_rms * __bfloat162float(w[d]));
    }
}

extern "C" void v4_rmsnorm_bf16(
    const void* d_in, const void* norm_w, void* d_out,
    int B, int dim, float eps, cudaStream_t stream) {
    rmsnorm_bf16_kernel<<<B, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_in, (const __nv_bfloat16*)norm_w, (__nv_bfloat16*)d_out, dim, eps);
}

// ============================================================================
// 8. Native SM_121a BF16x2 __hfma2 FP8 [128,128] GEMM (uint4 coalesced X + full 8-bit exponent!)
// ============================================================================

__device__ __forceinline__ __nv_bfloat162 cvt_fp8x2_to_bf16x2(uint16_t pair) {
    __half2 h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3);
    return __float22bfloat162_rn(__half22float2(h));
}

__global__ void bf16_to_fp16_vec_kernel(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(in + i));
        *reinterpret_cast<__half2*>(out + i) = __float22half2_rn(f);
    } else if (i < n) {
        out[i] = __float2half(__bfloat162float(in[i]));
    }
}

static inline void convert_bf16_to_fp16_fast(const void* d_in, __half* d_out, int n, cudaStream_t stream) {
    int pairs = (n + 1) >> 1;
    bf16_to_fp16_vec_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>((const __nv_bfloat16*)d_in, d_out, n);
}

// 16-lane (half-warp) or 32-lane (full warp) native BF16x2 __hfma2 FP8 [128,128] GEMM!
// Converts 16 FP8 -> 8 bf16x2 ONCE outside M_TOK loop, then does 128-bit uint4 X loads + pure native __hfma2!
template <int M_TOK, int LANES, bool ACCUM>
__global__ void __launch_bounds__(128, 8) fp8_b128_bf16x2_kernel(
    const __nv_bfloat16* __restrict__ X, // [M_TOK, K] BF16
    const uint8_t* __restrict__ W,       // [N, K] E4M3
    const uint8_t* __restrict__ S,       // [N/128, K/128] E8M0
    __nv_bfloat16* __restrict__ Y,       // [M_TOK, N]
    int N, int K
) {
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int row = (LANES == 16) ? (tid_g >> 4) : (tid_g >> 5);
    int lane = threadIdx.x & (LANES - 1);
    if (row >= N) return;

    int k_blocks = K >> 7;
    const uint8_t* s_row = S + (row >> 7) * k_blocks;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    int total_vec = K >> 4;
    for (int v = lane; v < total_vec; v += LANES) {
        uint4 wv = __ldg(w_row + v);
        int k0 = v << 4;
        float sc = ue8m0_to_f32(__ldg(s_row + (k0 >> 7)));

        __nv_bfloat162 wb0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.x & 0xFFFFu));
        __nv_bfloat162 wb1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.x >> 16));
        __nv_bfloat162 wb2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.y & 0xFFFFu));
        __nv_bfloat162 wb3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.y >> 16));

        __nv_bfloat162 p[M_TOK];
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xq0 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k0));
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xq0);
            __nv_bfloat162 ha = __hmul2(x0[0], wb0);
            __nv_bfloat162 hb = __hmul2(x0[1], wb1);
            ha = __hfma2(x0[2], wb2, ha);
            hb = __hfma2(x0[3], wb3, hb);
            p[m] = __hadd2(ha, hb);
        }

        wb0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.z & 0xFFFFu));
        wb1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.z >> 16));
        wb2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.w & 0xFFFFu));
        wb3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.w >> 16));

        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xq1 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k0 + 8));
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xq1);
            __nv_bfloat162 ha = __hfma2(x1[0], wb0, p[m]);
            __nv_bfloat162 hb = __hmul2(x1[1], wb1);
            ha = __hfma2(x1[2], wb2, ha);
            hb = __hfma2(x1[3], wb3, hb);
            float2 fa = __bfloat1622float2(ha);
            float2 fb = __bfloat1622float2(hb);
            acc[m] = fmaf(fa.x + fa.y + fb.x + fb.y, sc, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float val = acc[m];
        #pragma unroll
        for (int off = (LANES >> 1); off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, off);
        }
        if (lane == 0) {
            if (ACCUM) val += __bfloat162float(Y[(size_t)m * N + row]);
            Y[(size_t)m * N + row] = __float2bfloat16(val);
        }
    }
}

__device__ __forceinline__ uint32_t cvt_fp8x2_to_bf16x2_u32(uint16_t raw2) {
    __nv_bfloat162 b = cvt_fp8x2_to_bf16x2(raw2);
    return *reinterpret_cast<uint32_t*>(&b);
}


// H14: threads per CTA for the tensor-core GEMMs at decode batch sizes. 256 (8 warps, 128 rows) is the
// original shape. Smaller CTAs give more CTAs at small N. Per-output math is unchanged (bit-identical).
static int mma_threads(int B) {
    static int env = -1;
    if (env < 0) { const char* e = getenv("DSV4_MMA_THREADS"); env = e ? atoi(e) : 64;
        if (env != 64 && env != 128 && env != 256) env = 256; }
    return B <= 64 ? env : 256;
}

// R1: batch size at which the dense GEMM wrappers switch from the chunk kernels (row results do not depend on
// the chunk split) to the tensor-core kernels. Default 16 keeps the old behaviour. DSV4_MMA_MIN_B=64 keeps
// every decode verify width (up to 24 rows) on the chunk kernels so the verify row count cannot change tokens.
static int mma_min_b() {
    static int v = -1;
    if (v < 0) { const char* e = getenv("DSV4_MMA_MIN_B"); v = e ? atoi(e) : 16; if (v < 1) v = 16; }
    return v;
}

// R1f: number of 8-row batch tiles per CTA in the tensor-core GEMMs. The kernels used MT=4 (32 batch rows) for every
// B, so 6 verify rows (C=1) or 24 rows (C=4) padded to 32 and paid for the empty tiles in X loads, shared memory and
// MMAs. Each batch row is its own MMA column and keeps its own accumulators, so the per-row math and accumulate order
// do not depend on MT: the output is bit-identical. B > 32 (prefill) keeps MT=4. DSV4_MMA_MT_FIT=0 restores MT=4.
static int mma_mt(int B) {
    static int fit = -1;
    if (fit < 0) { const char* e = getenv("DSV4_MMA_MT_FIT"); fit = (e && e[0] == '0') ? 0 : 1; }
    if (!fit || B > 32) return 4;
    return (B + 7) / 8;
}
#define MMA_MT_SWITCH(MTV, ...) do { switch (MTV) { \
    case 1: { constexpr int MT_ = 1; __VA_ARGS__; } break; \
    case 2: { constexpr int MT_ = 2; __VA_ARGS__; } break; \
    case 3: { constexpr int MT_ = 3; __VA_ARGS__; } break; \
    default: { constexpr int MT_ = 4; __VA_ARGS__; } break; } } while (0)

// H15: software-pipelined main loop shared by fp8_b128_mma_kernel and grouped_wo_a_mma_kernel.
// Same per-output math and accumulate order as before (bit-identical). Changes: the weights and X rows for
// K-block kb+1 are loaded into registers before the MMAs of block kb, X shared memory is double buffered,
// and the trailing barrier of each K-block is gone (one barrier per K-block instead of two).
template <int MT>
__device__ __forceinline__ void fp8_mma_core(
    const __nv_bfloat16* __restrict__ Xb, size_t xs, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int K, int blk_row, int blk_m, int B, float (&acc)[MT][4], __nv_bfloat16 (*sm_x)[MT * 8][136]) {
    constexpr int XTOT = MT * 8 * 16;
    constexpr int XMAX = (XTOT + 63) / 64;   // blockDim >= 64
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int row0 = blk_row + wid * 16 + g, row1 = row0 + 8;
    int k_blocks = K >> 7;
    const uint8_t* s_row = S + (blk_row >> 7) * k_blocks;
    const uint8_t* w0_base = W + (size_t)row0 * K;
    const uint8_t* w1_base = W + (size_t)row1 * K;
    uint4 xr[XMAX];
    uint4 wc0[2], wc1[2], wn0[2], wn1[2];
    float scn;
    auto fetch = [&](int kb) {
        int k_base = kb << 7;
        #pragma unroll
        for (int i = 0; i < XMAX; ++i) {
            int idx = threadIdx.x + i * blockDim.x;
            if (idx < XTOT) {
                int xm = idx >> 4, xv = idx & 15, gm = blk_m + xm;
                xr[i] = (gm < B) ? __ldg(reinterpret_cast<const uint4*>(Xb + (size_t)gm * xs + k_base + (xv << 3)))
                                 : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            wn0[half] = __ldg(reinterpret_cast<const uint4*>(w0_base + k_base + half * 64 + t * 16));
            wn1[half] = __ldg(reinterpret_cast<const uint4*>(w1_base + k_base + half * 64 + t * 16));
        }
        scn = ue8m0_to_f32(__ldg(s_row + kb));
    };
    fetch(0);
    for (int kb = 0; kb < k_blocks; ++kb) {
        __nv_bfloat16 (*buf)[136] = sm_x[kb & 1];
        float sc = scn;
        #pragma unroll
        for (int half = 0; half < 2; ++half) { wc0[half] = wn0[half]; wc1[half] = wn1[half]; }
        #pragma unroll
        for (int i = 0; i < XMAX; ++i) {
            int idx = threadIdx.x + i * blockDim.x;
            if (idx < XTOT) *reinterpret_cast<uint4*>(&buf[idx >> 4][(idx & 15) << 3]) = xr[i];
        }
        if (kb + 1 < k_blocks) fetch(kb + 1);
        __syncthreads();

        float blk_c[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) blk_c[mt][0] = blk_c[mt][1] = blk_c[mt][2] = blk_c[mt][3] = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 w0_v = wc0[half];
            uint4 w1_v = wc1[half];
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int src_lane = (g << 2) | step;
                uint32_t w0_x = __shfl_sync(0xffffffff, w0_v.x, src_lane);
                uint32_t w0_y = __shfl_sync(0xffffffff, w0_v.y, src_lane);
                uint32_t w0_z = __shfl_sync(0xffffffff, w0_v.z, src_lane);
                uint32_t w0_w = __shfl_sync(0xffffffff, w0_v.w, src_lane);
                uint32_t w1_x = __shfl_sync(0xffffffff, w1_v.x, src_lane);
                uint32_t w1_y = __shfl_sync(0xffffffff, w1_v.y, src_lane);
                uint32_t w1_z = __shfl_sync(0xffffffff, w1_v.z, src_lane);
                uint32_t w1_w = __shfl_sync(0xffffffff, w1_v.w, src_lane);
                uint32_t r0_lo = (t < 2) ? w0_x : w0_y;
                uint32_t r0_hi = (t < 2) ? w0_z : w0_w;
                uint32_t r1_lo = (t < 2) ? w1_x : w1_y;
                uint32_t r1_hi = (t < 2) ? w1_z : w1_w;
                int shift = (t & 1) * 16;
                uint32_t a0 = cvt_fp8x2_to_bf16x2_u32((uint16_t)((r0_lo >> shift) & 0xFFFFu));
                uint32_t a1 = cvt_fp8x2_to_bf16x2_u32((uint16_t)((r1_lo >> shift) & 0xFFFFu));
                uint32_t a2 = cvt_fp8x2_to_bf16x2_u32((uint16_t)((r0_hi >> shift) & 0xFFFFu));
                uint32_t a3 = cvt_fp8x2_to_bf16x2_u32((uint16_t)((r1_hi >> shift) & 0xFFFFu));
                int k_sm = half * 64 + step * 16;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&buf[mt * 8 + g][k_sm + t * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&buf[mt * 8 + g][k_sm + 8 + t * 2]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(blk_c[mt][0]), "+f"(blk_c[mt][1]), "+f"(blk_c[mt][2]), "+f"(blk_c[mt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            acc[mt][0] = fmaf(blk_c[mt][0], sc, acc[mt][0]);
            acc[mt][1] = fmaf(blk_c[mt][1], sc, acc[mt][1]);
            acc[mt][2] = fmaf(blk_c[mt][2], sc, acc[mt][2]);
            acc[mt][3] = fmaf(blk_c[mt][3], sc, acc[mt][3]);
        }
    }
}
// SM_121a Tensor Core FP8 [128,128] GEMM (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
// Handles B >= 16 (prefill & large batches) at >150 TFLOPS with 100% coalesced 64B uint4 weight loads!
template <int MT, bool ACCUM>
__global__ void __launch_bounds__(256, 2) fp8_b128_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    __nv_bfloat16* __restrict__ Y,
    int B, int N, int K
) {
    int blk_row = blockIdx.x * (blockDim.x >> 1);
    int blk_m   = blockIdx.y * (MT * 8);
    int wid     = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int g       = lane >> 2;
    int t       = lane & 3;
    int row0    = blk_row + wid * 16 + g;
    int row1    = row0 + 8;
    if (blk_row + wid * 16 >= N) return;

    __shared__ __nv_bfloat16 sm_x[2][MT * 8][136];
    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    fp8_mma_core<MT>(X, (size_t)K, W, S, K, blk_row, blk_m, B, acc, sm_x);

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m0 = blk_m + mt * 8 + t * 2;
        int m1 = m0 + 1;
        if (m0 < B) {
            if (row0 < N) {
                float v = acc[mt][0] + (ACCUM ? __bfloat162float(Y[(size_t)m0 * N + row0]) : 0.0f);
                Y[(size_t)m0 * N + row0] = __float2bfloat16(v);
            }
            if (row1 < N) {
                float v = acc[mt][2] + (ACCUM ? __bfloat162float(Y[(size_t)m0 * N + row1]) : 0.0f);
                Y[(size_t)m0 * N + row1] = __float2bfloat16(v);
            }
        }
        if (m1 < B) {
            if (row0 < N) {
                float v = acc[mt][1] + (ACCUM ? __bfloat162float(Y[(size_t)m1 * N + row0]) : 0.0f);
                Y[(size_t)m1 * N + row0] = __float2bfloat16(v);
            }
            if (row1 < N) {
                float v = acc[mt][3] + (ACCUM ? __bfloat162float(Y[(size_t)m1 * N + row1]) : 0.0f);
                Y[(size_t)m1 * N + row1] = __float2bfloat16(v);
            }
        }
    }
}

// SM_121a Tensor Core BF16 GEMM -> FP32 output (for compressor & MoE gate when B >= 16!)
template <int MT, bool SQRT_SOFTPLUS = false>
__global__ void __launch_bounds__(256, 2) bf16_mma_f32out_kernel(
    const __nv_bfloat16* __restrict__ X, // [B, K] BF16
    const __nv_bfloat16* __restrict__ W, // [N, K] BF16
    float* __restrict__ Y,               // [B, N] F32
    int B, int N, int K
) {
    // H17: software pipelined. Weights and X for K-step kb+1 are loaded into registers before the MMAs
    // of step kb, X smem is double buffered, one barrier per step. Same accumulate order as before.
    int blk_row = blockIdx.x * (blockDim.x >> 1);
    int blk_m   = blockIdx.y * (MT * 8);
    int wid     = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int g       = lane >> 2;
    int t       = lane & 3;
    int row0    = blk_row + wid * 16 + g;
    int row1    = row0 + 8;
    if (blk_row + wid * 16 >= N) return;   // never true: grids are sized N/(thr/2)

    __shared__ __nv_bfloat16 sm_x[2][MT * 8][72]; // 64 K-elements per step, double buffered
    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    const __nv_bfloat16* w0_base = W + (size_t)row0 * K;
    const __nv_bfloat16* w1_base = W + (size_t)row1 * K;

    constexpr int XTOT = MT * 8 * 8;
    constexpr int XMAX = (XTOT + 63) / 64;   // blockDim >= 64
    uint4 xr[XMAX];
    uint32_t wn[16];
    auto fetch = [&](int k_base) {
        #pragma unroll
        for (int i = 0; i < XMAX; ++i) {
            int idx = threadIdx.x + i * blockDim.x;
            if (idx < XTOT) {
                int xm = idx >> 3, xv = idx & 7, gm = blk_m + xm;
                xr[i] = (gm < B) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)gm * K + k_base + (xv << 3)))
                                 : make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int ks = step * 16;
            wn[step * 4 + 0] = *reinterpret_cast<const uint32_t*>(w0_base + k_base + ks + t * 2);
            wn[step * 4 + 1] = *reinterpret_cast<const uint32_t*>(w1_base + k_base + ks + t * 2);
            wn[step * 4 + 2] = *reinterpret_cast<const uint32_t*>(w0_base + k_base + ks + 8 + t * 2);
            wn[step * 4 + 3] = *reinterpret_cast<const uint32_t*>(w1_base + k_base + ks + 8 + t * 2);
        }
    };
    fetch(0);
    int kb = 0;
    for (int k_base = 0; k_base < K; k_base += 64, ++kb) {
        __nv_bfloat16 (*buf)[72] = sm_x[kb & 1];
        uint32_t wc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) wc[i] = wn[i];
        #pragma unroll
        for (int i = 0; i < XMAX; ++i) {
            int idx = threadIdx.x + i * blockDim.x;
            if (idx < XTOT) *reinterpret_cast<uint4*>(&buf[idx >> 3][(idx & 7) << 3]) = xr[i];
        }
        if (k_base + 64 < K) fetch(k_base + 64);
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int ks = step * 16;
            uint32_t a0 = wc[step * 4 + 0], a1 = wc[step * 4 + 1], a2 = wc[step * 4 + 2], a3 = wc[step * 4 + 3];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&buf[mt * 8 + g][ks + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&buf[mt * 8 + g][ks + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m0 = blk_m + mt * 8 + t * 2;
        int m1 = m0 + 1;
        auto post = [](float v) -> float { return SQRT_SOFTPLUS ? sqrtf(fast_softplus(v)) : v; };
        if (m0 < B) {
            if (row0 < N) Y[(size_t)m0 * N + row0] = post(acc[mt][0]);
            if (row1 < N) Y[(size_t)m0 * N + row1] = post(acc[mt][2]);
        }
        if (m1 < B) {
            if (row0 < N) Y[(size_t)m1 * N + row0] = post(acc[mt][1]);
            if (row1 < N) Y[(size_t)m1 * N + row1] = post(acc[mt][3]);
        }
    }
}

template <bool ACCUM>
static void dispatch_fp8_b128(
    const void* d_x, const uint8_t* W, const uint8_t* S, __nv_bfloat16* Y,
    int B, int N, int K, cudaStream_t stream) {
    const __nv_bfloat16* X = (const __nv_bfloat16*)d_x;
    if (B >= mma_min_b() && (N % 128 == 0) && (K % 128 == 0)) {
        int thr = mma_threads(B);
        int mt = mma_mt(B);
        dim3 grid(N / (thr / 2), (B + mt * 8 - 1) / (mt * 8));
        MMA_MT_SWITCH(mt, (fp8_b128_mma_kernel<MT_, ACCUM><<<grid, thr, 0, stream>>>(X, W, S, Y, B, N, K)));
        return;
    }
    int threads = 128;
    int done = 0;
    if (K <= 1024) {
        int grid = (N + 7) / 8;
        while (done < B) {
            int rem = B - done;
            const __nv_bfloat16* xb = X + (size_t)done * K;
            __nv_bfloat16* yb = Y + (size_t)done * N;
            if (rem >= 6) { fp8_b128_bf16x2_kernel<6, 16, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 6; }
            else if (rem >= 5) { fp8_b128_bf16x2_kernel<5, 16, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 5; }
            else if (rem >= 4) { fp8_b128_bf16x2_kernel<4, 16, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 4; }
            else if (rem >= 2) { fp8_b128_bf16x2_kernel<2, 16, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 2; }
            else { fp8_b128_bf16x2_kernel<1, 16, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 1; }
        }
    } else {
        int grid = (N + 3) / 4;
        while (done < B) {
            int rem = B - done;
            const __nv_bfloat16* xb = X + (size_t)done * K;
            __nv_bfloat16* yb = Y + (size_t)done * N;
            if (rem >= 6) { fp8_b128_bf16x2_kernel<6, 32, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 6; }
            else if (rem >= 5) { fp8_b128_bf16x2_kernel<5, 32, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 5; }
            else if (rem >= 4) { fp8_b128_bf16x2_kernel<4, 32, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 4; }
            else if (rem >= 2) { fp8_b128_bf16x2_kernel<2, 32, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 2; }
            else { fp8_b128_bf16x2_kernel<1, 32, ACCUM><<<grid, threads, 0, stream>>>(xb, W, S, yb, N, K); done += 1; }
        }
    }
}

extern "C" void v4_fp8_b128_gemm(
    const void* d_x, const uint8_t* d_w, const uint8_t* d_s, void* d_y,
    int B, int N, int K, int accumulate, cudaStream_t stream) {
    if (accumulate) {
        dispatch_fp8_b128<true>(d_x, d_w, d_s, (__nv_bfloat16*)d_y, B, N, K, stream);
    } else {
        dispatch_fp8_b128<false>(d_x, d_w, d_s, (__nv_bfloat16*)d_y, B, N, K, stream);
    }
}

// ============================================================================
// 9. Native SM_121a BF16x2 __hfma2 Grouped wo_a FP8 [128,128]
// ============================================================================

template <int M_TOK>
__global__ void __launch_bounds__(128, 8) grouped_wo_a_bf16x2_kernel(
    const __nv_bfloat16* __restrict__ O, // [M_TOK, G * D_in] BF16
    const uint8_t* __restrict__ W,       // [G * R, D_in]
    const uint8_t* __restrict__ S,       // [(G * R)/128, D_in/128]
    __nv_bfloat16* __restrict__ Y,       // [M_TOK, G * R]
    int G, int R, int D_in
) {
    int total_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (total_row >= G * R) return;
    int g = total_row / R;

    int k_blocks = D_in >> 7;
    const uint8_t* s_row = S + (total_row >> 7) * k_blocks;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)total_row * D_in);

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    int total_vec = D_in >> 4;
    for (int v = lane; v < total_vec; v += 32) {
        uint4 wv = __ldg(w_row + v);
        int k0 = v << 4;
        float sc = ue8m0_to_f32(__ldg(s_row + (k0 >> 7)));

        __nv_bfloat162 wb0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.x & 0xFFFFu));
        __nv_bfloat162 wb1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.x >> 16));
        __nv_bfloat162 wb2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.y & 0xFFFFu));
        __nv_bfloat162 wb3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.y >> 16));

        __nv_bfloat162 p[M_TOK];
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 oq0 = __ldg(reinterpret_cast<const uint4*>(O + ((size_t)m * G + g) * D_in + k0));
            const __nv_bfloat162* o0 = reinterpret_cast<const __nv_bfloat162*>(&oq0);
            __nv_bfloat162 ha = __hmul2(o0[0], wb0);
            __nv_bfloat162 hb = __hmul2(o0[1], wb1);
            ha = __hfma2(o0[2], wb2, ha);
            hb = __hfma2(o0[3], wb3, hb);
            p[m] = __hadd2(ha, hb);
        }

        wb0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.z & 0xFFFFu));
        wb1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.z >> 16));
        wb2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.w & 0xFFFFu));
        wb3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.w >> 16));

        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 oq1 = __ldg(reinterpret_cast<const uint4*>(O + ((size_t)m * G + g) * D_in + k0 + 8));
            const __nv_bfloat162* o1 = reinterpret_cast<const __nv_bfloat162*>(&oq1);
            __nv_bfloat162 ha = __hfma2(o1[0], wb0, p[m]);
            __nv_bfloat162 hb = __hmul2(o1[1], wb1);
            ha = __hfma2(o1[2], wb2, ha);
            hb = __hfma2(o1[3], wb3, hb);
            float2 fa = __bfloat1622float2(ha);
            float2 fb = __bfloat1622float2(hb);
            acc[m] = fmaf(fa.x + fa.y + fb.x + fb.y, sc, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float val = warp_reduce_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * (G * R) + total_row] = __float2bfloat16(val);
    }
}

template <int MT>
__global__ void __launch_bounds__(256, 2) grouped_wo_a_mma_kernel(
    const __nv_bfloat16* __restrict__ O, // [B, G * D_in] BF16
    const uint8_t* __restrict__ W,       // [G * R, D_in]
    const uint8_t* __restrict__ S,       // [(G * R)/128, D_in/128]
    __nv_bfloat16* __restrict__ Y,       // [B, G * R]
    int B, int G, int R, int D_in
) {
    int N = G * R;
    int blk_row = blockIdx.x * (blockDim.x >> 1);
    int grp     = blk_row / R;
    int blk_m   = blockIdx.y * (MT * 8);
    int wid     = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int g       = lane >> 2;
    int t       = lane & 3;
    int row0    = blk_row + wid * 16 + g;
    int row1    = row0 + 8;
    if (blk_row + wid * 16 >= N) return;

    __shared__ __nv_bfloat16 sm_x[2][MT * 8][136];
    float acc[MT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    fp8_mma_core<MT>(O + (size_t)grp * D_in, (size_t)G * D_in, W, S, D_in, blk_row, blk_m, B, acc, sm_x);

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m0 = blk_m + mt * 8 + t * 2;
        int m1 = m0 + 1;
        if (m0 < B) {
            if (row0 < N) Y[(size_t)m0 * N + row0] = __float2bfloat16(acc[mt][0]);
            if (row1 < N) Y[(size_t)m0 * N + row1] = __float2bfloat16(acc[mt][2]);
        }
        if (m1 < B) {
            if (row0 < N) Y[(size_t)m1 * N + row0] = __float2bfloat16(acc[mt][1]);
            if (row1 < N) Y[(size_t)m1 * N + row1] = __float2bfloat16(acc[mt][3]);
        }
    }
}

extern "C" void v4_grouped_wo_a_fp8(
    const void* d_o, const uint8_t* d_w, const uint8_t* d_s, void* d_y,
    int B, int G, int R, int D_in, cudaStream_t stream) {
    const __nv_bfloat16* O = (const __nv_bfloat16*)d_o;
    __nv_bfloat16* Y = (__nv_bfloat16*)d_y;
    if (B >= mma_min_b() && (R % 128 == 0) && (D_in % 128 == 0)) {
        int thr = mma_threads(B);
        int mt = mma_mt(B);
        dim3 grid((G * R) / (thr / 2), (B + mt * 8 - 1) / (mt * 8));
        MMA_MT_SWITCH(mt, (grouped_wo_a_mma_kernel<MT_><<<grid, thr, 0, stream>>>(O, d_w, d_s, Y, B, G, R, D_in)));
        return;
    }
    int warps_per_blk = 4;
    int threads = warps_per_blk * 32;
    int grid = (G * R + warps_per_blk - 1) / warps_per_blk;
    int done = 0;
    while (done < B) {
        int rem = B - done;
        const __nv_bfloat16* ob = O + (size_t)done * G * D_in;
        __nv_bfloat16* yb = Y + (size_t)done * G * R;
        if (rem >= 6) { grouped_wo_a_bf16x2_kernel<6><<<grid, threads, 0, stream>>>(ob, d_w, d_s, yb, G, R, D_in); done += 6; }
        else if (rem >= 5) { grouped_wo_a_bf16x2_kernel<5><<<grid, threads, 0, stream>>>(ob, d_w, d_s, yb, G, R, D_in); done += 5; }
        else if (rem >= 4) { grouped_wo_a_bf16x2_kernel<4><<<grid, threads, 0, stream>>>(ob, d_w, d_s, yb, G, R, D_in); done += 4; }
        else if (rem >= 2) { grouped_wo_a_bf16x2_kernel<2><<<grid, threads, 0, stream>>>(ob, d_w, d_s, yb, G, R, D_in); done += 2; }
        else { grouped_wo_a_bf16x2_kernel<1><<<grid, threads, 0, stream>>>(ob, d_w, d_s, yb, G, R, D_in); done += 1; }
    }
}

// ============================================================================
// 10. Q per-head RMSNorm + Interleaved RoPE, and KV Norm + RoPE + Cache Store
// ============================================================================

__global__ void q_norm_rope_kernel(
    __nv_bfloat16* __restrict__ q, // [B, n_heads, head_dim]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_arr,
    int n_heads, int head_dim, int rope_dim, float eps
) {
    int b = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x; // 256 threads for head_dim=512 (2 elems/thread)
    __nv_bfloat16* qh = q + ((size_t)b * n_heads + h) * head_dim;

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(qh[d]);
        sq = fmaf(v, v, sq);
    }
    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);

    int nope = head_dim - rope_dim;
    for (int d = tid; d < nope; d += blockDim.x) {
        qh[d] = __float2bfloat16(__bfloat162float(qh[d]) * inv_rms);
    }

    int half = rope_dim >> 1;
    if (tid < half) {
        int pos = pos_arr[b];
        float c = cos_tab[(size_t)pos * half + tid];
        float s = sin_tab[(size_t)pos * half + tid];
        int idx0 = nope + tid * 2;
        float x0 = __bfloat162float(qh[idx0]) * inv_rms;
        float x1 = __bfloat162float(qh[idx0 + 1]) * inv_rms;
        qh[idx0]     = __float2bfloat16(x0 * c - x1 * s);
        qh[idx0 + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

extern "C" void v4_q_norm_rope(
    void* d_q, const float* d_cos, const float* d_sin, const int32_t* d_pos,
    int B, int n_heads, int head_dim, int rope_dim, float eps, cudaStream_t stream) {
    dim3 grid(n_heads, B);
    q_norm_rope_kernel<<<grid, 256, 0, stream>>>(
        (__nv_bfloat16*)d_q, d_cos, d_sin, d_pos, n_heads, head_dim, rope_dim, eps);
}

__global__ void kv_norm_rope_store_kernel(
    __nv_bfloat16* __restrict__ kv,        // [B, head_dim]
    const __nv_bfloat16* __restrict__ w,   // [head_dim]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_arr,
    __nv_bfloat16* __restrict__ kv_cache,  // [max_seqs, kv_stride_slots, head_dim] or NULL
    const int32_t* __restrict__ seq_ids,
    int head_dim, int rope_dim, int win_size, int kv_stride_slots, float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    __nv_bfloat16* x = kv + (size_t)b * head_dim;

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(x[d]);
        sq = fmaf(v, v, sq);
    }
    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);

    int pos = pos_arr[b];
    __nv_bfloat16* dst = nullptr;
    if (kv_cache != nullptr) {
        int sid = seq_ids[b];
        dst = kv_cache + ((size_t)sid * kv_stride_slots + (pos % win_size)) * head_dim;
    }

    int nope = head_dim - rope_dim;
    for (int d = tid; d < nope; d += blockDim.x) {
        __nv_bfloat16 v = __float2bfloat16(__bfloat162float(x[d]) * inv_rms * __bfloat162float(w[d]));
        x[d] = v;
        if (dst) dst[d] = v;
    }

    int half = rope_dim >> 1;
    if (tid < half) {
        float c = cos_tab[(size_t)pos * half + tid];
        float s = sin_tab[(size_t)pos * half + tid];
        int idx0 = nope + tid * 2;
        float x0 = __bfloat162float(x[idx0]) * inv_rms * __bfloat162float(w[idx0]);
        float x1 = __bfloat162float(x[idx0 + 1]) * inv_rms * __bfloat162float(w[idx0 + 1]);
        __nv_bfloat16 y0 = __float2bfloat16(x0 * c - x1 * s);
        __nv_bfloat16 y1 = __float2bfloat16(x0 * s + x1 * c);
        x[idx0] = y0; x[idx0 + 1] = y1;
        if (dst) { dst[idx0] = y0; dst[idx0 + 1] = y1; }
    }
}

extern "C" void v4_kv_norm_rope_store(
    void* d_kv, const void* kv_norm_w,
    const float* d_cos, const float* d_sin, const int32_t* d_pos,
    void* d_kv_cache, const int32_t* d_seq_ids,
    int B, int head_dim, int rope_dim, int win_size, int kv_stride_slots, float eps,
    cudaStream_t stream) {
    kv_norm_rope_store_kernel<<<B, 256, 0, stream>>>(
        (__nv_bfloat16*)d_kv, (const __nv_bfloat16*)kv_norm_w,
        d_cos, d_sin, d_pos, (__nv_bfloat16*)d_kv_cache, d_seq_ids,
        head_dim, rope_dim, win_size, kv_stride_slots, eps);
}

// ============================================================================
// 11. Incremental KV Compressor (exact to 0731_model.py:Compressor)
// ============================================================================

static float* g_comp_tmp_kv = nullptr;
static float* g_comp_tmp_sc = nullptr;

static void ensure_comp_tmp() {
    if (!g_comp_tmp_kv) {
        cudaMalloc(&g_comp_tmp_kv, 4096 * 1024 * sizeof(float));
        cudaMalloc(&g_comp_tmp_sc, 4096 * 1024 * sizeof(float));
    }
}

template <int M_TOK>
__global__ void compressor_proj_batched_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M_TOK, dim]
    const __nv_bfloat16* __restrict__ comp_wkv,   // [cdim, dim]
    const __nv_bfloat16* __restrict__ comp_wgate, // [cdim, dim]
    float* __restrict__ kv_out,                   // [M_TOK, cdim]
    float* __restrict__ sc_out,                   // [M_TOK, cdim]
    int dim, int cdim
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= cdim) return;

    const __nv_bfloat16* wkv = comp_wkv + (size_t)row * dim;
    const __nv_bfloat16* wg  = comp_wgate + (size_t)row * dim;
    float akv[M_TOK], ag[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) { akv[m] = 0.0f; ag[m] = 0.0f; }

    for (int k = lane * 8; k < dim; k += 32 * 8) {
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(wkv + k));
        uint4 gv = __ldg(reinterpret_cast<const uint4*>(wg + k));
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * dim + k));
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __nv_bfloat162 hk0 = __hmul2(xb[0], kb[0]);
            __nv_bfloat162 hk1 = __hmul2(xb[1], kb[1]);
            hk0 = __hfma2(xb[2], kb[2], hk0);
            hk1 = __hfma2(xb[3], kb[3], hk1);
            float2 fk0 = __bfloat1622float2(hk0);
            float2 fk1 = __bfloat1622float2(hk1);
            akv[m] += fk0.x + fk0.y + fk1.x + fk1.y;

            __nv_bfloat162 hg0 = __hmul2(xb[0], gb[0]);
            __nv_bfloat162 hg1 = __hmul2(xb[1], gb[1]);
            hg0 = __hfma2(xb[2], gb[2], hg0);
            hg1 = __hfma2(xb[3], gb[3], hg1);
            float2 fg0 = __bfloat1622float2(hg0);
            float2 fg1 = __bfloat1622float2(hg1);
            ag[m] += fg0.x + fg0.y + fg1.x + fg1.y;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float vk = warp_reduce_sum(akv[m]);
        float vg = warp_reduce_sum(ag[m]);
        if (lane == 0) {
            kv_out[(size_t)m * cdim + row] = vk;
            sc_out[(size_t)m * cdim + row] = vg;
        }
    }
}

// ---------------------------------------------------------------------------
// Lightning Indexer helpers (DeepSeek-V4 reference: inference/model.py Indexer)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16(x)); }

// Round to the nearest FP4 E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6), ties to even mantissa.
__device__ __forceinline__ float fp4_e2m1_rne(float v) {
    float a = fabsf(v);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return copysignf(r, v);
}

// In-place: Walsh-Hadamard (natural order, scale n^-0.5) over rv[0..127] in shared memory, bf16 rounding,
// then block-32 FP4 quant/dequant simulation with a power-of-two scale (reference fp4_act_quant inplace).
// All threads of the block must call it; needs blockDim.x >= 128. Threads tid < 128 get their value back.
__device__ float idx_rotate_fp4_128(float* rv) {
    int tid = threadIdx.x;
    #pragma unroll
    for (int h = 1; h < 128; h <<= 1) {
        if (tid < 64) {
            int i = (tid / h) * (2 * h) + (tid % h);
            float a = rv[i], b = rv[i + h];
            rv[i] = a + b;
            rv[i + h] = a - b;
        }
        __syncthreads();
    }
    float v = 0.0f;
    if (tid < 128) {
        v = bf16_round(rv[tid] * 0.08838834764831845f); // 128^-0.5
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
        amax = fmaxf(amax, 6.0f * 1.1754943508222875e-38f);
        float t = amax * (1.0f / 6.0f);
        uint32_t bits = __float_as_uint(t);
        int e = (int)((bits >> 23) & 0xFF) - 127 + (((bits & 0x7FFFFF) != 0) ? 1 : 0);
        float s = __uint_as_float((uint32_t)(e + 127) << 23);
        float inv_s = __uint_as_float((uint32_t)(127 - e) << 23); // exact 2^-e (avoids fast-math division)
        float q = fminf(fmaxf(v * inv_s, -6.0f), 6.0f);
        v = bf16_round(fp4_e2m1_rne(q) * s);
    }
    __syncthreads();
    return v;
}

// Shared compressed-slot write: RMSNorm(weight) + RoPE on the last rope_dim dims (+ for the indexer
// compressor: bf16 rounding at each step, Hadamard rotation and FP4 simulation, as in the reference).
// pooled[] holds the bf16-rounded pooled vector. All threads of the block must call it.
__device__ void comp_finalize_write(
    const float* pooled, float inv_rms, const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, int rope_pos,
    __nv_bfloat16* cache_slot, int head_dim, int rope_dim, int rotate) {
    int tid = threadIdx.x;
    int nope = head_dim - rope_dim;
    int half = rope_dim >> 1;
    if (!rotate) {
        if (tid < nope) {
            cache_slot[tid] = __float2bfloat16(pooled[tid] * inv_rms * __bfloat162float(norm_w[tid]));
        }
        if (tid < half) {
            float c = cos_tab[(size_t)rope_pos * half + tid];
            float s = sin_tab[(size_t)rope_pos * half + tid];
            int idx0 = nope + tid * 2;
            float x0 = pooled[idx0] * inv_rms * __bfloat162float(norm_w[idx0]);
            float x1 = pooled[idx0 + 1] * inv_rms * __bfloat162float(norm_w[idx0 + 1]);
            cache_slot[idx0]     = __float2bfloat16(x0 * c - x1 * s);
            cache_slot[idx0 + 1] = __float2bfloat16(x0 * s + x1 * c);
        }
        return;
    }
    __shared__ float rv[128];
    if (tid < head_dim) rv[tid] = bf16_round(pooled[tid] * inv_rms * __bfloat162float(norm_w[tid]));
    __syncthreads();
    if (tid < half) {
        float c = cos_tab[(size_t)rope_pos * half + tid];
        float s = sin_tab[(size_t)rope_pos * half + tid];
        int idx0 = nope + tid * 2;
        float x0 = rv[idx0], x1 = rv[idx0 + 1];
        rv[idx0]     = bf16_round(x0 * c - x1 * s);
        rv[idx0 + 1] = bf16_round(x0 * s + x1 * c);
    }
    __syncthreads();
    float v = idx_rotate_fp4_128(rv);
    if (tid < head_dim) cache_slot[tid] = __float2bfloat16(v);
}

// Split-K variant for narrow compressors (indexer: cdim = 256). One block (4 warps) per output row;
// each warp covers a quarter of K, then a fixed-order sum. 4x the warps of compressor_proj_batched_kernel.
template <int M_TOK>
__global__ void __launch_bounds__(128) compressor_proj_splitk_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ comp_wkv,
    const __nv_bfloat16* __restrict__ comp_wgate, float* __restrict__ kv_out, float* __restrict__ sc_out,
    int dim, int cdim) {
    int row = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int kq = dim >> 2;
    const __nv_bfloat16* wkv = comp_wkv + (size_t)row * dim;
    const __nv_bfloat16* wg  = comp_wgate + (size_t)row * dim;
    float akv[M_TOK], ag[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) { akv[m] = 0.0f; ag[m] = 0.0f; }
    for (int k = wid * kq + lane * 8; k < (wid + 1) * kq; k += 256) {
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(wkv + k));
        uint4 gv = __ldg(reinterpret_cast<const uint4*>(wg + k));
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * dim + k));
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 xf = __bfloat1622float2(xb[i]);
                float2 kf = __bfloat1622float2(kb[i]);
                float2 gf = __bfloat1622float2(gb[i]);
                akv[m] = fmaf(xf.x, kf.x, fmaf(xf.y, kf.y, akv[m]));
                ag[m]  = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, ag[m]));
            }
        }
    }
    __shared__ float red[4][M_TOK][2];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float vk = warp_reduce_sum(akv[m]);
        float vg = warp_reduce_sum(ag[m]);
        if (lane == 0) { red[wid][m][0] = vk; red[wid][m][1] = vg; }
    }
    __syncthreads();
    if (threadIdx.x < M_TOK) {
        int m = threadIdx.x;
        kv_out[(size_t)m * cdim + row] = (red[0][m][0] + red[1][m][0]) + (red[2][m][0] + red[3][m][0]);
        sc_out[(size_t)m * cdim + row] = (red[0][m][1] + red[1][m][1]) + (red[2][m][1] + red[3][m][1]);
    }
}

// 100% GPU-driven compressor scatter + conditional finalize (ZERO host branching -> fully CUDA-graph capturable!)
// If d_keep_idx != nullptr, reads source slot d_keep_idx[b] instead of b (for exact speculative rollback replay).
__global__ void compressor_commit_gpu_kernel(
    const float* __restrict__ kv_tmp,        // [src_B, cdim]
    const float* __restrict__ sc_tmp,        // [src_B, cdim]
    const int32_t* __restrict__ d_keep_idx,  // [B] or nullptr
    const float* __restrict__ comp_ape,      // [ratio, cdim]
    const __nv_bfloat16* __restrict__ norm_w,// [head_dim]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ d_kv_state,          // [max_seqs, n_win, cdim]
    float* __restrict__ d_score_state,       // [max_seqs, n_win, cdim]
    __nv_bfloat16* __restrict__ d_kv_cache,  // [max_seqs, kv_stride_slots, head_dim]
    const int32_t* __restrict__ d_pos,       // [B]
    const int32_t* __restrict__ d_seq_ids,   // [B]
    int B, int head_dim, int rope_dim, int ratio, int overlap,
    int win_ring, int kv_stride_slots, float eps, int rotate
) {
    int tid = threadIdx.x; // 512 threads = head_dim
    int coff = overlap ? 2 : 1;
    int cdim = coff * head_dim;
    int n_win = coff * ratio;
    __shared__ float pooled[512];

    for (int b = 0; b < B; ++b) {
        int src_b = d_keep_idx ? d_keep_idx[b] : b;
        int pos = d_pos[b];
        int sid = d_seq_ids[b];
        int ape_row = pos % ratio;
        int state_slot = (overlap ? ratio : 0) + ape_row;
        size_t seq_state_off = (size_t)sid * n_win * cdim;
        float* kv_state = d_kv_state + seq_state_off;
        float* sc_state = d_score_state + seq_state_off;
        float* kv_slot = kv_state + (size_t)state_slot * cdim;
        float* sc_slot = sc_state + (size_t)state_slot * cdim;

        for (int i = tid; i < cdim; i += blockDim.x) {
            kv_slot[i] = kv_tmp[(size_t)src_b * cdim + i];
            sc_slot[i] = sc_tmp[(size_t)src_b * cdim + i] + comp_ape[(size_t)ape_row * cdim + i];
        }
        __syncthreads();

        if ((pos + 1) % ratio == 0) {
            int comp_idx = pos / ratio;
            int rope_pos = pos + 1 - ratio;
            __nv_bfloat16* cache_slot = d_kv_cache + ((size_t)sid * kv_stride_slots + win_ring + comp_idx) * head_dim;

            if (tid < head_dim) {
                float smax = -FLT_MAX;
                for (int t = 0; t < n_win; ++t) {
                    int col = (overlap && t >= ratio) ? (head_dim + tid) : tid;
                    smax = fmaxf(smax, sc_state[(size_t)t * cdim + col]);
                }
                float ssum = 0.0f;
                float acc = 0.0f;
                for (int t = 0; t < n_win; ++t) {
                    int col = (overlap && t >= ratio) ? (head_dim + tid) : tid;
                    float sc = sc_state[(size_t)t * cdim + col];
                    float w = (sc > -1e30f) ? expf(sc - smax) : 0.0f;
                    ssum += w;
                    acc = fmaf(w, kv_state[(size_t)t * cdim + col], acc);
                }
                float val = (ssum > 0.0f) ? (acc / ssum) : 0.0f;
                pooled[tid] = __bfloat162float(__float2bfloat16(val));
            }
            __syncthreads();

            float sq = (tid < head_dim) ? (pooled[tid] * pooled[tid]) : 0.0f;
            float total_sq = block_reduce_sum(sq);
            float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);

            comp_finalize_write(pooled, inv_rms, norm_w, cos_tab, sin_tab, rope_pos, cache_slot, head_dim, rope_dim, rotate);
            __syncthreads();

            if (overlap) {
                int total_shift = ratio * cdim;
                for (int i = tid; i < total_shift; i += blockDim.x) {
                    kv_state[i] = kv_state[total_shift + i];
                    sc_state[i] = sc_state[total_shift + i];
                }
                __syncthreads();
            }
        }
    }
}

// Parallel prefill compressor commit: processes all full windows (B / ratio) concurrently across 48 SMs!
// Bit-exact with sequential compressor_commit_gpu_kernel when d_pos[0] % ratio == 0 and contiguous single-seq!
__global__ void compressor_commit_prefill_parallel_kernel(
    const float* __restrict__ kv_tmp,        // [B, cdim]
    const float* __restrict__ sc_tmp,        // [B, cdim]
    const float* __restrict__ comp_ape,      // [ratio, cdim]
    const __nv_bfloat16* __restrict__ norm_w,// [head_dim]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const float* __restrict__ d_kv_state,    // [max_seqs, n_win, cdim] (read-only for w==0 overlap!)
    const float* __restrict__ d_score_state,
    __nv_bfloat16* __restrict__ d_kv_cache,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_seq_ids,
    int n_full, int head_dim, int rope_dim, int ratio, int overlap,
    int win_ring, int kv_stride_slots, float eps, int rotate
) {
    int w = blockIdx.x;
    if (w >= n_full) return;
    int tid = threadIdx.x; // 0..511
    int coff = overlap ? 2 : 1;
    int cdim = coff * head_dim;
    int n_win = coff * ratio;
    int p0 = d_pos[0];
    int sid = d_seq_ids[0];
    int pos_end = p0 + (w + 1) * ratio - 1;
    int comp_idx = pos_end / ratio;
    int rope_pos = pos_end + 1 - ratio;
    __nv_bfloat16* cache_slot = d_kv_cache + ((size_t)sid * kv_stride_slots + win_ring + comp_idx) * head_dim;
    size_t seq_state_off = (size_t)sid * n_win * cdim;

    __shared__ float pooled[512];
    if (tid < head_dim) {
        float smax = -FLT_MAX;
        if (overlap) {
            // First half (t = 0..ratio-1, col = tid)
            for (int t = 0; t < ratio; ++t) {
                float sc = (w == 0)
                    ? d_score_state[seq_state_off + (size_t)t * cdim + tid]
                    : (sc_tmp[(size_t)((w - 1) * ratio + t) * cdim + tid] + comp_ape[(size_t)t * cdim + tid]);
                smax = fmaxf(smax, sc);
            }
            // Second half (t = 0..ratio-1, col = head_dim + tid)
            for (int t = 0; t < ratio; ++t) {
                float sc = sc_tmp[(size_t)(w * ratio + t) * cdim + head_dim + tid] + comp_ape[(size_t)t * cdim + head_dim + tid];
                smax = fmaxf(smax, sc);
            }
            float ssum = 0.0f, acc = 0.0f;
            for (int t = 0; t < ratio; ++t) {
                float sc = (w == 0)
                    ? d_score_state[seq_state_off + (size_t)t * cdim + tid]
                    : (sc_tmp[(size_t)((w - 1) * ratio + t) * cdim + tid] + comp_ape[(size_t)t * cdim + tid]);
                float kv = (w == 0)
                    ? d_kv_state[seq_state_off + (size_t)t * cdim + tid]
                    : kv_tmp[(size_t)((w - 1) * ratio + t) * cdim + tid];
                float wt = (sc > -1e30f) ? expf(sc - smax) : 0.0f;
                ssum += wt;
                acc = fmaf(wt, kv, acc);
            }
            for (int t = 0; t < ratio; ++t) {
                float sc = sc_tmp[(size_t)(w * ratio + t) * cdim + head_dim + tid] + comp_ape[(size_t)t * cdim + head_dim + tid];
                float kv = kv_tmp[(size_t)(w * ratio + t) * cdim + head_dim + tid];
                float wt = (sc > -1e30f) ? expf(sc - smax) : 0.0f;
                ssum += wt;
                acc = fmaf(wt, kv, acc);
            }
            float val = (ssum > 0.0f) ? (acc / ssum) : 0.0f;
            pooled[tid] = __bfloat162float(__float2bfloat16(val));
        } else {
            for (int t = 0; t < ratio; ++t) {
                float sc = sc_tmp[(size_t)(w * ratio + t) * cdim + tid] + comp_ape[(size_t)t * cdim + tid];
                smax = fmaxf(smax, sc);
            }
            float ssum = 0.0f, acc = 0.0f;
            for (int t = 0; t < ratio; ++t) {
                float sc = sc_tmp[(size_t)(w * ratio + t) * cdim + tid] + comp_ape[(size_t)t * cdim + tid];
                float kv = kv_tmp[(size_t)(w * ratio + t) * cdim + tid];
                float wt = (sc > -1e30f) ? expf(sc - smax) : 0.0f;
                ssum += wt;
                acc = fmaf(wt, kv, acc);
            }
            float val = (ssum > 0.0f) ? (acc / ssum) : 0.0f;
            pooled[tid] = __bfloat162float(__float2bfloat16(val));
        }
    }
    __syncthreads();

    float sq = (tid < head_dim) ? (pooled[tid] * pooled[tid]) : 0.0f;
    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);

    comp_finalize_write(pooled, inv_rms, norm_w, cos_tab, sin_tab, rope_pos, cache_slot, head_dim, rope_dim, rotate);
}

// Epilogue after parallel prefill windows: updates overlap state from last full window + commits any tail tokens!
__global__ void compressor_commit_prefill_epilogue_kernel(
    const float* __restrict__ kv_tmp,
    const float* __restrict__ sc_tmp,
    const float* __restrict__ comp_ape,
    float* __restrict__ d_kv_state,
    float* __restrict__ d_score_state,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_seq_ids,
    int n_full, int rem_tail, int head_dim, int ratio, int overlap
) {
    int tid = threadIdx.x;
    int coff = overlap ? 2 : 1;
    int cdim = coff * head_dim;
    int n_win = coff * ratio;
    int sid = d_seq_ids[0];
    size_t seq_state_off = (size_t)sid * n_win * cdim;
    float* kv_state = d_kv_state + seq_state_off;
    float* sc_state = d_score_state + seq_state_off;

    // 1. Copy last full window into overlap prefix [0..ratio-1]
    if (overlap && n_full > 0) {
        int base_tok = (n_full - 1) * ratio;
        for (int t = 0; t < ratio; ++t) {
            for (int i = tid; i < cdim; i += blockDim.x) {
                kv_state[(size_t)t * cdim + i] = kv_tmp[(size_t)(base_tok + t) * cdim + i];
                sc_state[(size_t)t * cdim + i] = sc_tmp[(size_t)(base_tok + t) * cdim + i] + comp_ape[(size_t)t * cdim + i];
            }
        }
    }
    // 2. Copy remaining tail tokens [n_full*ratio .. n_full*ratio + rem_tail - 1] (never triggers a boundary!)
    int tail_base = n_full * ratio;
    for (int t = 0; t < rem_tail; ++t) {
        int pos = d_pos[tail_base + t];
        int ape_row = pos % ratio;
        int state_slot = (overlap ? ratio : 0) + ape_row;
        for (int i = tid; i < cdim; i += blockDim.x) {
            kv_state[(size_t)state_slot * cdim + i] = kv_tmp[(size_t)(tail_base + t) * cdim + i];
            sc_state[(size_t)state_slot * cdim + i] = sc_tmp[(size_t)(tail_base + t) * cdim + i] + comp_ape[(size_t)ape_row * cdim + i];
        }
    }
}

extern "C" void v4_compressor_step(
    const void* d_x,
    const void* comp_wkv, const void* comp_wgate, const float* comp_ape, const void* comp_norm_w,
    const float* d_cos, const float* d_sin,
    float* d_kv_state, float* d_score_state, void* d_kv_cache,
    const int32_t* d_pos, const int32_t* d_seq_ids,
    float* d_save_kv, float* d_save_sc,
    int B, int dim, int head_dim, int rope_dim, int ratio, int overlap,
    int win_ring, int kv_stride_slots, float eps, int rotate, cudaStream_t stream) {
    int coff = overlap ? 2 : 1;
    int cdim = coff * head_dim;
    int warps_per_blk = 4;
    int grid = (cdim + warps_per_blk - 1) / warps_per_blk;

    ensure_comp_tmp();
    float* dst_kv = d_save_kv ? d_save_kv : g_comp_tmp_kv;
    float* dst_sc = d_save_sc ? d_save_sc : g_comp_tmp_sc;
    if (cdim <= 256 && B <= 32 && (dim % 1024 == 0)) {
        // Narrow (indexer, cdim 256) compressor only; main compressors keep their kernels (bit-identical output) at decode/verify sizes: split-K keeps enough warps in flight.
        int done = 0;
        while (done < B) {
            int rem = B - done;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)d_x + (size_t)done * dim;
            float* kvo = dst_kv + (size_t)done * cdim;
            float* sco = dst_sc + (size_t)done * cdim;
            const __nv_bfloat16* wk = (const __nv_bfloat16*)comp_wkv;
            const __nv_bfloat16* wgt = (const __nv_bfloat16*)comp_wgate;
            if (rem >= 8)      { compressor_proj_splitk_kernel<8><<<cdim, 128, 0, stream>>>(xb, wk, wgt, kvo, sco, dim, cdim); done += 8; }
            else if (rem >= 6) { compressor_proj_splitk_kernel<6><<<cdim, 128, 0, stream>>>(xb, wk, wgt, kvo, sco, dim, cdim); done += 6; }
            else if (rem >= 4) { compressor_proj_splitk_kernel<4><<<cdim, 128, 0, stream>>>(xb, wk, wgt, kvo, sco, dim, cdim); done += 4; }
            else if (rem >= 2) { compressor_proj_splitk_kernel<2><<<cdim, 128, 0, stream>>>(xb, wk, wgt, kvo, sco, dim, cdim); done += 2; }
            else               { compressor_proj_splitk_kernel<1><<<cdim, 128, 0, stream>>>(xb, wk, wgt, kvo, sco, dim, cdim); done += 1; }
        }
    } else if (B >= mma_min_b() && (cdim % 128 == 0) && (dim % 128 == 0)) {
        int thr = mma_threads(B);
        int mt = mma_mt(B);
        dim3 g_mma(cdim / (thr / 2), (B + mt * 8 - 1) / (mt * 8));
        MMA_MT_SWITCH(mt, (bf16_mma_f32out_kernel<MT_><<<g_mma, thr, 0, stream>>>((const __nv_bfloat16*)d_x, (const __nv_bfloat16*)comp_wkv, dst_kv, B, cdim, dim)));
        MMA_MT_SWITCH(mt, (bf16_mma_f32out_kernel<MT_><<<g_mma, thr, 0, stream>>>((const __nv_bfloat16*)d_x, (const __nv_bfloat16*)comp_wgate, dst_sc, B, cdim, dim)));
    } else {
    int done = 0;
    while (done < B) {
        int rem = B - done;
        const __nv_bfloat16* xb = (const __nv_bfloat16*)d_x + (size_t)done * dim;
        float* kvo = dst_kv + (size_t)done * cdim;
        float* sco = dst_sc + (size_t)done * cdim;
        if (rem >= 12) {
            compressor_proj_batched_kernel<12><<<grid, warps_per_blk * 32, 0, stream>>>(xb, (const __nv_bfloat16*)comp_wkv, (const __nv_bfloat16*)comp_wgate, kvo, sco, dim, cdim);
            done += 12;
        } else if (rem >= 6) {
            compressor_proj_batched_kernel<6><<<grid, warps_per_blk * 32, 0, stream>>>(xb, (const __nv_bfloat16*)comp_wkv, (const __nv_bfloat16*)comp_wgate, kvo, sco, dim, cdim);
            done += 6;
        } else if (rem >= 5) {
            compressor_proj_batched_kernel<5><<<grid, warps_per_blk * 32, 0, stream>>>(xb, (const __nv_bfloat16*)comp_wkv, (const __nv_bfloat16*)comp_wgate, kvo, sco, dim, cdim);
            done += 5;
        } else if (rem >= 4) {
            compressor_proj_batched_kernel<4><<<grid, warps_per_blk * 32, 0, stream>>>(xb, (const __nv_bfloat16*)comp_wkv, (const __nv_bfloat16*)comp_wgate, kvo, sco, dim, cdim);
            done += 4;
        } else if (rem >= 2) {
            compressor_proj_batched_kernel<2><<<grid, warps_per_blk * 32, 0, stream>>>(xb, (const __nv_bfloat16*)comp_wkv, (const __nv_bfloat16*)comp_wgate, kvo, sco, dim, cdim);
            done += 2;
        } else {
            compressor_proj_batched_kernel<1><<<grid, warps_per_blk * 32, 0, stream>>>(xb, (const __nv_bfloat16*)comp_wkv, (const __nv_bfloat16*)comp_wgate, kvo, sco, dim, cdim);
            done += 1;
        }
    }
    }

    if (B >= 64 && d_save_kv == nullptr && B >= ratio) {
        int n_full = B / ratio;
        int rem_tail = B - n_full * ratio;
        compressor_commit_prefill_parallel_kernel<<<n_full, 512, 0, stream>>>(
            dst_kv, dst_sc, comp_ape, (const __nv_bfloat16*)comp_norm_w,
            d_cos, d_sin, d_kv_state, d_score_state, (__nv_bfloat16*)d_kv_cache,
            d_pos, d_seq_ids, n_full, head_dim, rope_dim, ratio, overlap,
            win_ring, kv_stride_slots, eps, rotate);
        compressor_commit_prefill_epilogue_kernel<<<1, 512, 0, stream>>>(
            dst_kv, dst_sc, comp_ape, d_kv_state, d_score_state,
            d_pos, d_seq_ids, n_full, rem_tail, head_dim, ratio, overlap);
    } else {
        compressor_commit_gpu_kernel<<<1, 512, 0, stream>>>(
            dst_kv, dst_sc, nullptr, comp_ape, (const __nv_bfloat16*)comp_norm_w,
            d_cos, d_sin, d_kv_state, d_score_state, (__nv_bfloat16*)d_kv_cache,
            d_pos, d_seq_ids, B, head_dim, rope_dim, ratio, overlap,
            win_ring, kv_stride_slots, eps, rotate);
    }
}

extern "C" void v4_compressor_replay_subset(
    const float* d_saved_kv, const float* d_saved_sc, const int32_t* d_keep_idx,
    const float* comp_ape, const void* comp_norm_w,
    const float* d_cos, const float* d_sin,
    float* d_kv_state, float* d_score_state, void* d_kv_cache,
    const int32_t* d_pos, const int32_t* d_seq_ids,
    int n_keep, int head_dim, int rope_dim, int ratio, int overlap,
    int win_ring, int kv_stride_slots, float eps, int rotate, cudaStream_t stream) {
    if (n_keep <= 0) return;
    compressor_commit_gpu_kernel<<<1, 512, 0, stream>>>(
        d_saved_kv, d_saved_sc, d_keep_idx, comp_ape, (const __nv_bfloat16*)comp_norm_w,
        d_cos, d_sin, d_kv_state, d_score_state, (__nv_bfloat16*)d_kv_cache,
        d_pos, d_seq_ids, n_keep, head_dim, rope_dim, ratio, overlap,
        win_ring, kv_stride_slots, eps, rotate);
}

// ============================================================================
// 11b. Lightning Indexer (ratio-4 layers): top-k compressed-slot selection
//      score[t] = sum_h w_h * relu(q_h . k_t), q/k Hadamard-rotated + FP4-simulated (reference Indexer)
// ============================================================================

// One block (128 threads) per (token, head): RoPE on the last rope_dim dims, then Hadamard + FP4 sim.
__global__ void indexer_q_prep_kernel(
    __nv_bfloat16* __restrict__ q,              // [B, n_heads, 128] in/out
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_arr, int n_heads, int rope_dim) {
    int b = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    __shared__ float rv[128];
    __nv_bfloat16* qh = q + ((size_t)b * n_heads + h) * 128;
    rv[tid] = __bfloat162float(qh[tid]);
    __syncthreads();
    int nope = 128 - rope_dim, half = rope_dim >> 1;
    int pos = pos_arr[b];
    if (tid < half) {
        float c = cos_tab[(size_t)pos * half + tid];
        float s = sin_tab[(size_t)pos * half + tid];
        int i0 = nope + tid * 2;
        float x0 = rv[i0], x1 = rv[i0 + 1];
        rv[i0]     = bf16_round(x0 * c - x1 * s);
        rv[i0 + 1] = bf16_round(x0 * s + x1 * c);
    }
    __syncthreads();
    float v = idx_rotate_fp4_128(rv);
    qh[tid] = __float2bfloat16(v);
}

// Head weights: w[b, h] = bf16(x[b] . Wp[h]) * scale. One warp per (token, head); 8 warps per block.
__global__ void indexer_weights_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wp,
    float* __restrict__ w_out, int B, int n_heads, int dim, float scale) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int h = blockIdx.x * 8 + warp;
    int b = blockIdx.y;
    if (h >= n_heads) return;
    const __nv_bfloat16* xr = x + (size_t)b * dim;
    const __nv_bfloat16* wr = wp + (size_t)h * dim;
    float acc = 0.0f;
    for (int k = lane * 8; k < dim; k += 256) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(xr + k));
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf = __bfloat1622float2(xb[i]);
            float2 wf = __bfloat1622float2(wb[i]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) w_out[(size_t)b * n_heads + h] = bf16_round(acc) * scale;
}

// Scores: grid (ceil(max_slots/256), rows). 4 warps, warp w owns heads [16w, 16w+16) of one token.
// Tensor-core m16n8k16: A = q (16 heads x 128), B = k tile (64 slots x 128). Requires n_heads == 64.
#define IDX_TILE 256
__global__ void __launch_bounds__(128) indexer_score_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [B, 64, 128]
    const float* __restrict__ Wt,               // [B, 64]
    const __nv_bfloat16* __restrict__ idx_cache,// [max_seqs, idx_stride, 128]
    const int32_t* __restrict__ pos_arr, const int32_t* __restrict__ seq_ids,
    float* __restrict__ scores,                 // [rows, score_stride] (row-relative)
    int row0, int ratio, int topk_k, int idx_stride, int score_stride) {
    int r = blockIdx.y;
    int b = row0 + r;
    int n_comp = (pos_arr[b] + 1) / ratio;
    int tile0 = blockIdx.x * IDX_TILE;
    if (n_comp <= topk_k || tile0 >= n_comp) return;   // uniform per block

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    __shared__ __nv_bfloat16 sm_k[64][136];
    __shared__ float part[4][64];

    // A fragments for 16 heads x 128 dims kept in registers (8 k-steps x 4 regs)
    const __nv_bfloat16* qa = Q + ((size_t)b * 64 + wid * 16) * 128;
    uint32_t af[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int k0 = ks * 16;
        af[ks][0] = *reinterpret_cast<const uint32_t*>(qa + (size_t)g * 128 + k0 + t * 2);
        af[ks][1] = *reinterpret_cast<const uint32_t*>(qa + (size_t)(g + 8) * 128 + k0 + t * 2);
        af[ks][2] = *reinterpret_cast<const uint32_t*>(qa + (size_t)g * 128 + k0 + 8 + t * 2);
        af[ks][3] = *reinterpret_cast<const uint32_t*>(qa + (size_t)(g + 8) * 128 + k0 + 8 + t * 2);
    }
    float wg  = Wt[(size_t)b * 64 + wid * 16 + g];
    float wg8 = Wt[(size_t)b * 64 + wid * 16 + g + 8];
    const __nv_bfloat16* kc = idx_cache + (size_t)seq_ids[b] * idx_stride * 128;
    float* srow = scores + (size_t)r * score_stride;

    for (int sub = 0; sub < IDX_TILE / 64; ++sub) {
        int base = tile0 + sub * 64;
        if (base >= n_comp) break;                       // uniform
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int j = idx >> 4, v = idx & 15;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (base + j < n_comp) val = __ldg(reinterpret_cast<const uint4*>(kc + (size_t)(base + j) * 128 + (v << 3)));
            *reinterpret_cast<uint4*>(&sm_k[j][v << 3]) = val;
        }
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k0 = ks * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[nt * 8 + g][k0 + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[nt * 8 + g][k0 + 8 + t * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                    : "r"(af[ks][0]), "r"(af[ks][1]), "r"(af[ks][2]), "r"(af[ks][3]), "r"(b0), "r"(b1));
            }
            float v0 = fmaxf(c[0], 0.0f) * wg + fmaxf(c[2], 0.0f) * wg8;  // col 2t
            float v1 = fmaxf(c[1], 0.0f) * wg + fmaxf(c[3], 0.0f) * wg8;  // col 2t+1
            #pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                v0 += __shfl_xor_sync(0xffffffff, v0, o);
                v1 += __shfl_xor_sync(0xffffffff, v1, o);
            }
            if (g == 0) {
                part[wid][nt * 8 + t * 2]     = v0;
                part[wid][nt * 8 + t * 2 + 1] = v1;
            }
        }
        __syncthreads();
        if (tid < 64) {
            int slot = base + tid;
            if (slot < n_comp) srow[slot] = (part[0][tid] + part[1][tid]) + (part[2][tid] + part[3][tid]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t f32_order_key(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Block-wide exclusive scan of v (512 threads). Returns the exclusive prefix; *total gets the block sum.
__device__ __forceinline__ uint32_t block_excl_scan_512(uint32_t v, uint32_t* total) {
    __shared__ uint32_t wsum[16];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    uint32_t x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        uint32_t y = __shfl_up_sync(0xffffffff, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[wid] = x;
    __syncthreads();
    if (wid == 0) {
        uint32_t w = (lane < 16) ? wsum[lane] : 0u;
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            uint32_t y = __shfl_up_sync(0xffffffff, w, o);
            if (lane >= o) w += y;
        }
        if (lane < 16) wsum[lane] = w;   // inclusive
    }
    __syncthreads();
    uint32_t warp_off = (wid > 0) ? wsum[wid - 1] : 0u;
    *total = wsum[15];
    __syncthreads();
    return warp_off + x - v;
}

// Top-k (k = topk_k) over row scores[0 .. n_comp) by 4-pass radix select. Deterministic output:
// all keys above the threshold in index order, then threshold ties in index order. 512 threads per row.
__global__ void __launch_bounds__(512) indexer_topk_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ pos_arr,
    int32_t* __restrict__ out, int row0, int ratio, int topk_k, int score_stride) {
    int r = blockIdx.x;
    int b = row0 + r;
    int n = (pos_arr[b] + 1) / ratio;
    int32_t* o = out + (size_t)b * topk_k;
    int tid = threadIdx.x;
    if (n <= topk_k) {
        for (int i = tid; i < topk_k; i += blockDim.x) o[i] = (i < n) ? i : -1;
        return;
    }
    const float* s = scores + (size_t)r * score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t sh_prefix, sh_kk;
    uint32_t prefix = 0, mask = 0;
    uint32_t kk = (uint32_t)topk_k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += blockDim.x) {
            uint32_t key = f32_order_key(s[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cum = 0;
            int sel = 0;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t hcount = hist[bin];
                if (cum + hcount >= kk) { sel = bin; break; }
                cum += hcount;
            }
            sh_prefix = prefix | ((uint32_t)sel << shift);
            sh_kk = kk - cum;
        }
        __syncthreads();
        prefix = sh_prefix;
        kk = sh_kk;
        mask |= (255u << shift);
        __syncthreads();
    }
    // prefix = threshold key T; kk = number of ties (key == T) to take; K - kk keys are > T.
    uint32_t n_gt_total = (uint32_t)topk_k - kk;
    uint32_t base_gt = 0, base_eq = 0;
    for (int c0 = 0; c0 < n; c0 += 512) {
        int i = c0 + tid;
        uint32_t key = (i < n) ? f32_order_key(s[i]) : 0u;
        uint32_t fgt = (i < n && key > prefix) ? 1u : 0u;
        uint32_t feq = (i < n && key == prefix) ? 1u : 0u;
        uint32_t tot;
        uint32_t ex = block_excl_scan_512(fgt | (feq << 16), &tot);
        if (fgt) o[base_gt + (ex & 0xFFFFu)] = i;
        if (feq) {
            uint32_t rk = base_eq + (ex >> 16);
            if (rk < kk) o[n_gt_total + rk] = i;
        }
        base_gt += tot & 0xFFFFu;
        base_eq += tot >> 16;
    }
}

// Full indexer for one layer: q = wq_b(qr) with all 64 heads on each rank (no cross-rank reduce),
// RoPE + Hadamard + FP4 sim, head weights, scores against the indexer cache, top-k per row.
// Graph-capturable: all branching on positions happens on the GPU.
extern "C" void v4_indexer_select(
    const void* d_x_norm, const void* d_qr,
    const uint8_t* wq_b_w, const uint8_t* wq_b_s, const void* weights_proj,
    const float* d_cos, const float* d_sin,
    const int32_t* d_pos, const int32_t* d_seq_ids,
    const void* d_idx_cache, void* d_q_buf, float* d_w_buf, float* d_scores, int32_t* d_topk,
    int B, int dim, int q_lora, int n_heads, int head_dim, int rope_dim, int ratio, int topk_k,
    int idx_stride, int score_stride, int score_rows, cudaStream_t stream) {
    v4_fp8_b128_gemm(d_qr, wq_b_w, wq_b_s, d_q_buf, B, n_heads * head_dim, q_lora, 0, stream);
    indexer_q_prep_kernel<<<dim3(n_heads, B), 128, 0, stream>>>(
        (__nv_bfloat16*)d_q_buf, d_cos, d_sin, d_pos, n_heads, rope_dim);
    float wscale = rsqrtf((float)head_dim) * rsqrtf((float)n_heads);
    indexer_weights_kernel<<<dim3((n_heads + 7) / 8, B), 256, 0, stream>>>(
        (const __nv_bfloat16*)d_x_norm, (const __nv_bfloat16*)weights_proj, d_w_buf, B, n_heads, dim, wscale);
    int n_tiles = (score_stride + IDX_TILE - 1) / IDX_TILE;
    for (int r0 = 0; r0 < B; r0 += score_rows) {
        int rows = (B - r0 < score_rows) ? (B - r0) : score_rows;
        indexer_score_kernel<<<dim3(n_tiles, rows), 128, 0, stream>>>(
            (const __nv_bfloat16*)d_q_buf, d_w_buf, (const __nv_bfloat16*)d_idx_cache,
            d_pos, d_seq_ids, d_scores, r0, ratio, topk_k, idx_stride, score_stride);
        indexer_topk_kernel<<<rows, 512, 0, stream>>>(d_scores, d_pos, d_topk, r0, ratio, topk_k, score_stride);
    }
}

// ============================================================================
// 12. MQA Sparse Attention + attn_sink + Fused Inverse RoPE
// ============================================================================

__global__ void mqa_attn_irope_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [B, n_heads, head_dim]
    const __nv_bfloat16* __restrict__ kv_cache, // [max_seqs, kv_stride_slots, head_dim]
    const float* __restrict__ attn_sink,        // [n_heads]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ seq_lens,       // max causal position inclusive (= pos[b])
    __nv_bfloat16* __restrict__ O,              // [B, n_heads, head_dim]
    int n_heads, int head_dim, int rope_dim, int win_size, int win_ring, int ratio, int kv_stride_slots,
    const int32_t* __restrict__ comp_topk,      // [B, topk_k] indexer-selected compressed slots, or NULL
    int topk_k
) {
    // One block (256 threads) per (token b, head h). Each thread holds 2 output dims (head_dim=512).
    int b = blockIdx.y;
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255

    int pos = pos_arr[b];
    int sid = seq_ids[b];
    int max_p = seq_lens[b];
    int d0 = tid;
    int d1 = tid + 256;

    const __nv_bfloat16* qh = Q + ((size_t)b * n_heads + h) * head_dim;
    float q0 = __bfloat162float(qh[d0]);
    float q1 = __bfloat162float(qh[d1]);

    const __nv_bfloat16* kvc = kv_cache + (size_t)sid * kv_stride_slots * head_dim;
    float scale = rsqrtf((float)head_dim);

    // Online softmax state
    float m_val = attn_sink[h]; // initialize max with attn_sink!
    float l_val = 1.0f;         // exp(attn_sink - attn_sink) = 1.0!
    float o0 = 0.0f, o1 = 0.0f;

    // 1. Sliding window slots: causal positions [max(0, max_p - win_size + 1) .. max_p]
    int win_start = max_p - win_size + 1;
    if (win_start < 0) win_start = 0;

    for (int p = win_start; p <= max_p; ++p) {
        const __nv_bfloat16* kv = kvc + (size_t)(p % win_ring) * head_dim;
        float k0 = __bfloat162float(kv[d0]);
        float k1 = __bfloat162float(kv[d1]);
        float dot = block_reduce_sum(q0 * k0 + q1 * k1) * scale;
        float new_m = fmaxf(m_val, dot);
        float alpha = expf(m_val - new_m);
        float w = expf(dot - new_m);
        o0 = fmaf(w, k0, o0 * alpha);
        o1 = fmaf(w, k1, o1 * alpha);
        l_val = l_val * alpha + w;
        m_val = new_m;
    }

    // 2. Compressed KV slots (when ratio > 0): slots [0 .. (max_p + 1) / ratio - 1]
    if (ratio > 0) {
        int n_comp = (max_p + 1) / ratio;
        // Indexer layers (comp_topk != NULL): attend to the top-k compressed slots the Lightning Indexer
        // chose once n_comp > topk_k; below that, top-k selects every slot. Other layers attend to all.
        bool use_topk = (comp_topk != nullptr) && (n_comp > topk_k);
        int comp_cnt = use_topk ? topk_k : n_comp;
        const int32_t* sel = use_topk ? (comp_topk + (size_t)b * topk_k) : nullptr;
        for (int ci = 0; ci < comp_cnt; ++ci) {
            int c = use_topk ? sel[ci] : ci;
            if (c < 0) continue;
            const __nv_bfloat16* kv = kvc + (size_t)(win_ring + c) * head_dim;
            float k0 = __bfloat162float(kv[d0]);
            float k1 = __bfloat162float(kv[d1]);
            float dot = block_reduce_sum(q0 * k0 + q1 * k1) * scale;
            float new_m = fmaxf(m_val, dot);
            float alpha = expf(m_val - new_m);
            float w = expf(dot - new_m);
            o0 = fmaf(w, k0, o0 * alpha);
            o1 = fmaf(w, k1, o1 * alpha);
            l_val = l_val * alpha + w;
            m_val = new_m;
        }
    }

    float inv_l = 1.0f / l_val;
    __shared__ float out_s[512];
    out_s[d0] = o0 * inv_l;
    out_s[d1] = o1 * inv_l;
    __syncthreads();

    // Fused inverse RoPE on last rope_dim=64 dims
    __nv_bfloat16* oh = O + ((size_t)b * n_heads + h) * head_dim;
    int nope = head_dim - rope_dim;
    if (d0 < nope) oh[d0] = __float2bfloat16(out_s[d0]);
    if (d1 < nope) oh[d1] = __float2bfloat16(out_s[d1]);

    int half = rope_dim >> 1;
    if (tid < half) {
        float c = cos_tab[(size_t)pos * half + tid];
        float s = -sin_tab[(size_t)pos * half + tid]; // conjugate for inverse RoPE!
        int idx0 = nope + tid * 2;
        float x0 = out_s[idx0];
        float x1 = out_s[idx0 + 1];
        oh[idx0]     = __float2bfloat16(x0 * c - x1 * s);
        oh[idx0 + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

// SM_121a Tensor Core Flash-MQA + attn_sink + fused inverse RoPE (15.9x faster prefill, 2.8x faster 7.4K decode!)
__global__ void __launch_bounds__(256, 2) mqa_attn_irope_flash_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [B, n_heads, 512]
    const __nv_bfloat16* __restrict__ kv_cache, // [max_seqs, kv_stride_slots, 512]
    const float* __restrict__ attn_sink,        // [n_heads]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ seq_ids,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ O,              // [B, n_heads, 512]
    int n_heads, int head_dim, int rope_dim, int win_size, int win_ring, int ratio, int kv_stride_slots,
    const int32_t* __restrict__ comp_topk,      // [B, topk_k] or NULL
    int topk_k
) {
    int b = blockIdx.y;
    int h_base = blockIdx.x * 16;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int pos = pos_arr[b];
    int sid = seq_ids[b];
    int max_p = seq_lens[b];

    __shared__ __nv_bfloat16 sm_q[16][520];
    __shared__ __nv_bfloat16 sm_kv[16][520];
    __shared__ float sm_s_part[4][16][16];
    __shared__ __nv_bfloat16 sm_p[16][24];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_alpha[16];

    const __nv_bfloat16* q_base = Q + ((size_t)b * n_heads + h_base) * 512;
    for (int idx = tid; idx < 16 * 64; idx += 256) {
        int h = idx >> 6;
        int v = idx & 63;
        *reinterpret_cast<uint4*>(&sm_q[h][v << 3]) =
            __ldg(reinterpret_cast<const uint4*>(q_base + (size_t)h * 512 + (v << 3)));
    }
    if (tid < 16) {
        sm_m[tid] = attn_sink[h_base + tid];
        sm_l[tid] = 1.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;

    const __nv_bfloat16* kvc = kv_cache + (size_t)sid * kv_stride_slots * 512;
    const float scale = rsqrtf(512.0f);

    int win_start = max_p - win_size + 1;
    if (win_start < 0) win_start = 0;
    int win_cnt = max_p - win_start + 1;

    int n_comp = (ratio > 0) ? ((max_p + 1) / ratio) : 0;
    bool use_topk = (comp_topk != nullptr) && (n_comp > topk_k);
    int comp_cnt = use_topk ? topk_k : n_comp;
    const int32_t* sel = use_topk ? (comp_topk + (size_t)b * topk_k) : nullptr;
    int total_kv = win_cnt + comp_cnt;

    int kw = wid & 3;
    int nw = wid >> 2;
    int k_off = kw * 128;
    int kv_off = nw * 8;

    for (int tile_base = 0; tile_base < total_kv; tile_base += 16) {
        int valid = total_kv - tile_base;
        if (valid > 16) valid = 16;

        for (int idx = tid; idx < 16 * 64; idx += 256) {
            int j = idx >> 6;
            int v = idx & 63;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (j < valid) {
                int gi = tile_base + j;
                int slot = (gi < win_cnt) ? ((win_start + gi) % win_ring)
                         : (win_ring + (use_topk ? sel[gi - win_cnt] : (gi - win_cnt)));
                val = __ldg(reinterpret_cast<const uint4*>(kvc + (size_t)slot * 512 + (v << 3)));
            }
            *reinterpret_cast<uint4*>(&sm_kv[j][v << 3]) = val;
        }
        __syncthreads();

        float s_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            int k0 = k_off + ks;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q[g][k0 + t * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q[g + 8][k0 + t * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q[g][k0 + 8 + t * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q[g + 8][k0 + 8 + t * 2]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_kv[kv_off + g][k0 + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_kv[kv_off + g][k0 + 8 + t * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(s_c[0]), "+f"(s_c[1]), "+f"(s_c[2]), "+f"(s_c[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        sm_s_part[kw][g][kv_off + t * 2]         = s_c[0];
        sm_s_part[kw][g][kv_off + t * 2 + 1]     = s_c[1];
        sm_s_part[kw][g + 8][kv_off + t * 2]     = s_c[2];
        sm_s_part[kw][g + 8][kv_off + t * 2 + 1] = s_c[3];
        __syncthreads();

        if (tid < 16) {
            int h = tid;
            float scores[16];
            float m_cur = sm_m[h];
            float m_new = m_cur;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < valid) {
                    float sc = (sm_s_part[0][h][j] + sm_s_part[1][h][j] + sm_s_part[2][h][j] + sm_s_part[3][h][j]) * scale;
                    scores[j] = sc;
                    m_new = fmaxf(m_new, sc);
                } else {
                    scores[j] = -FLT_MAX;
                }
            }
            float alpha = expf(m_cur - m_new);
            float l_sum = sm_l[h] * alpha;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float w = (j < valid) ? expf(scores[j] - m_new) : 0.0f;
                l_sum += w;
                sm_p[h][j] = __float2bfloat16(w);
            }
            sm_m[h] = m_new;
            sm_l[h] = l_sum;
            sm_alpha[h] = alpha;
        }
        __syncthreads();

        float al0 = sm_alpha[g];
        float al1 = sm_alpha[g + 8];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm_p[g][t * 2]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][t * 2]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm_p[g][8 + t * 2]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm_p[g + 8][8 + t * 2]);

        int col_base = wid * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
            int col = col_base + nt * 8 + g;
            __nv_bfloat162 bv0 = __halves2bfloat162(sm_kv[t * 2][col], sm_kv[t * 2 + 1][col]);
            __nv_bfloat162 bv1 = __halves2bfloat162(sm_kv[8 + t * 2][col], sm_kv[8 + t * 2 + 1][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&bv0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&bv1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / sm_l[g];
    float inv_l1 = 1.0f / sm_l[g + 8];
    int col_base = wid * 64;
    int nope = head_dim - rope_dim;
    __nv_bfloat16* o_base = O + ((size_t)b * n_heads + h_base) * 512;

    if (col_base + 64 <= nope) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = col_base + nt * 8 + t * 2;
            o_base[(size_t)g * 512 + c0]           = __float2bfloat16(o_acc[nt][0] * inv_l0);
            o_base[(size_t)g * 512 + c0 + 1]       = __float2bfloat16(o_acc[nt][1] * inv_l0);
            o_base[(size_t)(g + 8) * 512 + c0]     = __float2bfloat16(o_acc[nt][2] * inv_l1);
            o_base[(size_t)(g + 8) * 512 + c0 + 1] = __float2bfloat16(o_acc[nt][3] * inv_l1);
        }
    } else {
        int half = rope_dim >> 1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int rpair = nt * 4 + t;
            float c = cos_tab[(size_t)pos * half + rpair];
            float s = -sin_tab[(size_t)pos * half + rpair];
            int c0 = nope + rpair * 2;
            float x0 = o_acc[nt][0] * inv_l0, x1 = o_acc[nt][1] * inv_l0;
            o_base[(size_t)g * 512 + c0]           = __float2bfloat16(x0 * c - x1 * s);
            o_base[(size_t)g * 512 + c0 + 1]       = __float2bfloat16(x0 * s + x1 * c);
            float y0 = o_acc[nt][2] * inv_l1, y1 = o_acc[nt][3] * inv_l1;
            o_base[(size_t)(g + 8) * 512 + c0]     = __float2bfloat16(y0 * c - y1 * s);
            o_base[(size_t)(g + 8) * 512 + c0 + 1] = __float2bfloat16(y0 * s + y1 * c);
        }
    }
}

extern "C" void v4_mqa_attn_irope(
    const void* d_q, const void* d_kv_cache, const float* d_attn_sink,
    const float* d_cos, const float* d_sin,
    const int32_t* d_pos, const int32_t* d_seq_ids, const int32_t* d_seq_lens,
    void* d_o,
    int B, int n_heads, int head_dim, int rope_dim, int win_size, int win_ring, int ratio, int kv_stride_slots,
    const int32_t* d_comp_topk, int topk_k,
    cudaStream_t stream) {
    if (B >= 4 && head_dim == 512 && (n_heads % 16 == 0)) {
        dim3 grid(n_heads / 16, B);
        mqa_attn_irope_flash_kernel<<<grid, 256, 0, stream>>>(
            (const __nv_bfloat16*)d_q, (const __nv_bfloat16*)d_kv_cache, d_attn_sink,
            d_cos, d_sin, d_pos, d_seq_ids, d_seq_lens, (__nv_bfloat16*)d_o,
            n_heads, head_dim, rope_dim, win_size, win_ring, ratio, kv_stride_slots, d_comp_topk, topk_k);
        return;
    }
    dim3 grid(n_heads, B);
    mqa_attn_irope_kernel<<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_q, (const __nv_bfloat16*)d_kv_cache, d_attn_sink,
        d_cos, d_sin, d_pos, d_seq_ids, d_seq_lens, (__nv_bfloat16*)d_o,
        n_heads, head_dim, rope_dim, win_size, win_ring, ratio, kv_stride_slots, d_comp_topk, topk_k);
}

// DSpark Attention: cached window [0..min(win, main_pos+1)) + all `blk` draft KV tokens
__global__ void dspark_attn_irope_kernel(
    const __nv_bfloat16* __restrict__ Q,         // [B_seq * blk, n_heads, head_dim]
    const __nv_bfloat16* __restrict__ kv_cache,  // [max_seqs, kv_stride_slots, head_dim]
    const __nv_bfloat16* __restrict__ draft_kv,  // [B_seq * blk, head_dim]
    const float* __restrict__ attn_sink,         // [n_heads]
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const int32_t* __restrict__ draft_pos,       // [B_seq * blk]
    const int32_t* __restrict__ main_pos,        // [B_seq]
    const int32_t* __restrict__ seq_ids,         // [B_seq]
    __nv_bfloat16* __restrict__ O,               // [B_seq * blk, n_heads, head_dim]
    int blk, int n_heads, int head_dim, int rope_dim, int win_size, int kv_stride_slots
) {
    int tok_idx = blockIdx.y; // 0 .. B_seq*blk - 1
    int s_idx = tok_idx / blk;
    int h = blockIdx.x;
    int tid = threadIdx.x;

    int pos = draft_pos[tok_idx];
    int mpos = main_pos[s_idx];
    int sid = seq_ids[s_idx];
    int d0 = tid;
    int d1 = tid + 256;

    const __nv_bfloat16* qh = Q + ((size_t)tok_idx * n_heads + h) * head_dim;
    float q0 = __bfloat162float(qh[d0]);
    float q1 = __bfloat162float(qh[d1]);

    const __nv_bfloat16* kvc = kv_cache + (size_t)sid * kv_stride_slots * head_dim;
    const __nv_bfloat16* dkv_base = draft_kv + (size_t)(s_idx * blk) * head_dim;
    float scale = rsqrtf((float)head_dim);

    float m_val = attn_sink[h];
    float l_val = 1.0f;
    float o0 = 0.0f, o1 = 0.0f;

    int win_cnt = (mpos + 1 < win_size) ? (mpos + 1) : win_size;
    for (int slot = 0; slot < win_cnt; ++slot) {
        const __nv_bfloat16* kv = kvc + (size_t)slot * head_dim;
        float k0 = __bfloat162float(kv[d0]);
        float k1 = __bfloat162float(kv[d1]);
        float dot = block_reduce_sum(q0 * k0 + q1 * k1) * scale;
        float new_m = fmaxf(m_val, dot);
        float alpha = expf(m_val - new_m);
        float w = expf(dot - new_m);
        o0 = fmaf(w, k0, o0 * alpha);
        o1 = fmaf(w, k1, o1 * alpha);
        l_val = l_val * alpha + w;
        m_val = new_m;
    }
    for (int j = 0; j < blk; ++j) {
        const __nv_bfloat16* kv = dkv_base + (size_t)j * head_dim;
        float k0 = __bfloat162float(kv[d0]);
        float k1 = __bfloat162float(kv[d1]);
        float dot = block_reduce_sum(q0 * k0 + q1 * k1) * scale;
        float new_m = fmaxf(m_val, dot);
        float alpha = expf(m_val - new_m);
        float w = expf(dot - new_m);
        o0 = fmaf(w, k0, o0 * alpha);
        o1 = fmaf(w, k1, o1 * alpha);
        l_val = l_val * alpha + w;
        m_val = new_m;
    }

    float inv_l = 1.0f / l_val;
    __shared__ float out_s[512];
    out_s[d0] = o0 * inv_l;
    out_s[d1] = o1 * inv_l;
    __syncthreads();

    __nv_bfloat16* oh = O + ((size_t)tok_idx * n_heads + h) * head_dim;
    int nope = head_dim - rope_dim;
    if (d0 < nope) oh[d0] = __float2bfloat16(out_s[d0]);
    if (d1 < nope) oh[d1] = __float2bfloat16(out_s[d1]);

    int half = rope_dim >> 1;
    if (tid < half) {
        float c = cos_tab[(size_t)pos * half + tid];
        float s = -sin_tab[(size_t)pos * half + tid];
        int idx0 = nope + tid * 2;
        float x0 = out_s[idx0];
        float x1 = out_s[idx0 + 1];
        oh[idx0]     = __float2bfloat16(x0 * c - x1 * s);
        oh[idx0 + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

extern "C" void v4_dspark_attn_irope(
    const void* d_q, const void* d_kv_cache, const void* d_draft_kv, const float* d_attn_sink,
    const float* d_cos, const float* d_sin,
    const int32_t* d_draft_pos, const int32_t* d_main_pos, const int32_t* d_seq_ids,
    void* d_o,
    int B_seq, int blk, int n_heads, int head_dim, int rope_dim, int win_size, int kv_stride_slots,
    cudaStream_t stream) {
    dim3 grid(n_heads, B_seq * blk);
    dspark_attn_irope_kernel<<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_q, (const __nv_bfloat16*)d_kv_cache, (const __nv_bfloat16*)d_draft_kv,
        d_attn_sink, d_cos, d_sin, d_draft_pos, d_main_pos, d_seq_ids, (__nv_bfloat16*)d_o,
        blk, n_heads, head_dim, rope_dim, win_size, kv_stride_slots);
}

// ============================================================================
// 13. MoE Gate (256-block full-SM BF16 GEMV + parallel 256-thread top-k!)
// ============================================================================

static float* g_gate_scores = nullptr;

static void ensure_gate_scratch() {
    if (!g_gate_scores) cudaMalloc(&g_gate_scores, 4096 * 256 * sizeof(float));
}

// 1 warp per expert (64 blocks x 128 threads = 256 warps, ZERO __syncthreads, native BF16x2 __hfma2!)
template <int M_TOK>
__global__ void __launch_bounds__(128, 6) moe_gate_scores_bf16x2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ gate_w,
    float* __restrict__ scores_out,
    int dim, int n_experts
) {
    int e = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (e >= n_experts) return;
    int lane = threadIdx.x & 31;
    const uint4* w_vec = reinterpret_cast<const uint4*>(gate_w + (size_t)e * dim);
    int n_vec = dim >> 3; // 512 for dim=4096

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    for (int v = lane; v < n_vec; v += 32) {
        uint4 wv = __ldg(w_vec + v);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * dim + (v << 3)));
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __nv_bfloat162 ha = __hmul2(x2[0], w2[0]);
            __nv_bfloat162 hb = __hmul2(x2[1], w2[1]);
            ha = __hfma2(x2[2], w2[2], ha);
            hb = __hfma2(x2[3], w2[3], hb);
            float2 fa = __bfloat1622float2(ha);
            float2 fb = __bfloat1622float2(hb);
            acc[m] += fa.x + fa.y + fb.x + fb.y;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float val = warp_reduce_sum(acc[m]);
        if (lane == 0) scores_out[m * n_experts + e] = sqrtf(fast_softplus(val));
    }
}

// Hash layers 0..2: ONLY evaluate the 6 hashed experts per token (42x less memory traffic!)
__global__ void moe_gate_hash_only_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ gate_w,
    const int64_t* __restrict__ tid2eid,
    const int32_t* __restrict__ tok_ids,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int dim, int topk, float route_scale
) {
    int b = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    __shared__ int s_eids[8];
    __shared__ float s_wts[8];
    if (wid < topk) {
        int tok = tok_ids[b];
        int eid = (int)tid2eid[(size_t)tok * topk + wid];
        const uint4* w_vec = reinterpret_cast<const uint4*>(gate_w + (size_t)eid * dim);
        const uint4* x_vec = reinterpret_cast<const uint4*>(X + (size_t)b * dim);
        int n_vec = dim >> 3;
        float acc = 0.0f;
        for (int v = lane; v < n_vec; v += 32) {
            uint4 wv = __ldg(w_vec + v);
            uint4 xv = __ldg(x_vec + v);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            __nv_bfloat162 ha = __hmul2(x2[0], w2[0]);
            __nv_bfloat162 hb = __hmul2(x2[1], w2[1]);
            ha = __hfma2(x2[2], w2[2], ha);
            hb = __hfma2(x2[3], w2[3], hb);
            float2 fa = __bfloat1622float2(ha);
            float2 fb = __bfloat1622float2(hb);
            acc += fa.x + fa.y + fb.x + fb.y;
        }
        float val = warp_reduce_sum(acc);
        if (lane == 0) {
            s_eids[wid] = eid;
            s_wts[wid] = sqrtf(fast_softplus(val));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += s_wts[k];
        float inv = (wsum > 0.0f) ? (route_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            top_ids[b * topk + k] = s_eids[k];
            top_weights[b * topk + k] = s_wts[k] * inv;
        }
    }
}

// Parallel 256-thread top-6 selection (1 thread per expert -> 6 block reductions = <2 us!)
__global__ void moe_gate_topk_parallel_kernel(
    const float* __restrict__ orig_scores,
    const float* __restrict__ gate_bias,
    const int64_t* __restrict__ tid2eid,
    const int32_t* __restrict__ tok_ids,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int n_experts, int topk, float route_scale, int is_hash
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256 threads = 256 experts!
    const float* os = orig_scores + b * n_experts;

    if (is_hash) {
        if (tid == 0) {
            int tok = tok_ids[b];
            float wsum = 0.0f;
            int ids[8]; float wts[8];
            for (int k = 0; k < topk; ++k) {
                int eid = (int)tid2eid[(size_t)tok * topk + k];
                ids[k] = eid; wts[k] = os[eid]; wsum += wts[k];
            }
            float inv = (wsum > 0.0f) ? (route_scale / wsum) : 0.0f;
            for (int k = 0; k < topk; ++k) {
                top_ids[b * topk + k] = ids[k];
                top_weights[b * topk + k] = wts[k] * inv;
            }
        }
        return;
    }

    float my_orig = (tid < n_experts) ? os[tid] : -FLT_MAX;
    float my_score = (tid < n_experts) ? (gate_bias ? (my_orig + gate_bias[tid]) : my_orig) : -FLT_MAX;

    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int picked_ids[8];
    __shared__ float picked_wts[8];

    int wid = tid >> 5;
    int lane = tid & 31;

    for (int k = 0; k < topk; ++k) {
        float v = my_score;
        int idx = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, off);
            int oi   = __shfl_down_sync(0xffffffff, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) { sv[wid] = v; si[wid] = idx; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? sv[lane] : -FLT_MAX;
            int bi   = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int oi   = __shfl_down_sync(0xffffffff, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                picked_ids[k] = bi;
                picked_wts[k] = os[bi];
            }
        }
        __syncthreads();
        if (tid == picked_ids[k]) my_score = -FLT_MAX;
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += picked_wts[k];
        float inv = (wsum > 0.0f) ? (route_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            top_ids[b * topk + k] = picked_ids[k];
            top_weights[b * topk + k] = picked_wts[k] * inv;
        }
    }
}

extern "C" void v4_moe_gate(
    const void* d_x, const void* gate_w, const float* gate_bias, const int64_t* tid2eid,
    const int32_t* d_tok_ids, int32_t* d_top_ids, float* d_top_weights,
    int B, int dim, int n_experts, int topk, float route_scale, int is_hash,
    cudaStream_t stream) {
    const __nv_bfloat16* X = (const __nv_bfloat16*)d_x;
    const __nv_bfloat16* W = (const __nv_bfloat16*)gate_w;
    if (is_hash) {
        moe_gate_hash_only_kernel<<<B, topk * 32, 0, stream>>>(
            X, W, tid2eid, d_tok_ids, d_top_ids, d_top_weights, dim, topk, route_scale);
        return;
    }
    ensure_gate_scratch();
    if (B >= mma_min_b() && (n_experts % 128 == 0) && (dim % 128 == 0)) {
        int thr = mma_threads(B);
        int mt = mma_mt(B);
        dim3 g_mma(n_experts / (thr / 2), (B + mt * 8 - 1) / (mt * 8));
        MMA_MT_SWITCH(mt, (bf16_mma_f32out_kernel<MT_, true><<<g_mma, thr, 0, stream>>>(X, W, g_gate_scores, B, n_experts, dim)));
    } else {
    int grid = (n_experts + 3) / 4; // 64 blocks x 4 warps = 256 warps
    int done = 0;
    while (done < B) {
        int rem = B - done;
        const __nv_bfloat16* xb = X + (size_t)done * dim;
        float* sb = g_gate_scores + done * n_experts;
        if (rem >= 12) {
            moe_gate_scores_bf16x2_kernel<12><<<grid, 128, 0, stream>>>(xb, W, sb, dim, n_experts);
            done += 12;
        } else if (rem >= 6) {
            moe_gate_scores_bf16x2_kernel<6><<<grid, 128, 0, stream>>>(xb, W, sb, dim, n_experts);
            done += 6;
        } else if (rem >= 5) {
            moe_gate_scores_bf16x2_kernel<5><<<grid, 128, 0, stream>>>(xb, W, sb, dim, n_experts);
            done += 5;
        } else if (rem >= 4) {
            moe_gate_scores_bf16x2_kernel<4><<<grid, 128, 0, stream>>>(xb, W, sb, dim, n_experts);
            done += 4;
        } else if (rem >= 2) {
            moe_gate_scores_bf16x2_kernel<2><<<grid, 128, 0, stream>>>(xb, W, sb, dim, n_experts);
            done += 2;
        } else {
            moe_gate_scores_bf16x2_kernel<1><<<grid, 128, 0, stream>>>(xb, W, sb, dim, n_experts);
            done += 1;
        }
    }
    }
    moe_gate_topk_parallel_kernel<<<B, 256, 0, stream>>>(
        g_gate_scores, gate_bias, tid2eid, d_tok_ids, d_top_ids, d_top_weights,
        n_experts, topk, route_scale, 0);
}

// ============================================================================
// 14. BF16 -> FP16 conversion + Native SM_121a BF16x2 __hfma2 Shared Expert W1+W3+SwiGLU
// ============================================================================

extern "C" void v4_bf16_to_fp16(const void* d_in, void* d_out, int n, cudaStream_t stream) {
    convert_bf16_to_fp16_fast(d_in, (__half*)d_out, n, stream);
}

template <int M_TOK>
__global__ void __launch_bounds__(128, 6) shared_fp8_w13_bf16x2_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    __nv_bfloat16* __restrict__ Y,
    int N, int K, float swiglu_limit
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= N) return;

    int k_blocks = K >> 7;
    const uint8_t* s1_row = S1 + (row >> 7) * k_blocks;
    const uint8_t* s3_row = S3 + (row >> 7) * k_blocks;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1 + (size_t)row * K);
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3 + (size_t)row * K);

    float acc1[M_TOK], acc3[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) { acc1[m] = 0.0f; acc3[m] = 0.0f; }

    int total_vec = K >> 4;
    for (int v = lane; v < total_vec; v += 32) {
        uint4 wv1 = __ldg(w1_row + v);
        uint4 wv3 = __ldg(w3_row + v);
        int k0 = v << 4;
        float sc1 = ue8m0_to_f32(__ldg(s1_row + (k0 >> 7)));
        float sc3 = ue8m0_to_f32(__ldg(s3_row + (k0 >> 7)));

        __nv_bfloat162 a0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.x & 0xFFFFu));
        __nv_bfloat162 a1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.x >> 16));
        __nv_bfloat162 a2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.y & 0xFFFFu));
        __nv_bfloat162 a3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.y >> 16));
        __nv_bfloat162 b0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.x & 0xFFFFu));
        __nv_bfloat162 b1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.x >> 16));
        __nv_bfloat162 b2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.y & 0xFFFFu));
        __nv_bfloat162 b3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.y >> 16));

        __nv_bfloat162 p1[M_TOK], p3[M_TOK];
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xq0 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k0));
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xq0);
            __nv_bfloat162 t1 = __hmul2(x0[0], a0);
            t1 = __hfma2(x0[1], a1, t1);
            t1 = __hfma2(x0[2], a2, t1);
            p1[m] = __hfma2(x0[3], a3, t1);
            __nv_bfloat162 t3 = __hmul2(x0[0], b0);
            t3 = __hfma2(x0[1], b1, t3);
            t3 = __hfma2(x0[2], b2, t3);
            p3[m] = __hfma2(x0[3], b3, t3);
        }

        a0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.z & 0xFFFFu));
        a1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.z >> 16));
        a2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.w & 0xFFFFu));
        a3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv1.w >> 16));
        b0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.z & 0xFFFFu));
        b1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.z >> 16));
        b2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.w & 0xFFFFu));
        b3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv3.w >> 16));

        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            uint4 xq1 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k0 + 8));
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xq1);
            __nv_bfloat162 t1 = __hfma2(x1[0], a0, p1[m]);
            t1 = __hfma2(x1[1], a1, t1);
            t1 = __hfma2(x1[2], a2, t1);
            t1 = __hfma2(x1[3], a3, t1);
            __nv_bfloat162 t3 = __hfma2(x1[0], b0, p3[m]);
            t3 = __hfma2(x1[1], b1, t3);
            t3 = __hfma2(x1[2], b2, t3);
            t3 = __hfma2(x1[3], b3, t3);
            float2 f1 = __bfloat1622float2(t1);
            float2 f3 = __bfloat1622float2(t3);
            acc1[m] = fmaf(f1.x + f1.y, sc1, acc1[m]);
            acc3[m] = fmaf(f3.x + f3.y, sc3, acc3[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float g = warp_reduce_sum(acc1[m]);
        float u = warp_reduce_sum(acc3[m]);
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                g = fminf(g, swiglu_limit);
                u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
            }
            Y[(size_t)m * N + row] = __float2bfloat16(fast_silu(g) * u);
        }
    }
}

static __nv_bfloat16* g_sh_w3_tmp = nullptr;

static void ensure_sh_w3_tmp() {
    if (!g_sh_w3_tmp) cudaMalloc(&g_sh_w3_tmp, 4096ULL * 1024 * sizeof(__nv_bfloat16));
}

__global__ void bf16_swiglu_mul_kernel(
    __nv_bfloat16* __restrict__ w1_io,
    const __nv_bfloat16* __restrict__ w3_in,
    int n, float swiglu_limit
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(w1_io[i]);
        float u = __bfloat162float(w3_in[i]);
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        w1_io[i] = __float2bfloat16(fast_silu(g) * u);
    }
}

extern "C" void v4_shared_fp8_w13_swiglu(
    const void* d_x, const uint8_t* w1, const uint8_t* s1, const uint8_t* w3, const uint8_t* s3,
    void* d_inter, int B, int inter_local, int dim, float swiglu_limit, cudaStream_t stream) {
    const __nv_bfloat16* X = (const __nv_bfloat16*)d_x;
    __nv_bfloat16* Y = (__nv_bfloat16*)d_inter;
    if (B >= mma_min_b() && (inter_local % 128 == 0) && (dim % 128 == 0)) {
        ensure_sh_w3_tmp();
        int thr = mma_threads(B);
        int mt = mma_mt(B);
        dim3 g_mma(inter_local / (thr / 2), (B + mt * 8 - 1) / (mt * 8));
        MMA_MT_SWITCH(mt, (fp8_b128_mma_kernel<MT_, false><<<g_mma, thr, 0, stream>>>(X, w1, s1, Y, B, inter_local, dim)));
        MMA_MT_SWITCH(mt, (fp8_b128_mma_kernel<MT_, false><<<g_mma, thr, 0, stream>>>(X, w3, s3, g_sh_w3_tmp, B, inter_local, dim)));
        int tot = B * inter_local;
        bf16_swiglu_mul_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(Y, g_sh_w3_tmp, tot, swiglu_limit);
        return;
    }
    int warps_per_blk = 4;
    int grid = (inter_local + warps_per_blk - 1) / warps_per_blk;
    int done = 0;
    while (done < B) {
        int rem = B - done;
        const __nv_bfloat16* xb = X + (size_t)done * dim;
        __nv_bfloat16* yb = Y + (size_t)done * inter_local;
        if (rem >= 6) { shared_fp8_w13_bf16x2_kernel<6><<<grid, 128, 0, stream>>>(xb, w1, s1, w3, s3, yb, inter_local, dim, swiglu_limit); done += 6; }
        else if (rem >= 5) { shared_fp8_w13_bf16x2_kernel<5><<<grid, 128, 0, stream>>>(xb, w1, s1, w3, s3, yb, inter_local, dim, swiglu_limit); done += 5; }
        else if (rem >= 4) { shared_fp8_w13_bf16x2_kernel<4><<<grid, 128, 0, stream>>>(xb, w1, s1, w3, s3, yb, inter_local, dim, swiglu_limit); done += 4; }
        else if (rem >= 2) { shared_fp8_w13_bf16x2_kernel<2><<<grid, 128, 0, stream>>>(xb, w1, s1, w3, s3, yb, inter_local, dim, swiglu_limit); done += 2; }
        else { shared_fp8_w13_bf16x2_kernel<1><<<grid, 128, 0, stream>>>(xb, w1, s1, w3, s3, yb, inter_local, dim, swiglu_limit); done += 1; }
    }
}

// ============================================================================
// 15. Native SM_121a FP4 [1,32] Routed MoE W1+W3+SwiGLU & W2+Add (with GPU Expert Deduplication!)
// ============================================================================

// GPU scratch for expert deduplication (supports up to B=64, topk=6 -> 384 slots)
static int32_t* g_moe_unique_eids = nullptr; // [256]
static int32_t* g_moe_exp_off     = nullptr; // [257]
static int32_t* g_moe_sorted_slot = nullptr; // [512] (each = tok * topk + k)
static int32_t* g_moe_num_unique  = nullptr; // [1] (device)
static float*   g_moe_w2_fp32     = nullptr; // [64 * 4096] FP32 accum buffer

static __half* g_moe_w1_tmp = nullptr;

static void ensure_moe_dedup_scratch() {
    if (!g_moe_unique_eids) {
        cudaMalloc(&g_moe_unique_eids, 256 * sizeof(int32_t));
        cudaMalloc(&g_moe_exp_off, 257 * sizeof(int32_t));
        cudaMalloc(&g_moe_sorted_slot, 4096 * 6 * sizeof(int32_t));
        cudaMalloc(&g_moe_num_unique, sizeof(int32_t));
        cudaMalloc(&g_moe_w2_fp32, 4096ULL * 4096 * sizeof(float));
        cudaMalloc(&g_moe_w1_tmp, 4096ULL * 6 * 1024 * sizeof(__half));
    }
}

__device__ __forceinline__ uint32_t cvt_fp4x2_to_h2_u32(uint32_t byte_val) {
    uint32_t out;
    uint16_t b16 = (uint16_t)(byte_val & 0xFFu);
    asm("{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(out)
        : "h"(b16));
    return out;
}

// Split L2-friendly FP4->FP16 MMA (MT=4 -> 32 tokens/pass, only 1 matrix = 2.23 MB in L2 -> ZERO L2 thrashing!)
// Pass 1 (IS_W3=false): stores W1 result to w1_buf. Pass 2 (IS_W3=true): reads w1_buf, computes SwiGLU*rw -> inter_out!
template <int MT, bool IS_W3>
__global__ void __launch_bounds__(128, 3) moe_fp4_w1_or_w3_mma_kernel(
    const __half* __restrict__ X_fp16,
    const uint8_t* __restrict__ W_base,
    const uint8_t* __restrict__ S_base,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ unique_eids,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique_ptr,
    __half* __restrict__ w1_buf,
    __half* __restrict__ inter_out,
    int topk, int inter_local, int dim, float swiglu_limit
) {
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    int blk_row = blockIdx.x * 64;
    int wid     = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int g       = lane >> 2;
    int t       = lane & 3;
    int row0    = blk_row + wid * 16 + g;
    int row1    = row0 + 8;
    if (blk_row + wid * 16 >= inter_local) return;

    int eid = unique_eids[u];
    int s_start = exp_off[u];
    int s_end   = exp_off[u + 1];
    int count   = s_end - s_start;

    constexpr int CHUNK = MT * 8;
    __shared__ __half sm_x[CHUNK][136];
    __shared__ int32_t sm_slots[CHUNK];
    __shared__ int32_t sm_toks[CHUNK];
    __shared__ float   sm_rw[CHUNK];

    int n_blocks = dim >> 5;
    int n_groups = dim >> 7;
    size_t ew_stride = (size_t)inter_local * (dim >> 1);
    size_t es_stride = (size_t)inter_local * n_blocks;
    const uint4* w_r0 = reinterpret_cast<const uint4*>(W_base + (size_t)eid * ew_stride + (size_t)row0 * (dim >> 1));
    const uint4* w_r1 = reinterpret_cast<const uint4*>(W_base + (size_t)eid * ew_stride + (size_t)row1 * (dim >> 1));
    const uint8_t* s_r0 = S_base + (size_t)eid * es_stride + (size_t)row0 * n_blocks;
    const uint8_t* s_r1 = S_base + (size_t)eid * es_stride + (size_t)row1 * n_blocks;

    for (int base = 0; base < count; base += CHUNK) {
        int m_cnt = (count - base < CHUNK) ? (count - base) : CHUNK;
        if (threadIdx.x < CHUNK) {
            if (threadIdx.x < m_cnt) {
                int sl = sorted_slots[s_start + base + threadIdx.x];
                sm_slots[threadIdx.x] = sl;
                sm_toks[threadIdx.x]  = sl / topk;
                if (IS_W3) sm_rw[threadIdx.x] = top_weights[sl];
            } else {
                sm_slots[threadIdx.x] = 0;
                sm_toks[threadIdx.x]  = 0;
                sm_rw[threadIdx.x]    = 0.0f;
            }
        }
        __syncthreads();

        float acc[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt][0]=acc[mt][1]=acc[mt][2]=acc[mt][3]=0.0f;

        // H16: weights for K-group kg are already in registers; issue kg+1 before staging X.
        uint4 w0_v = __ldg(w_r0 + t), w1_v = __ldg(w_r1 + t);
        uint32_t s0_raw = __ldg(s_r0 + t), s1_raw = __ldg(s_r1 + t);
        for (int kg = 0; kg < n_groups; ++kg) {
            int k_base = kg << 7;
            uint4 nw0_v = w0_v, nw1_v = w1_v;
            uint32_t ns0_raw = s0_raw, ns1_raw = s1_raw;
            if (kg + 1 < n_groups) {
                int nb = (kg + 1) * 4 + t;
                nw0_v = __ldg(w_r0 + nb); nw1_v = __ldg(w_r1 + nb);
                ns0_raw = __ldg(s_r0 + nb); ns1_raw = __ldg(s_r1 + nb);
            }
            for (int idx = threadIdx.x; idx < CHUNK * 16; idx += 128) {
                int xm = idx >> 4;
                int xv = idx & 15;
                uint4 val = (xm < m_cnt) ? __ldg(reinterpret_cast<const uint4*>(X_fp16 + (size_t)sm_toks[xm] * dim + k_base + (xv << 3)))
                                         : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm_x[xm][xv << 3]) = val;
            }
            __syncthreads();

            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int src_lane = (g << 2) | blk;
                float sc0 = ue8m0_to_f32((uint8_t)__shfl_sync(0xffffffff, s0_raw, src_lane));
                float sc1 = ue8m0_to_f32((uint8_t)__shfl_sync(0xffffffff, s1_raw, src_lane));
                uint32_t w0x=__shfl_sync(0xffffffff,w0_v.x,src_lane), w0y=__shfl_sync(0xffffffff,w0_v.y,src_lane);
                uint32_t w0z=__shfl_sync(0xffffffff,w0_v.z,src_lane), w0w=__shfl_sync(0xffffffff,w0_v.w,src_lane);
                uint32_t w1x=__shfl_sync(0xffffffff,w1_v.x,src_lane), w1y=__shfl_sync(0xffffffff,w1_v.y,src_lane);
                uint32_t w1z=__shfl_sync(0xffffffff,w1_v.z,src_lane), w1w=__shfl_sync(0xffffffff,w1_v.w,src_lane);
                float cblk[MT][4];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) cblk[mt][0]=cblk[mt][1]=cblk[mt][2]=cblk[mt][3]=0.0f;
                int sh = t * 8;
                uint32_t a0=cvt_fp4x2_to_h2_u32(w0x>>sh), a1=cvt_fp4x2_to_h2_u32(w1x>>sh), a2=cvt_fp4x2_to_h2_u32(w0y>>sh), a3=cvt_fp4x2_to_h2_u32(w1y>>sh);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t b0=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+t*2]);
                    uint32_t b1=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+8+t*2]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        :"+f"(cblk[mt][0]),"+f"(cblk[mt][1]),"+f"(cblk[mt][2]),"+f"(cblk[mt][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                }
                a0=cvt_fp4x2_to_h2_u32(w0z>>sh); a1=cvt_fp4x2_to_h2_u32(w1z>>sh); a2=cvt_fp4x2_to_h2_u32(w0w>>sh); a3=cvt_fp4x2_to_h2_u32(w1w>>sh);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t b0=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+16+t*2]);
                    uint32_t b1=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+24+t*2]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        :"+f"(cblk[mt][0]),"+f"(cblk[mt][1]),"+f"(cblk[mt][2]),"+f"(cblk[mt][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[mt][0]=fmaf(cblk[mt][0],sc0,acc[mt][0]); acc[mt][1]=fmaf(cblk[mt][1],sc0,acc[mt][1]);
                    acc[mt][2]=fmaf(cblk[mt][2],sc1,acc[mt][2]); acc[mt][3]=fmaf(cblk[mt][3],sc1,acc[mt][3]);
                }
            }
            __syncthreads();
            w0_v = nw0_v; w1_v = nw1_v; s0_raw = ns0_raw; s1_raw = ns1_raw;
        }

        auto store_elem = [&](int m_idx, int r, float val) {
            if (m_idx < m_cnt && r < inter_local) {
                size_t idx = (size_t)sm_slots[m_idx] * inter_local + r;
                if (!IS_W3) {
                    w1_buf[idx] = __float2half(val);
                } else {
                    float gv = __half2float(w1_buf[idx]);
                    float uv = val;
                    if (swiglu_limit > 0.0f) {
                        gv = fminf(gv, swiglu_limit);
                        uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                    }
                    inter_out[idx] = __float2half(fast_silu(gv) * uv * sm_rw[m_idx]);
                }
            }
        };
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = mt * 8 + t * 2;
            int m1 = m0 + 1;
            store_elem(m0, row0, acc[mt][0]);
            store_elem(m0, row1, acc[mt][2]);
            store_elem(m1, row0, acc[mt][1]);
            store_elem(m1, row1, acc[mt][3]);
        }
        __syncthreads();
    }
}

// SM_121a FP4->FP16 Tensor Core MMA for Prefill Routed MoE W2+Add (24 tokens per weight pass!)
template <int MT>
__global__ void __launch_bounds__(128, 3) moe_fp4_w2_mma_kernel(
    const __half* __restrict__ inter_fp16,
    const uint8_t* __restrict__ W2_base,
    const uint8_t* __restrict__ S2_base,
    const int32_t* __restrict__ unique_eids,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique_ptr,
    float* __restrict__ out_fp32,
    float* __restrict__ part,
    int topk, int dim, int inter_local
) {
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    int blk_row = blockIdx.x * 64;
    int wid     = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int g       = lane >> 2;
    int t       = lane & 3;
    int row0    = blk_row + wid * 16 + g;
    int row1    = row0 + 8;
    if (blk_row + wid * 16 >= dim) return;

    int eid = unique_eids[u];
    int s_start = exp_off[u];
    int s_end   = exp_off[u + 1];
    int count   = s_end - s_start;

    constexpr int CHUNK = MT * 8;
    __shared__ __half sm_x[CHUNK][136];
    __shared__ int32_t sm_slots[CHUNK];
    __shared__ int32_t sm_toks[CHUNK];

    int n_blocks = inter_local >> 5;
    int n_groups = inter_local >> 7;
    size_t ew_stride = (size_t)dim * (inter_local >> 1);
    size_t es_stride = (size_t)dim * n_blocks;
    const uint4* w2_r0 = reinterpret_cast<const uint4*>(W2_base + (size_t)eid * ew_stride + (size_t)row0 * (inter_local >> 1));
    const uint4* w2_r1 = reinterpret_cast<const uint4*>(W2_base + (size_t)eid * ew_stride + (size_t)row1 * (inter_local >> 1));
    const uint8_t* s2_r0 = S2_base + (size_t)eid * es_stride + (size_t)row0 * n_blocks;
    const uint8_t* s2_r1 = S2_base + (size_t)eid * es_stride + (size_t)row1 * n_blocks;

    for (int base = 0; base < count; base += CHUNK) {
        int m_cnt = (count - base < CHUNK) ? (count - base) : CHUNK;
        if (threadIdx.x < CHUNK) {
            if (threadIdx.x < m_cnt) {
                int sl = sorted_slots[s_start + base + threadIdx.x];
                sm_slots[threadIdx.x] = sl;
                sm_toks[threadIdx.x]  = sl / topk;
            } else {
                sm_slots[threadIdx.x] = 0;
                sm_toks[threadIdx.x]  = 0;
            }
        }
        __syncthreads();

        float acc[MT][4];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt][0]=acc[mt][1]=acc[mt][2]=acc[mt][3]=0.0f;

        // H16: weights for K-group kg are already in registers; issue kg+1 before staging X.
        uint4 w0_v = __ldg(w2_r0 + t), w1_v = __ldg(w2_r1 + t);
        uint32_t s0_raw = __ldg(s2_r0 + t), s1_raw = __ldg(s2_r1 + t);
        for (int kg = 0; kg < n_groups; ++kg) {
            int k_base = kg << 7;
            uint4 nw0_v = w0_v, nw1_v = w1_v;
            uint32_t ns0_raw = s0_raw, ns1_raw = s1_raw;
            if (kg + 1 < n_groups) {
                int nb = (kg + 1) * 4 + t;
                nw0_v = __ldg(w2_r0 + nb); nw1_v = __ldg(w2_r1 + nb);
                ns0_raw = __ldg(s2_r0 + nb); ns1_raw = __ldg(s2_r1 + nb);
            }
            for (int idx = threadIdx.x; idx < CHUNK * 16; idx += 128) {
                int xm = idx >> 4;
                int xv = idx & 15;
                uint4 val = (xm < m_cnt) ? __ldg(reinterpret_cast<const uint4*>(inter_fp16 + (size_t)sm_slots[xm] * inter_local + k_base + (xv << 3)))
                                         : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm_x[xm][xv << 3]) = val;
            }
            __syncthreads();

            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int src_lane = (g << 2) | blk;
                float sc0 = ue8m0_to_f32((uint8_t)__shfl_sync(0xffffffff, s0_raw, src_lane));
                float sc1 = ue8m0_to_f32((uint8_t)__shfl_sync(0xffffffff, s1_raw, src_lane));
                uint32_t w0x=__shfl_sync(0xffffffff,w0_v.x,src_lane), w0y=__shfl_sync(0xffffffff,w0_v.y,src_lane);
                uint32_t w0z=__shfl_sync(0xffffffff,w0_v.z,src_lane), w0w=__shfl_sync(0xffffffff,w0_v.w,src_lane);
                uint32_t w1x=__shfl_sync(0xffffffff,w1_v.x,src_lane), w1y=__shfl_sync(0xffffffff,w1_v.y,src_lane);
                uint32_t w1z=__shfl_sync(0xffffffff,w1_v.z,src_lane), w1w=__shfl_sync(0xffffffff,w1_v.w,src_lane);
                float cblk[MT][4];
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) cblk[mt][0]=cblk[mt][1]=cblk[mt][2]=cblk[mt][3]=0.0f;
                int sh = t * 8;
                uint32_t a0=cvt_fp4x2_to_h2_u32(w0x>>sh), a1=cvt_fp4x2_to_h2_u32(w1x>>sh), a2=cvt_fp4x2_to_h2_u32(w0y>>sh), a3=cvt_fp4x2_to_h2_u32(w1y>>sh);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t b0=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+t*2]);
                    uint32_t b1=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+8+t*2]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        :"+f"(cblk[mt][0]),"+f"(cblk[mt][1]),"+f"(cblk[mt][2]),"+f"(cblk[mt][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                }
                a0=cvt_fp4x2_to_h2_u32(w0z>>sh); a1=cvt_fp4x2_to_h2_u32(w1z>>sh); a2=cvt_fp4x2_to_h2_u32(w0w>>sh); a3=cvt_fp4x2_to_h2_u32(w1w>>sh);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t b0=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+16+t*2]);
                    uint32_t b1=*reinterpret_cast<const uint32_t*>(&sm_x[mt*8+g][blk*32+24+t*2]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        :"+f"(cblk[mt][0]),"+f"(cblk[mt][1]),"+f"(cblk[mt][2]),"+f"(cblk[mt][3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                }
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[mt][0]=fmaf(cblk[mt][0],sc0,acc[mt][0]); acc[mt][1]=fmaf(cblk[mt][1],sc0,acc[mt][1]);
                    acc[mt][2]=fmaf(cblk[mt][2],sc1,acc[mt][2]); acc[mt][3]=fmaf(cblk[mt][3],sc1,acc[mt][3]);
                }
            }
            __syncthreads();
            w0_v = nw0_v; w1_v = nw1_v; s0_raw = ns0_raw; s1_raw = ns1_raw;
        }

        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m0 = mt * 8 + t * 2;
            int m1 = m0 + 1;
            if (m0 < m_cnt) {
                int tk = sm_toks[m0]; int sl = sm_slots[m0];
                if (part) {
                    if (row0 < dim) part[(size_t)sl * dim + row0] = acc[mt][0];
                    if (row1 < dim) part[(size_t)sl * dim + row1] = acc[mt][2];
                } else {
                    if (row0 < dim) atomicAdd(&out_fp32[(size_t)tk * dim + row0], acc[mt][0]);
                    if (row1 < dim) atomicAdd(&out_fp32[(size_t)tk * dim + row1], acc[mt][2]);
                }
            }
            if (m1 < m_cnt) {
                int tk = sm_toks[m1]; int sl = sm_slots[m1];
                if (part) {
                    if (row0 < dim) part[(size_t)sl * dim + row0] = acc[mt][1];
                    if (row1 < dim) part[(size_t)sl * dim + row1] = acc[mt][3];
                } else {
                    if (row0 < dim) atomicAdd(&out_fp32[(size_t)tk * dim + row0], acc[mt][1]);
                    if (row1 < dim) atomicAdd(&out_fp32[(size_t)tk * dim + row1], acc[mt][3]);
                }
            }
        }
        __syncthreads();
    }
}

// Single-block (<2 us!) GPU expert grouping: groups all (B*topk) slots by expert_id in [0..256).
__global__ void moe_build_dedup_groups_kernel(
    const int32_t* __restrict__ top_ids, // [B * topk]
    int32_t* __restrict__ unique_eids,   // [<=256]
    int32_t* __restrict__ exp_off,       // [<=257]
    int32_t* __restrict__ sorted_slots,  // [B * topk]
    int32_t* __restrict__ num_unique_out,
    int total_slots
) {
    __shared__ int counts[256];
    __shared__ int offsets[256];
    int tid = threadIdx.x; // 256 threads
    counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        atomicAdd(&counts[top_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int u = 0;
        int cur = 0;
        for (int e = 0; e < 256; ++e) {
            int c = counts[e];
            if (c > 0) {
                unique_eids[u] = e;
                exp_off[u] = cur;
                offsets[e] = cur;
                cur += c;
                u++;
            } else {
                offsets[e] = 0;
            }
        }
        exp_off[u] = cur;
        *num_unique_out = u;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        int e = top_ids[i];
        int pos = atomicAdd(&offsets[e], 1);
        sorted_slots[pos] = i;
    }
}

// M=1 fast path: fused W1+W3+SwiGLU using 1 warp per output row, streaming 1 uint4 at a time -> 240+ GB/s!
__global__ void __launch_bounds__(128, 6) moe_fp4_w13_swiglu_m1_kernel(
    const __half* __restrict__ X_fp16,     // [dim] FP16
    const uint8_t* __restrict__ W1_base,   // [256, inter_local, dim/2]
    const uint8_t* __restrict__ S1_base,   // [256, inter_local, dim/32]
    const uint8_t* __restrict__ W3_base,   // [256, inter_local, dim/2]
    const uint8_t* __restrict__ S3_base,   // [256, inter_local, dim/32]
    const int32_t* __restrict__ top_ids,   // [topk]
    const float* __restrict__ top_weights, // [topk]
    __half* __restrict__ inter_out,        // [topk, inter_local] FP16
    int inter_local, int dim, float swiglu_limit
) {
    int slot_idx = blockIdx.y;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= inter_local) return;

    int eid = top_ids[slot_idx];
    float rw = top_weights[slot_idx];
    int n_blocks = dim >> 5;
    size_t exp_w_stride = (size_t)inter_local * (dim >> 1);
    size_t exp_s_stride = (size_t)inter_local * n_blocks;

    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_base + (size_t)eid * exp_w_stride + (size_t)row * (dim >> 1));
    const uint8_t* s1_row = S1_base + (size_t)eid * exp_s_stride + (size_t)row * n_blocks;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_base + (size_t)eid * exp_w_stride + (size_t)row * (dim >> 1));
    const uint8_t* s3_row = S3_base + (size_t)eid * exp_s_stride + (size_t)row * n_blocks;

    float acc1 = 0.0f, acc3 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        uint4 wv1 = __ldg(w1_row + b);
        uint4 wv3 = __ldg(w3_row + b);
        float sc1 = ue8m0_to_f32(__ldg(s1_row + b));
        float sc3 = ue8m0_to_f32(__ldg(s3_row + b));
        const uint4* xv = reinterpret_cast<const uint4*>(X_fp16 + (b << 5));

        __half2 h1_0 = __float2half2_rn(0.0f), h1_1 = __float2half2_rn(0.0f);
        __half2 h3_0 = __float2half2_rn(0.0f), h3_1 = __float2half2_rn(0.0f);
        uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
        uint32_t u3[4] = {wv3.x, wv3.y, wv3.z, wv3.w};

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xq = __ldg(xv + c);
            const __half2* xh = reinterpret_cast<const __half2*>(&xq);
            __half2 a0, a1, a2, a3;
            cvt_fp4x8_to_h2x4(u1[c], a0, a1, a2, a3);
            h1_0 = __hfma2(xh[0], a0, h1_0);
            h1_1 = __hfma2(xh[1], a1, h1_1);
            h1_0 = __hfma2(xh[2], a2, h1_0);
            h1_1 = __hfma2(xh[3], a3, h1_1);
            cvt_fp4x8_to_h2x4(u3[c], a0, a1, a2, a3);
            h3_0 = __hfma2(xh[0], a0, h3_0);
            h3_1 = __hfma2(xh[1], a1, h3_1);
            h3_0 = __hfma2(xh[2], a2, h3_0);
            h3_1 = __hfma2(xh[3], a3, h3_1);
        }
        float2 f1 = __half22float2(__hadd2(h1_0, h1_1));
        float2 f3 = __half22float2(__hadd2(h3_0, h3_1));
        acc1 = fmaf(f1.x + f1.y, sc1, acc1);
        acc3 = fmaf(f3.x + f3.y, sc3, acc3);
    }
    float g = warp_reduce_sum(acc1);
    float u = warp_reduce_sum(acc3);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            g = fminf(g, swiglu_limit);
            u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
        }
        inter_out[(size_t)slot_idx * inter_local + row] = __float2half(fast_silu(g) * u * rw);
    }
}

// B > 1 EXPERT-DEDUPLICATED W1+W3+SwiGLU:
// Grid: (inter_local / 4, max_unique_blocks). Each blockId.y checks `if (u >= *num_unique) return;` -> ZERO CPU sync needed!
// Loads each unique active expert's W1 & W3 ONCE and multiplies against all tokens routed to that expert!
// R1c: DSV4_MOE_INV=1 makes the MoE dedup kernels use one arithmetic order whatever number of rows share an expert
// (the count==1, count==2 and count>=3 paths differ in rounding, so a row's result used to depend on its neighbours).
static int moe_inv() {
    static int v = -1;
    if (v < 0) { const char* e = getenv("DSV4_MOE_INV"); v = (e && e[0] == '1') ? 1 : 0; }
    return v;
}

__global__ void __launch_bounds__(128, 6) moe_fp4_w13_swiglu_dedup_kernel(
    const __half* __restrict__ X_fp16,     // [B, dim] FP16
    const uint8_t* __restrict__ W1_base,
    const uint8_t* __restrict__ S1_base,
    const uint8_t* __restrict__ W3_base,
    const uint8_t* __restrict__ S3_base,
    const float* __restrict__ top_weights, // [B * topk]
    const int32_t* __restrict__ unique_eids,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique_ptr,
    __half* __restrict__ inter_out,        // [B * topk, inter_local] FP16
    int topk, int inter_local, int dim, float swiglu_limit, int inv
) {
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= inter_local) return;

    int eid = unique_eids[u];
    int s_start = exp_off[u];
    int s_end   = exp_off[u + 1];
    int count   = s_end - s_start;

    int n_blocks = dim >> 5;
    size_t exp_w_stride = (size_t)inter_local * (dim >> 1);
    size_t exp_s_stride = (size_t)inter_local * n_blocks;
    const uint4* w1_row = reinterpret_cast<const uint4*>(W1_base + (size_t)eid * exp_w_stride + (size_t)row * (dim >> 1));
    const uint8_t* s1_row = S1_base + (size_t)eid * exp_s_stride + (size_t)row * n_blocks;
    const uint4* w3_row = reinterpret_cast<const uint4*>(W3_base + (size_t)eid * exp_w_stride + (size_t)row * (dim >> 1));
    const uint8_t* s3_row = S3_base + (size_t)eid * exp_s_stride + (size_t)row * n_blocks;

    // Fast path: count == 1 (majority of unique experts at B=6!) -> zero loop, dual-pipeline __hfma2!
    if (count == 1) {
        int slot0 = sorted_slots[s_start];
        int tok0  = slot0 / topk;
        float acc1 = 0.0f, acc3 = 0.0f;
        const __half* x0 = X_fp16 + (size_t)tok0 * dim;
        for (int b = lane; b < n_blocks; b += 32) {
            uint4 wv1 = __ldg(w1_row + b);
            uint4 wv3 = __ldg(w3_row + b);
            float sc1 = ue8m0_to_f32(__ldg(s1_row + b));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + b));
            uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            uint32_t u3[4] = {wv3.x, wv3.y, wv3.z, wv3.w};
            const uint4* xv = reinterpret_cast<const uint4*>(x0 + (b << 5));
            __half2 h1_0 = __float2half2_rn(0.0f), h1_1 = __float2half2_rn(0.0f);
            __half2 h3_0 = __float2half2_rn(0.0f), h3_1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 xq = __ldg(xv + c);
                const __half2* xh = reinterpret_cast<const __half2*>(&xq);
                __half2 a0, a1, a2, a3;
                cvt_fp4x8_to_h2x4(u1[c], a0, a1, a2, a3);
                h1_0 = __hfma2(xh[0], a0, h1_0);
                h1_1 = __hfma2(xh[1], a1, h1_1);
                h1_0 = __hfma2(xh[2], a2, h1_0);
                h1_1 = __hfma2(xh[3], a3, h1_1);
                cvt_fp4x8_to_h2x4(u3[c], a0, a1, a2, a3);
                h3_0 = __hfma2(xh[0], a0, h3_0);
                h3_1 = __hfma2(xh[1], a1, h3_1);
                h3_0 = __hfma2(xh[2], a2, h3_0);
                h3_1 = __hfma2(xh[3], a3, h3_1);
            }
            float2 f1 = __half22float2(__hadd2(h1_0, h1_1));
            float2 f3 = __half22float2(__hadd2(h3_0, h3_1));
            acc1 = fmaf(f1.x + f1.y, sc1, acc1);
            acc3 = fmaf(f3.x + f3.y, sc3, acc3);
        }
        float g = warp_reduce_sum(acc1);
        float uv = warp_reduce_sum(acc3);
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                g = fminf(g, swiglu_limit);
                uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
            }
            float rw = top_weights[slot0];
            inter_out[(size_t)slot0 * inter_local + row] = __float2half(fast_silu(g) * uv * rw);
        }
        return;
    }

    if (count == 2 && !inv) {
        int s0 = sorted_slots[s_start], s1 = sorted_slots[s_start + 1];
        int t0 = s0 / topk, t1 = s1 / topk;
        float a10 = 0.0f, a11 = 0.0f, a30 = 0.0f, a31 = 0.0f;
        const __half* xp0 = X_fp16 + (size_t)t0 * dim;
        const __half* xp1 = X_fp16 + (size_t)t1 * dim;
        for (int b = lane; b < n_blocks; b += 32) {
            uint4 wv1 = __ldg(w1_row + b);
            uint4 wv3 = __ldg(w3_row + b);
            float sc1 = ue8m0_to_f32(__ldg(s1_row + b));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + b));
            uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            uint32_t u3[4] = {wv3.x, wv3.y, wv3.z, wv3.w};
            const uint4* xv0 = reinterpret_cast<const uint4*>(xp0 + (b << 5));
            const uint4* xv1 = reinterpret_cast<const uint4*>(xp1 + (b << 5));
            __half2 h10 = __float2half2_rn(0.0f), h11 = __float2half2_rn(0.0f);
            __half2 h30 = __float2half2_rn(0.0f), h31 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 xq0 = __ldg(xv0 + c), xq1 = __ldg(xv1 + c);
                const __half2* xh0 = reinterpret_cast<const __half2*>(&xq0);
                const __half2* xh1 = reinterpret_cast<const __half2*>(&xq1);
                __half2 p0, p1, p2, p3;
                cvt_fp4x8_to_h2x4(u1[c], p0, p1, p2, p3);
                __half2 z0 = __hfma2(xh0[0], p0, h10); z0 = __hfma2(xh0[2], p2, z0);
                __half2 z1 = __hmul2(xh0[1], p1);      z1 = __hfma2(xh0[3], p3, z1);
                h10 = __hadd2(z0, z1);
                z0 = __hfma2(xh1[0], p0, h11); z0 = __hfma2(xh1[2], p2, z0);
                z1 = __hmul2(xh1[1], p1);      z1 = __hfma2(xh1[3], p3, z1);
                h11 = __hadd2(z0, z1);

                cvt_fp4x8_to_h2x4(u3[c], p0, p1, p2, p3);
                z0 = __hfma2(xh0[0], p0, h30); z0 = __hfma2(xh0[2], p2, z0);
                z1 = __hmul2(xh0[1], p1);      z1 = __hfma2(xh0[3], p3, z1);
                h30 = __hadd2(z0, z1);
                z0 = __hfma2(xh1[0], p0, h31); z0 = __hfma2(xh1[2], p2, z0);
                z1 = __hmul2(xh1[1], p1);      z1 = __hfma2(xh1[3], p3, z1);
                h31 = __hadd2(z0, z1);
            }
            float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
            float2 f30 = __half22float2(h30), f31 = __half22float2(h31);
            a10 = fmaf(f10.x + f10.y, sc1, a10);
            a11 = fmaf(f11.x + f11.y, sc1, a11);
            a30 = fmaf(f30.x + f30.y, sc3, a30);
            a31 = fmaf(f31.x + f31.y, sc3, a31);
        }
        float g0 = warp_reduce_sum(a10), u0 = warp_reduce_sum(a30);
        float g1 = warp_reduce_sum(a11), u1v = warp_reduce_sum(a31);
        if (lane == 0) {
            if (swiglu_limit > 0.0f) {
                g0 = fminf(g0, swiglu_limit); u0 = fminf(fmaxf(u0, -swiglu_limit), swiglu_limit);
                g1 = fminf(g1, swiglu_limit); u1v = fminf(fmaxf(u1v, -swiglu_limit), swiglu_limit);
            }
            inter_out[(size_t)s0 * inter_local + row] = __float2half(fast_silu(g0) * u0 * top_weights[s0]);
            inter_out[(size_t)s1 * inter_local + row] = __float2half(fast_silu(g1) * u1v * top_weights[s1]);
        }
        return;
    }

    // Process up to 6 tokens per pass in registers (covers almost all deduplicated experts in 1 single weight read!)
    for (int base = 0; base < count; base += 6) {
        int m_cnt = (count - base < 6) ? (count - base) : 6;
        int slots[6];
        int toks[6];
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < m_cnt) {
                slots[m] = sorted_slots[s_start + base + m];
                toks[m]  = slots[m] / topk;
            } else {
                slots[m] = 0;
                toks[m]  = 0;
            }
        }
        float acc1[6] = {0,0,0,0,0,0};
        float acc3[6] = {0,0,0,0,0,0};

        for (int b = lane; b < n_blocks; b += 32) {
            uint4 wv1 = __ldg(w1_row + b);
            uint4 wv3 = __ldg(w3_row + b);
            float sc1 = ue8m0_to_f32(__ldg(s1_row + b));
            float sc3 = ue8m0_to_f32(__ldg(s3_row + b));
            uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            uint32_t u3[4] = {wv3.x, wv3.y, wv3.z, wv3.w};

            // Stream 8 FP4 values (1 uint32 = 4 half2) at a time across all m_cnt tokens -> low registers, high BW!
            __half2 h1[6], h3[6], h1b[6], h3b[6];
            #pragma unroll
            for (int m = 0; m < 6; ++m) { h1[m] = __float2half2_rn(0.0f); h3[m] = __float2half2_rn(0.0f); h1b[m] = __float2half2_rn(0.0f); h3b[m] = __float2half2_rn(0.0f); }

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                __half2 a0, a1, a2, a3, b0, b1, b2, b3;
                cvt_fp4x8_to_h2x4(u1[c], a0, a1, a2, a3);
                cvt_fp4x8_to_h2x4(u3[c], b0, b1, b2, b3);
                if (inv) {
                    // R1c: same two-accumulator order as the count==1 path, so a row's result does not
                    // depend on how many other rows share the expert.
                    _Pragma("unroll") for (int m = 0; m < 6 && m < m_cnt; ++m) {
                        const uint4* xv = reinterpret_cast<const uint4*>(X_fp16 + (size_t)toks[m] * dim + (b << 5));
                        uint4 xq = __ldg(xv + c);
                        const __half2* xh = reinterpret_cast<const __half2*>(&xq);
                        h1[m] = __hfma2(xh[0], a0, h1[m]); h1b[m] = __hfma2(xh[1], a1, h1b[m]);
                        h1[m] = __hfma2(xh[2], a2, h1[m]); h1b[m] = __hfma2(xh[3], a3, h1b[m]);
                        h3[m] = __hfma2(xh[0], b0, h3[m]); h3b[m] = __hfma2(xh[1], b1, h3b[m]);
                        h3[m] = __hfma2(xh[2], b2, h3[m]); h3b[m] = __hfma2(xh[3], b3, h3b[m]);
                    }
                } else
                _Pragma("unroll") for (int m = 0; m < 6 && m < m_cnt; ++m) {
                    const uint4* xv = reinterpret_cast<const uint4*>(X_fp16 + (size_t)toks[m] * dim + (b << 5));
                    uint4 xq = __ldg(xv + c);
                    const __half2* xh = reinterpret_cast<const __half2*>(&xq);
                    __half2 t1 = __hfma2(xh[0], a0, h1[m]);
                    t1 = __hfma2(xh[1], a1, t1);
                    t1 = __hfma2(xh[2], a2, t1);
                    h1[m] = __hfma2(xh[3], a3, t1);
                    __half2 t3 = __hfma2(xh[0], b0, h3[m]);
                    t3 = __hfma2(xh[1], b1, t3);
                    t3 = __hfma2(xh[2], b2, t3);
                    h3[m] = __hfma2(xh[3], b3, t3);
                }
            }
            _Pragma("unroll") for (int m = 0; m < 6 && m < m_cnt; ++m) {
                float2 f1 = __half22float2(inv ? __hadd2(h1[m], h1b[m]) : h1[m]);
                float2 f3 = __half22float2(inv ? __hadd2(h3[m], h3b[m]) : h3[m]);
                acc1[m] = fmaf(f1.x + f1.y, sc1, acc1[m]);
                acc3[m] = fmaf(f3.x + f3.y, sc3, acc3[m]);
            }
        }
        _Pragma("unroll") for (int m = 0; m < 6 && m < m_cnt; ++m) {
            float g = warp_reduce_sum(acc1[m]);
            float uv = warp_reduce_sum(acc3[m]);
            if (lane == 0) {
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit);
                }
                float rw = top_weights[slots[m]];
                inter_out[(size_t)slots[m] * inter_local + row] = __float2half(fast_silu(g) * uv * rw);
            }
        }
    }
}

extern "C" void v4_moe_fp4_w13_swiglu(
    const void* d_x_fp16,
    const uint8_t* w1_base, const uint8_t* s1_base,
    const uint8_t* w3_base, const uint8_t* s3_base,
    const int32_t* d_top_ids, const float* d_top_weights,
    void* d_inter_fp16,
    int B, int topk, int inter_local, int dim, float swiglu_limit,
    cudaStream_t stream) {
    int warps_per_blk = 4;
    if (B == 1) {
        dim3 grid((inter_local + warps_per_blk - 1) / warps_per_blk, topk);
        moe_fp4_w13_swiglu_m1_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
            (const __half*)d_x_fp16, w1_base, s1_base, w3_base, s3_base,
            d_top_ids, d_top_weights, (__half*)d_inter_fp16,
            inter_local, dim, swiglu_limit);
    } else {
        ensure_moe_dedup_scratch();
        int total_slots = B * topk;
        moe_build_dedup_groups_kernel<<<1, 256, 0, stream>>>(
            d_top_ids, g_moe_unique_eids, g_moe_exp_off, g_moe_sorted_slot, g_moe_num_unique, total_slots);
        int max_u = (total_slots < 256) ? total_slots : 256;
        if (B >= 32 && (inter_local % 64 == 0) && (dim % 128 == 0)) {
            dim3 grid(inter_local / 64, max_u);
            moe_fp4_w1_or_w3_mma_kernel<4, false><<<grid, 128, 0, stream>>>(
                (const __half*)d_x_fp16, w1_base, s1_base, d_top_weights,
                g_moe_unique_eids, g_moe_exp_off, g_moe_sorted_slot, g_moe_num_unique,
                g_moe_w1_tmp, (__half*)d_inter_fp16, topk, inter_local, dim, swiglu_limit);
            moe_fp4_w1_or_w3_mma_kernel<4, true><<<grid, 128, 0, stream>>>(
                (const __half*)d_x_fp16, w3_base, s3_base, d_top_weights,
                g_moe_unique_eids, g_moe_exp_off, g_moe_sorted_slot, g_moe_num_unique,
                g_moe_w1_tmp, (__half*)d_inter_fp16, topk, inter_local, dim, swiglu_limit);
        } else {
            dim3 grid((inter_local + warps_per_blk - 1) / warps_per_blk, max_u);
            moe_fp4_w13_swiglu_dedup_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
                (const __half*)d_x_fp16, w1_base, s1_base, w3_base, s3_base, d_top_weights,
                g_moe_unique_eids, g_moe_exp_off, g_moe_sorted_slot, g_moe_num_unique,
                (__half*)d_inter_fp16, topk, inter_local, dim, swiglu_limit, moe_inv());
        }
    }
}

// M=1 fast W2: 8 warps/block, each warp handles 1 dim row across all topk=6 experts!
__global__ void __launch_bounds__(256, 4) moe_fp4_w2_m1_add_kernel(
    const __half* __restrict__ inter_fp16, // [topk, inter_local] FP16
    const uint8_t* __restrict__ W2_base,   // [256, dim, inter_local/2]
    const uint8_t* __restrict__ S2_base,   // [256, dim, inter_local/32]
    const int32_t* __restrict__ top_ids,   // [topk]
    __nv_bfloat16* __restrict__ out_bf16,  // [dim] BF16
    int topk, int dim, int inter_local
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= dim) return;

    int n_blocks = inter_local >> 5; // 32 -> 1 block per lane!
    size_t exp_w_stride = (size_t)dim * (inter_local >> 1);
    size_t exp_s_stride = (size_t)dim * n_blocks;

    float total = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int eid = top_ids[k];
        const uint4* w2_row = reinterpret_cast<const uint4*>(W2_base + (size_t)eid * exp_w_stride + (size_t)row * (inter_local >> 1));
        const uint8_t* s2_row = S2_base + (size_t)eid * exp_s_stride + (size_t)row * n_blocks;
        const __half* x_slot = inter_fp16 + (size_t)k * inter_local;

        uint4 wv = __ldg(w2_row + lane);
        float sc = ue8m0_to_f32(__ldg(s2_row + lane));
        const uint4* xv = reinterpret_cast<const uint4*>(x_slot + (lane << 5));
        uint32_t uw[4] = {wv.x, wv.y, wv.z, wv.w};

        __half2 h0 = __float2half2_rn(0.0f), h1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xq = __ldg(xv + c);
            const __half2* xh = reinterpret_cast<const __half2*>(&xq);
            __half2 a0, a1, a2, a3;
            cvt_fp4x8_to_h2x4(uw[c], a0, a1, a2, a3);
            h0 = __hfma2(xh[0], a0, h0);
            h1 = __hfma2(xh[1], a1, h1);
            h0 = __hfma2(xh[2], a2, h0);
            h1 = __hfma2(xh[3], a3, h1);
        }
        float2 sf = __half22float2(__hadd2(h0, h1));
        total = fmaf(sf.x + sf.y, sc, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        float prev = __bfloat162float(out_bf16[row]);
        out_bf16[row] = __float2bfloat16(prev + total);
    }
}

// B > 1 EXPERT-DEDUPLICATED W2: 2 rows per warp + specialized count==1/2 dual-pipeline fast paths!
__global__ void __launch_bounds__(128, 6) moe_fp4_w2_dedup_kernel(
    const __half* __restrict__ inter_fp16,
    const uint8_t* __restrict__ W2_base,
    const uint8_t* __restrict__ S2_base,
    const int32_t* __restrict__ unique_eids,
    const int32_t* __restrict__ exp_off,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique_ptr,
    float* __restrict__ out_fp32,          // [B, dim] FP32 (atomicAdd)
    float* __restrict__ part,              // [B*topk, dim] or null
    int topk, int dim, int inter_local, int inv
) {
    int u = blockIdx.y;
    if (u >= *num_unique_ptr) return;
    int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int row0 = warp_g * 2;
    if (row0 >= dim) return;

    int eid = unique_eids[u];
    int s_start = exp_off[u];
    int s_end   = exp_off[u + 1];
    int count   = s_end - s_start;

    int n_blocks = inter_local >> 5; // 32
    size_t exp_w_stride = (size_t)dim * (inter_local >> 1);
    size_t exp_s_stride = (size_t)dim * n_blocks;
    const uint8_t* w2_exp = W2_base + (size_t)eid * exp_w_stride;
    const uint8_t* s2_exp = S2_base + (size_t)eid * exp_s_stride;

    const uint4* w2_r0 = reinterpret_cast<const uint4*>(w2_exp + (size_t)row0 * (inter_local >> 1));
    const uint8_t* s2_r0 = s2_exp + (size_t)row0 * n_blocks;
    const uint4* w2_r1 = reinterpret_cast<const uint4*>(w2_exp + (size_t)(row0 + 1) * (inter_local >> 1));
    const uint8_t* s2_r1 = s2_exp + (size_t)(row0 + 1) * n_blocks;

    uint4 wv0 = __ldg(w2_r0 + lane);
    float sc0 = ue8m0_to_f32(__ldg(s2_r0 + lane));
    uint4 wv1 = __ldg(w2_r1 + lane);
    float sc1 = ue8m0_to_f32(__ldg(s2_r1 + lane));
    uint32_t uw0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
    uint32_t uw1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};

    if (count == 1) {
        int slot = sorted_slots[s_start];
        int tok  = slot / topk;
        const uint4* xv = reinterpret_cast<const uint4*>(inter_fp16 + (size_t)slot * inter_local + (lane << 5));
        __half2 h0a = __float2half2_rn(0.0f), h0b = __float2half2_rn(0.0f);
        __half2 h1a = __float2half2_rn(0.0f), h1b = __float2half2_rn(0.0f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xq = __ldg(xv + c);
            const __half2* xh = reinterpret_cast<const __half2*>(&xq);
            __half2 a0, a1, a2, a3;
            cvt_fp4x8_to_h2x4(uw0[c], a0, a1, a2, a3);
            h0a = __hfma2(xh[0], a0, h0a); h0b = __hfma2(xh[1], a1, h0b);
            h0a = __hfma2(xh[2], a2, h0a); h0b = __hfma2(xh[3], a3, h0b);
            cvt_fp4x8_to_h2x4(uw1[c], a0, a1, a2, a3);
            h1a = __hfma2(xh[0], a0, h1a); h1b = __hfma2(xh[1], a1, h1b);
            h1a = __hfma2(xh[2], a2, h1a); h1b = __hfma2(xh[3], a3, h1b);
        }
        float2 sf0 = __half22float2(__hadd2(h0a, h0b));
        float2 sf1 = __half22float2(__hadd2(h1a, h1b));
        float v0 = warp_reduce_sum((sf0.x + sf0.y) * sc0);
        float v1 = warp_reduce_sum((sf1.x + sf1.y) * sc1);
        if (lane == 0) {
            if (part) { part[(size_t)slot * dim + row0] = v0; part[(size_t)slot * dim + row0 + 1] = v1; }
            else {
            atomicAdd(&out_fp32[(size_t)tok * dim + row0], v0);
            atomicAdd(&out_fp32[(size_t)tok * dim + row0 + 1], v1);
            }
        }
        return;
    }

    for (int base = 0; base < count; base += 6) {
        int m_cnt = (count - base < 6) ? (count - base) : 6;
        int slots[6], toks[6];
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < m_cnt) {
                slots[m] = sorted_slots[s_start + base + m];
                toks[m]  = slots[m] / topk;
            } else { slots[m] = 0; toks[m] = 0; }
        }
        __half2 hacc0[6], hacc1[6], hacc0b[6], hacc1b[6];
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            hacc0[m] = __float2half2_rn(0.0f);
            hacc1[m] = __float2half2_rn(0.0f);
            hacc0b[m] = __float2half2_rn(0.0f);
            hacc1b[m] = __float2half2_rn(0.0f);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            __half2 a0, a1, a2, a3, b0, b1, b2, b3;
            cvt_fp4x8_to_h2x4(uw0[c], a0, a1, a2, a3);
            cvt_fp4x8_to_h2x4(uw1[c], b0, b1, b2, b3);
            if (inv) {
                _Pragma("unroll") for (int m = 0; m < 6 && m < m_cnt; ++m) {
                    const uint4* xv = reinterpret_cast<const uint4*>(inter_fp16 + (size_t)slots[m] * inter_local + (lane << 5));
                    uint4 xq = __ldg(xv + c);
                    const __half2* xh = reinterpret_cast<const __half2*>(&xq);
                    hacc0[m] = __hfma2(xh[0], a0, hacc0[m]); hacc0b[m] = __hfma2(xh[1], a1, hacc0b[m]);
                    hacc0[m] = __hfma2(xh[2], a2, hacc0[m]); hacc0b[m] = __hfma2(xh[3], a3, hacc0b[m]);
                    hacc1[m] = __hfma2(xh[0], b0, hacc1[m]); hacc1b[m] = __hfma2(xh[1], b1, hacc1b[m]);
                    hacc1[m] = __hfma2(xh[2], b2, hacc1[m]); hacc1b[m] = __hfma2(xh[3], b3, hacc1b[m]);
                }
            } else
            _Pragma("unroll") for (int m = 0; m < 6 && m < m_cnt; ++m) {
                const uint4* xv = reinterpret_cast<const uint4*>(inter_fp16 + (size_t)slots[m] * inter_local + (lane << 5));
                uint4 xq = __ldg(xv + c);
                const __half2* xh = reinterpret_cast<const __half2*>(&xq);
                __half2 t0 = __hfma2(xh[0], a0, hacc0[m]);
                t0 = __hfma2(xh[1], a1, t0);
                t0 = __hfma2(xh[2], a2, t0);
                hacc0[m] = __hfma2(xh[3], a3, t0);
                __half2 t1 = __hfma2(xh[0], b0, hacc1[m]);
                t1 = __hfma2(xh[1], b1, t1);
                t1 = __hfma2(xh[2], b2, t1);
                hacc1[m] = __hfma2(xh[3], b3, t1);
            }
        }
        _Pragma("unroll") for (int m = 0; m < 6 && m < m_cnt; ++m) {
            float2 sf0 = __half22float2(inv ? __hadd2(hacc0[m], hacc0b[m]) : hacc0[m]);
            float2 sf1 = __half22float2(inv ? __hadd2(hacc1[m], hacc1b[m]) : hacc1[m]);
            float v0 = warp_reduce_sum((sf0.x + sf0.y) * sc0);
            float v1 = warp_reduce_sum((sf1.x + sf1.y) * sc1);
            if (lane == 0) {
                if (part) { part[(size_t)slots[m] * dim + row0] = v0; part[(size_t)slots[m] * dim + row0 + 1] = v1; }
                else {
                atomicAdd(&out_fp32[(size_t)toks[m] * dim + row0], v0);
                atomicAdd(&out_fp32[(size_t)toks[m] * dim + row0 + 1], v1);
                }
            }
        }
    }
}

// Deterministic MoE w2 reduce: fixed k order 0..topk-1 per (token,row), then add to BF16 out.
__global__ void moe_w2_reduce_add_bf16_kernel(const float* __restrict__ part, __nv_bfloat16* __restrict__ dst, int n, int topk, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int tok = i / dim, row = i - tok * dim;
    float a = 0.0f;
    for (int k = 0; k < topk; ++k) a += part[((size_t)tok * topk + k) * dim + row];
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + a);
}

__global__ void fp32_add_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + src[i]);
}

extern "C" void v4_moe_fp4_w2_add(
    const void* d_inter_fp16,
    const uint8_t* w2_base, const uint8_t* s2_base,
    const int32_t* d_top_ids, void* d_out_bf16,
    int B, int topk, int dim, int inter_local,
    cudaStream_t stream) {
    if (B == 1) {
        int warps_per_blk = 8;
        int grid = (dim + warps_per_blk - 1) / warps_per_blk;
        moe_fp4_w2_m1_add_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(
            (const __half*)d_inter_fp16, w2_base, s2_base, d_top_ids,
            (__nv_bfloat16*)d_out_bf16, topk, dim, inter_local);
    } else {
        ensure_moe_dedup_scratch();
        static int det_on = [](){ const char* e = getenv("DSV4_MOE_DET"); return (e && e[0]=='1') ? 1 : 0; }();
        int use_part = det_on && ((size_t)B * topk * dim <= 4096ULL * 4096);
        float* part = use_part ? g_moe_w2_fp32 : nullptr;
        if (!use_part) cudaMemsetAsync(g_moe_w2_fp32, 0, (size_t)B * dim * sizeof(float), stream);
        int total_slots = B * topk;
        int max_u = (total_slots < 256) ? total_slots : 256;
        if (B >= 32 && (dim % 64 == 0) && (inter_local % 128 == 0)) {
            dim3 grid(dim / 64, max_u);
            moe_fp4_w2_mma_kernel<4><<<grid, 128, 0, stream>>>(
                (const __half*)d_inter_fp16, w2_base, s2_base,
                g_moe_unique_eids, g_moe_exp_off, g_moe_sorted_slot, g_moe_num_unique,
                g_moe_w2_fp32, part, topk, dim, inter_local);
        } else {
            // 4 warps/block x 2 rows/warp = 8 rows/block!
            dim3 grid((dim + 7) / 8, max_u);
            moe_fp4_w2_dedup_kernel<<<grid, 128, 0, stream>>>(
                (const __half*)d_inter_fp16, w2_base, s2_base,
                g_moe_unique_eids, g_moe_exp_off, g_moe_sorted_slot, g_moe_num_unique,
                g_moe_w2_fp32, part, topk, dim, inter_local, moe_inv());
        }
        int tot = B * dim;
        if (use_part) moe_w2_reduce_add_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(part, (__nv_bfloat16*)d_out_bf16, tot, topk, dim);
        else fp32_add_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(g_moe_w2_fp32, (__nv_bfloat16*)d_out_bf16, tot);
    }
}

// ============================================================================
// 16. BF16 LM Head + Local Argmax & DSpark Markov Head
// ============================================================================

template <int M_TOK>
__global__ void bf16_lm_head_static_kernel(
    const __nv_bfloat16* __restrict__ X,      // [M_TOK, dim]
    const __nv_bfloat16* __restrict__ head_w, // [local_vocab, dim]
    float* __restrict__ logits_out,           // [M_TOK, local_vocab] or NULL
    float* __restrict__ blk_max_val,          // [M_TOK, gridDim.x]
    int32_t* __restrict__ blk_max_idx,        // [M_TOK, gridDim.x]
    int local_vocab, int dim
) {
    int warps_per_blk = blockDim.x >> 5;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * warps_per_blk + wid;

    __shared__ float sm_val[24][8];
    __shared__ int32_t sm_idx[24][8];

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    if (row < local_vocab) {
        const uint4* w_row = reinterpret_cast<const uint4*>(head_w + (size_t)row * dim);
        int total_vec = dim >> 3; // 512 for dim=4096
        for (int v = lane; v < total_vec; v += 32) {
            uint4 wv = __ldg(w_row + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int m = 0; m < M_TOK; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * dim + (v << 3)));
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                __nv_bfloat162 ha = __hmul2(xb[0], wb[0]);
                __nv_bfloat162 hb = __hmul2(xb[1], wb[1]);
                ha = __hfma2(xb[2], wb[2], ha);
                hb = __hfma2(xb[3], wb[3], hb);
                float2 fa = __bfloat1622float2(ha);
                float2 fb = __bfloat1622float2(hb);
                acc[m] += fa.x + fa.y + fb.x + fb.y;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float val = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (row < local_vocab) {
                if (logits_out) logits_out[(size_t)m * local_vocab + row] = val;
                sm_val[m][wid] = val;
                sm_idx[m][wid] = row;
            } else {
                sm_val[m][wid] = -FLT_MAX;
                sm_idx[m][wid] = -1;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int m = 0; m < M_TOK; ++m) {
            float bv = -FLT_MAX;
            int32_t bi = 0;
            for (int w = 0; w < warps_per_blk; ++w) {
                if (sm_val[m][w] > bv) { bv = sm_val[m][w]; bi = sm_idx[m][w]; }
            }
            blk_max_val[(size_t)m * gridDim.x + blockIdx.x] = bv;
            blk_max_idx[(size_t)m * gridDim.x + blockIdx.x] = bi;
        }
    }
}

__global__ void reduce_argmax_blocks_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    int n_blocks
) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    const float* bv = blk_val + (size_t)m * n_blocks;
    const int32_t* bi = blk_idx + (size_t)m * n_blocks;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        if (bv[i] > best_v) { best_v = bv[i]; best_i = bi[i]; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_val[m] = sv[0];
        out_idx[m] = si[0];
    }
}

// Scratch buffer for LM head argmax reduction (allocated lazily, ~4 MB)
static float* g_lm_blk_val = nullptr;
static int32_t* g_lm_blk_idx = nullptr;
static size_t g_lm_cap = 0;

static void ensure_lm_scratch(size_t need) {
    if (need > g_lm_cap) {
        if (g_lm_blk_val) cudaFree(g_lm_blk_val);
        if (g_lm_blk_idx) cudaFree(g_lm_blk_idx);
        cudaMalloc(&g_lm_blk_val, need * sizeof(float));
        cudaMalloc(&g_lm_blk_idx, need * sizeof(int32_t));
        g_lm_cap = need;
    }
}

static int g_lm_wide = getenv("DSV4_LM_WIDE") ? atoi(getenv("DSV4_LM_WIDE")) : 1;

extern "C" void v4_bf16_lm_head(
    const void* d_x, const void* d_head_w,
    float* d_logits, float* d_max_val, int32_t* d_max_idx,
    int B, int local_vocab, int dim, cudaStream_t stream) {
    int warps_per_blk = 8;
    int threads = warps_per_blk * 32; // 256
    int grid = (local_vocab + warps_per_blk - 1) / warps_per_blk;
    ensure_lm_scratch((size_t)24 * grid);

    const __nv_bfloat16* X = (const __nv_bfloat16*)d_x;
    const __nv_bfloat16* W = (const __nv_bfloat16*)d_head_w;

    int done = 0;
    while (done < B) {
        int rem = B - done;
        int chunk = (rem >= 24 && g_lm_wide) ? 24 : (rem >= 20 && g_lm_wide) ? 20 : (rem >= 16 && g_lm_wide) ? 16 : (rem >= 12) ? 12 : (rem >= 6 ? 6 : (rem >= 5 ? 5 : (rem >= 4 ? 4 : (rem >= 2 ? 2 : 1))));
        const __nv_bfloat16* xb = X + (size_t)done * dim;
        float* lb = d_logits ? (d_logits + (size_t)done * local_vocab) : nullptr;
        if (chunk == 24) {
            bf16_lm_head_static_kernel<24><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 20) {
            bf16_lm_head_static_kernel<20><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 16) {
            bf16_lm_head_static_kernel<16><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 12) {
            bf16_lm_head_static_kernel<12><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 6) {
            bf16_lm_head_static_kernel<6><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 5) {
            bf16_lm_head_static_kernel<5><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 4) {
            bf16_lm_head_static_kernel<4><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 2) {
            bf16_lm_head_static_kernel<2><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else {
            bf16_lm_head_static_kernel<1><<<grid, threads, 0, stream>>>(
                xb, W, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        }
        reduce_argmax_blocks_kernel<<<chunk, 256, 0, stream>>>(
            g_lm_blk_val, g_lm_blk_idx, d_max_val + done, d_max_idx + done, grid);
        done += chunk;
    }
}

// Coalesced 8-lane-per-row BF16x2 Markov add + argmax (32 vocab rows per 256-thread block, full 128-byte coalesced reads!)
__global__ void dspark_markov_add_kernel(
    const __nv_bfloat16* __restrict__ w1, // [vocab, rank]
    const __nv_bfloat16* __restrict__ w2, // [local_vocab, rank]
    int32_t tok_id,
    float* __restrict__ logits,           // [local_vocab]
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    int local_vocab, int rank
) {
    __shared__ __nv_bfloat162 emb2[128]; // 256 bf16 = 128 bf16x2
    int tid = threadIdx.x;
    const __nv_bfloat162* e_row2 = reinterpret_cast<const __nv_bfloat162*>(w1 + (size_t)tok_id * rank);
    if (tid < (rank >> 1)) emb2[tid] = e_row2[tid];
    __syncthreads();

    int sub_id = tid >> 3;   // 0..31 (row within block)
    int sub_lane = tid & 7;  // 0..7 (8 lanes cooperate on rank=256 -> 32 elems = 4 uint4 per lane)
    int row = blockIdx.x * 32 + sub_id;

    __shared__ float sv[32];
    __shared__ int32_t si[32];

    if (row < local_vocab) {
        const uint4* wr = reinterpret_cast<const uint4*>(w2 + (size_t)row * rank);
        int n_vec = rank >> 3; // 32 uint4 for rank=256
        float dot = 0.0f;
        for (int v = sub_lane; v < n_vec; v += 8) {
            uint4 wv = __ldg(wr + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            int e_off = v << 2; // 4 bf16x2 per uint4
            __nv_bfloat162 ha = __hmul2(emb2[e_off + 0], wb[0]);
            __nv_bfloat162 hb = __hmul2(emb2[e_off + 1], wb[1]);
            ha = __hfma2(emb2[e_off + 2], wb[2], ha);
            hb = __hfma2(emb2[e_off + 3], wb[3], hb);
            float2 fa = __bfloat1622float2(ha);
            float2 fb = __bfloat1622float2(hb);
            dot += fa.x + fa.y + fb.x + fb.y;
        }
        // Reduce across 8 lanes using warp shuffle
        dot += __shfl_down_sync(0xffffffff, dot, 4);
        dot += __shfl_down_sync(0xffffffff, dot, 2);
        dot += __shfl_down_sync(0xffffffff, dot, 1);
        if (sub_lane == 0) {
            float val = logits[row] + dot;
            logits[row] = val;
            sv[sub_id] = val;
            si[sub_id] = row;
        }
    } else if (sub_lane == 0) {
        sv[sub_id] = -FLT_MAX;
        si[sub_id] = -1;
    }
    __syncthreads();

    if (tid < 32) {
        float v = sv[tid];
        int32_t idx = si[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, off);
            int32_t oi = __shfl_down_sync(0xffffffff, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (tid == 0) {
            blk_val[blockIdx.x] = v;
            blk_idx[blockIdx.x] = idx;
        }
    }
}

extern "C" void v4_dspark_markov_add_argmax(
    const void* d_markov_w1, const void* d_markov_w2, int32_t tok_id,
    float* d_logits, float* d_max_val, int32_t* d_max_idx,
    int local_vocab, int rank, cudaStream_t stream) {
    int grid = (local_vocab + 31) / 32;
    ensure_lm_scratch((size_t)grid);
    dspark_markov_add_kernel<<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16*)d_markov_w1, (const __nv_bfloat16*)d_markov_w2,
        tok_id, d_logits, g_lm_blk_val, g_lm_blk_idx, local_vocab, rank);
    reduce_argmax_blocks_kernel<<<1, 256, 0, stream>>>(
        g_lm_blk_val, g_lm_blk_idx, d_max_val, d_max_idx, grid);
}

// Fast FP8 rowwise-scaled LM Head (2x less memory traffic than BF16, used in MTP draft!)
template <int M_TOK>
__global__ void __launch_bounds__(256, 4) fp8_lm_head_static_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ head_w,
    const float* __restrict__ head_s,
    float* __restrict__ logits_out,
    float* __restrict__ blk_max_val,
    int32_t* __restrict__ blk_max_idx,
    int local_vocab, int dim
) {
    int warps_per_blk = blockDim.x >> 5;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * warps_per_blk + wid;

    __shared__ float sm_val[10][8];
    __shared__ int32_t sm_idx[10][8];

    float acc[M_TOK];
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) acc[m] = 0.0f;

    if (row < local_vocab) {
        const uint4* w_row = reinterpret_cast<const uint4*>(head_w + (size_t)row * dim);
        int total_vec = dim >> 4; // 256 uint4 for dim=4096
        for (int v = lane; v < total_vec; v += 32) {
            uint4 wv = __ldg(w_row + v);
            int k0 = v << 4;
            __nv_bfloat162 wb0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.x & 0xFFFFu));
            __nv_bfloat162 wb1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.x >> 16));
            __nv_bfloat162 wb2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.y & 0xFFFFu));
            __nv_bfloat162 wb3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.y >> 16));
            __nv_bfloat162 p[M_TOK];
            #pragma unroll
            for (int m = 0; m < M_TOK; ++m) {
                uint4 xq0 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * dim + k0));
                const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xq0);
                __nv_bfloat162 ha = __hmul2(x0[0], wb0);
                __nv_bfloat162 hb = __hmul2(x0[1], wb1);
                ha = __hfma2(x0[2], wb2, ha);
                hb = __hfma2(x0[3], wb3, hb);
                p[m] = __hadd2(ha, hb);
            }
            wb0 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.z & 0xFFFFu));
            wb1 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.z >> 16));
            wb2 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.w & 0xFFFFu));
            wb3 = cvt_fp8x2_to_bf16x2((uint16_t)(wv.w >> 16));
            #pragma unroll
            for (int m = 0; m < M_TOK; ++m) {
                uint4 xq1 = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * dim + k0 + 8));
                const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xq1);
                __nv_bfloat162 ha = __hfma2(x1[0], wb0, p[m]);
                __nv_bfloat162 hb = __hmul2(x1[1], wb1);
                ha = __hfma2(x1[2], wb2, ha);
                hb = __hfma2(x1[3], wb3, hb);
                float2 fa = __bfloat1622float2(ha);
                float2 fb = __bfloat1622float2(hb);
                acc[m] += fa.x + fa.y + fb.x + fb.y;
            }
        }
    }

    float sc = (row < local_vocab) ? __ldg(head_s + row) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_TOK; ++m) {
        float val = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            if (row < local_vocab) {
                if (logits_out) logits_out[(size_t)m * local_vocab + row] = val;
                sm_val[m][wid] = val;
                sm_idx[m][wid] = row;
            } else {
                sm_val[m][wid] = -FLT_MAX;
                sm_idx[m][wid] = -1;
            }
        }
    }
    __syncthreads();

    if (wid == 0 && lane < M_TOK) {
        float bv = sm_val[lane][0];
        int32_t bi = sm_idx[lane][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_val[lane][w] > bv) { bv = sm_val[lane][w]; bi = sm_idx[lane][w]; }
        }
        blk_max_val[(size_t)lane * gridDim.x + blockIdx.x] = bv;
        blk_max_idx[(size_t)lane * gridDim.x + blockIdx.x] = bi;
    }
}

extern "C" void v4_fp8_lm_head(
    const void* d_x, const uint8_t* d_head_w, const float* d_head_s,
    float* d_logits, float* d_max_val, int32_t* d_max_idx,
    int B, int local_vocab, int dim, cudaStream_t stream) {
    int warps_per_blk = 8;
    int threads = warps_per_blk * 32;
    int grid = (local_vocab + warps_per_blk - 1) / warps_per_blk;
    ensure_lm_scratch((size_t)12 * grid);

    const __nv_bfloat16* X = (const __nv_bfloat16*)d_x;
    int done = 0;
    while (done < B) {
        int rem = B - done;
        int chunk = (rem >= 5) ? 5 : (rem >= 4 ? 4 : (rem >= 2 ? 2 : 1));
        const __nv_bfloat16* xb = X + (size_t)done * dim;
        float* lb = d_logits ? (d_logits + (size_t)done * local_vocab) : nullptr;
        if (chunk == 5) {
            fp8_lm_head_static_kernel<5><<<grid, threads, 0, stream>>>(
                xb, d_head_w, d_head_s, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 4) {
            fp8_lm_head_static_kernel<4><<<grid, threads, 0, stream>>>(
                xb, d_head_w, d_head_s, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else if (chunk == 2) {
            fp8_lm_head_static_kernel<2><<<grid, threads, 0, stream>>>(
                xb, d_head_w, d_head_s, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        } else {
            fp8_lm_head_static_kernel<1><<<grid, threads, 0, stream>>>(
                xb, d_head_w, d_head_s, lb, g_lm_blk_val, g_lm_blk_idx, local_vocab, dim);
        }
        reduce_argmax_blocks_kernel<<<chunk, 256, 0, stream>>>(
            g_lm_blk_val, g_lm_blk_idx, d_max_val + done, d_max_idx + done, grid);
        done += chunk;
    }
}

// Batched Markov add+argmax across B_SEQ concurrent sequences in ONE single pass over markov_w2!
template <int B_SEQ>
__global__ void dspark_markov_add_batch_kernel(
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    int32_t t0, int32_t t1, int32_t t2, int32_t t3,
    float* __restrict__ logits_base,
    int blk, int step_in_blk,
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    int local_vocab, int rank
) {
    __shared__ __nv_bfloat162 emb2[B_SEQ][128];
    int tid = threadIdx.x;
    int32_t tids[4] = {t0, t1, t2, t3};
    int half_rank = rank >> 1;
    #pragma unroll
    for (int s = 0; s < B_SEQ; ++s) {
        const __nv_bfloat162* e_row2 = reinterpret_cast<const __nv_bfloat162*>(w1 + (size_t)tids[s] * rank);
        if (tid < half_rank) emb2[s][tid] = e_row2[tid];
    }
    __syncthreads();

    int sub_id = tid >> 3;
    int sub_lane = tid & 7;
    int row = blockIdx.x * 32 + sub_id;

    __shared__ float sv[B_SEQ][32];
    __shared__ int32_t si[B_SEQ][32];

    if (row < local_vocab) {
        const uint4* wr = reinterpret_cast<const uint4*>(w2 + (size_t)row * rank);
        int n_vec = rank >> 3;
        float dot[B_SEQ];
        #pragma unroll
        for (int s = 0; s < B_SEQ; ++s) dot[s] = 0.0f;
        for (int v = sub_lane; v < n_vec; v += 8) {
            uint4 wv = __ldg(wr + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            int e_off = v << 2;
            #pragma unroll
            for (int s = 0; s < B_SEQ; ++s) {
                __nv_bfloat162 ha = __hmul2(emb2[s][e_off + 0], wb[0]);
                __nv_bfloat162 hb = __hmul2(emb2[s][e_off + 1], wb[1]);
                ha = __hfma2(emb2[s][e_off + 2], wb[2], ha);
                hb = __hfma2(emb2[s][e_off + 3], wb[3], hb);
                float2 fa = __bfloat1622float2(ha);
                float2 fb = __bfloat1622float2(hb);
                dot[s] += fa.x + fa.y + fb.x + fb.y;
            }
        }
        #pragma unroll
        for (int s = 0; s < B_SEQ; ++s) {
            float d = dot[s];
            d += __shfl_down_sync(0xffffffff, d, 4);
            d += __shfl_down_sync(0xffffffff, d, 2);
            d += __shfl_down_sync(0xffffffff, d, 1);
            if (sub_lane == 0) {
                size_t slot = (size_t)(s * blk + step_in_blk);
                float* lp = logits_base + slot * local_vocab;
                float val = lp[row] + d;
                lp[row] = val;
                sv[s][sub_id] = val;
                si[s][sub_id] = row;
            }
        }
    } else if (sub_lane == 0) {
        #pragma unroll
        for (int s = 0; s < B_SEQ; ++s) {
            sv[s][sub_id] = -FLT_MAX;
            si[s][sub_id] = -1;
        }
    }
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    if (wid < B_SEQ) {
        float v = sv[wid][lane];
        int32_t idx = si[wid][lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, off);
            int32_t oi = __shfl_down_sync(0xffffffff, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            blk_val[(size_t)wid * gridDim.x + blockIdx.x] = v;
            blk_idx[(size_t)wid * gridDim.x + blockIdx.x] = idx;
        }
    }
}

extern "C" void v4_dspark_markov_add_argmax_batch(
    const void* d_markov_w1, const void* d_markov_w2,
    const int32_t* h_tok_ids, float* d_logits_base,
    int blk, int step_in_blk, int B_seq,
    float* d_max_val, int32_t* d_max_idx,
    int local_vocab, int rank, cudaStream_t stream) {
    if (B_seq == 1) {
        v4_dspark_markov_add_argmax(
            d_markov_w1, d_markov_w2, h_tok_ids[0],
            d_logits_base + (size_t)step_in_blk * local_vocab,
            d_max_val, d_max_idx, local_vocab, rank, stream);
        return;
    }
    int grid = (local_vocab + 31) / 32;
    ensure_lm_scratch((size_t)B_seq * grid);
    int32_t t0 = h_tok_ids[0];
    int32_t t1 = (B_seq > 1) ? h_tok_ids[1] : 0;
    int32_t t2 = (B_seq > 2) ? h_tok_ids[2] : 0;
    int32_t t3 = (B_seq > 3) ? h_tok_ids[3] : 0;
    if (B_seq == 2) {
        dspark_markov_add_batch_kernel<2><<<grid, 256, 0, stream>>>(
            (const __nv_bfloat16*)d_markov_w1, (const __nv_bfloat16*)d_markov_w2,
            t0, t1, t2, t3, d_logits_base, blk, step_in_blk,
            g_lm_blk_val, g_lm_blk_idx, local_vocab, rank);
    } else if (B_seq == 4) {
        dspark_markov_add_batch_kernel<4><<<grid, 256, 0, stream>>>(
            (const __nv_bfloat16*)d_markov_w1, (const __nv_bfloat16*)d_markov_w2,
            t0, t1, t2, t3, d_logits_base, blk, step_in_blk,
            g_lm_blk_val, g_lm_blk_idx, local_vocab, rank);
    } else {
        for (int s = 0; s < B_seq; ++s) {
            v4_dspark_markov_add_argmax(
                d_markov_w1, d_markov_w2, h_tok_ids[s],
                d_logits_base + (size_t)(s * blk + step_in_blk) * local_vocab,
                d_max_val + s, d_max_idx + s, local_vocab, rank, stream);
        }
        return;
    }
    reduce_argmax_blocks_kernel<<<B_seq, 256, 0, stream>>>(
        g_lm_blk_val, g_lm_blk_idx, d_max_val, d_max_idx, grid);
}

__global__ void topk_lse_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ inv_temps,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_idxs,
    float* __restrict__ lse_out,
    int local_vocab, int K
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* row = logits + (size_t)b * local_vocab;
    float inv_t = inv_temps ? inv_temps[b] : 1.0f;

    __shared__ float sm_w[8];
    __shared__ float sm_row_max;
    __shared__ float sm_prev_cut;
    __shared__ float sm_cut;
    __shared__ int32_t sm_hist[32];
    __shared__ int32_t sm_cnt;
    __shared__ float sm_cval[1024];
    __shared__ int32_t sm_cidx[1024];
    __shared__ float sm_bval[8];
    __shared__ int32_t sm_bidx[8];

    // Pass 1: exact row max (scaled)
    float lmax = -FLT_MAX;
    for (int i = tid; i < local_vocab; i += 256) {
        float v = row[i] * inv_t;
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, lmax, off);
        if (ov > lmax) lmax = ov;
    }
    if (lane == 0) sm_w[wid] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = sm_w[0];
        for (int w = 1; w < 8; ++w) if (sm_w[w] > m) m = sm_w[w];
        sm_row_max = m;
        sm_cnt = 0;
    }
    if (tid < 32) sm_hist[tid] = 0;
    __syncthreads();
    float rmax = sm_row_max;

    // Pass 2: exact sum_exp + 32-bin histogram over [rmax - 24, rmax]
    float lsum = 0.0f;
    for (int i = tid; i < local_vocab; i += 256) {
        float d = row[i] * inv_t - rmax;
        if (d > -80.0f) lsum += expf(d);
        if (d >= -24.0f) {
            int bin = (int)(-d * (32.0f / 24.0f));
            if (bin < 0) bin = 0;
            if (bin > 31) bin = 31;
            atomicAdd(&sm_hist[bin], 1);
        }
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) sm_w[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += sm_w[w];
        lse_out[b] = rmax + logf(fmaxf(s, 1e-30f));

        int cum = 0;
        int cut_bin = 31;
        for (int bin = 0; bin < 32; ++bin) {
            cum += sm_hist[bin];
            if (cum >= K) { cut_bin = bin; break; }
        }
        sm_prev_cut = (cut_bin == 0) ? (rmax + 1.0f) : (rmax - (float)cut_bin * 0.75f);
        sm_cut = (cum >= K) ? (rmax - (float)(cut_bin + 1) * 0.75f - 1e-4f) : (-FLT_MAX);
    }
    __syncthreads();
    float prev_cut = sm_prev_cut;
    float cut = sm_cut;

    // Pass 3a: collect strictly above prev_cut (guaranteed < K items!)
    for (int i = tid; i < local_vocab; i += 256) {
        float v = row[i] * inv_t;
        if (v > prev_cut) {
            int pos = atomicAdd(&sm_cnt, 1);
            if (pos < 1024) { sm_cval[pos] = v; sm_cidx[pos] = i; }
        }
    }
    __syncthreads();

    // Pass 3b: collect [cut, prev_cut] up to 1024 candidates
    for (int i = tid; i < local_vocab; i += 256) {
        float v = row[i] * inv_t;
        if (v >= cut && v <= prev_cut) {
            int pos = atomicAdd(&sm_cnt, 1);
            if (pos < 1024) { sm_cval[pos] = v; sm_cidx[pos] = i; }
        }
    }
    __syncthreads();

    int n_cand = sm_cnt;
    if (n_cand > 1024) n_cand = 1024;

    // Pass 4: K iterations of parallel block argmax over sm_cval[0..n_cand]
    float* out_v = top_vals + (size_t)b * K;
    int32_t* out_i = top_idxs + (size_t)b * K;
    for (int j = 0; j < K; ++j) {
        float bv = -FLT_MAX;
        int32_t bpos = -1;
        for (int p = tid; p < n_cand; p += 256) {
            float v = sm_cval[p];
            if (v > bv) { bv = v; bpos = p; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t op = __shfl_down_sync(0xffffffff, bpos, off);
            if (ov > bv) { bv = ov; bpos = op; }
        }
        if (lane == 0) { sm_bval[wid] = bv; sm_bidx[wid] = bpos; }
        __syncthreads();
        if (tid == 0) {
            float best_v = sm_bval[0];
            int32_t best_p = sm_bidx[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_bval[w] > best_v) { best_v = sm_bval[w]; best_p = sm_bidx[w]; }
            }
            if (best_p >= 0) {
                out_v[j] = best_v;
                out_i[j] = sm_cidx[best_p];
                sm_cval[best_p] = -FLT_MAX;
            } else {
                out_v[j] = -FLT_MAX;
                out_i[j] = -1;
            }
        }
        __syncthreads();
    }
}

extern "C" void v4_topk_lse_f32(
    const float* d_logits, const float* d_inv_temps,
    float* d_top_vals, int32_t* d_top_idxs, float* d_lse,
    int B, int local_vocab, int K, cudaStream_t stream) {
    if (B <= 0 || K <= 0) return;
    topk_lse_f32_kernel<<<B, 256, 0, stream>>>(d_logits, d_inv_temps, d_top_vals, d_top_idxs, d_lse, local_vocab, K);
}

extern "C" void v4_prealloc_scratch(int max_batch) {
    (void)max_batch;
    ensure_hc_scratch();
    ensure_comp_tmp();
    ensure_gate_scratch();
    ensure_sh_w3_tmp();
    ensure_moe_dedup_scratch();
    ensure_lm_scratch(12 * 8192);
}
