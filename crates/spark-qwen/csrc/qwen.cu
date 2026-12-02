// Adapted from upstream qwen3-embed/csrc/embed_kernels.cu.
// FP16 GB10 generation kernels; no GB300 instructions or ATS tiering.
#include <stddef.h>
#include <stdint.h>
typedef void* sq_stream_t;
typedef void* sq_cublas_t;

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" {

int sq_cuda_set_device(int dev) { return static_cast<int>(cudaSetDevice(dev)); }
int sq_cuda_mem_info(size_t* free_b, size_t* total_b) {
    return static_cast<int>(cudaMemGetInfo(free_b, total_b));
}
int sq_cuda_malloc(void** ptr, size_t bytes) { return static_cast<int>(cudaMalloc(ptr, bytes)); }
int sq_cuda_free(void* ptr) { return static_cast<int>(cudaFree(ptr)); }
int sq_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, sq_stream_t st) {
    auto e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(st));
    return static_cast<int>(e == cudaSuccess ? cudaStreamSynchronize(static_cast<cudaStream_t>(st)) : e);
}
int sq_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, sq_stream_t st) {
    auto e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(st));
    return static_cast<int>(e == cudaSuccess ? cudaStreamSynchronize(static_cast<cudaStream_t>(st)) : e);
}
int sq_stream_create(sq_stream_t* st) {
    cudaStream_t s = nullptr;
    auto err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    *st = static_cast<sq_stream_t>(s);
    return static_cast<int>(err);
}
int sq_stream_sync(sq_stream_t st) {
    return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(st)));
}
int sq_graph_begin(sq_stream_t st) {
    return int(cudaStreamBeginCapture(static_cast<cudaStream_t>(st),cudaStreamCaptureModeThreadLocal));
}
int sq_graph_end(sq_stream_t st,void** out) {
    cudaGraph_t graph=nullptr;
    auto err=cudaStreamEndCapture(static_cast<cudaStream_t>(st),&graph);
    if(err!=cudaSuccess) return int(err);
    cudaGraphExec_t exec=nullptr;
    err=cudaGraphInstantiate(&exec,graph,0);
    cudaGraphDestroy(graph);
    if(err==cudaSuccess) *out=static_cast<void*>(exec);
    return int(err);
}
int sq_graph_launch(void* graph,sq_stream_t st) {
    return int(cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph),static_cast<cudaStream_t>(st)));
}
int sq_graph_destroy(void* graph) {
    return int(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph)));
}
int sq_stream_destroy(sq_stream_t st) {
    return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(st)));
}

int sq_cublas_create(sq_cublas_t* h, sq_stream_t st) {
    cublasHandle_t handle = nullptr;
    auto err = cublasCreate(&handle);
    if (err != CUBLAS_STATUS_SUCCESS) return static_cast<int>(err);
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    err = cublasSetStream(handle, static_cast<cudaStream_t>(st));
    *h = static_cast<sq_cublas_t>(handle);
    return static_cast<int>(err);
}
int sq_cublas_destroy(sq_cublas_t h) {
    return static_cast<int>(cublasDestroy(static_cast<cublasHandle_t>(h)));
}

// C[m, n] = A[m, k] * B[n, k]^T (all row-major FP16, FP32 accumulation)
int sq_gemm_f16(
    sq_cublas_t h,
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* c,
    int m, int n, int k) {
    if (m <= 0 || n <= 0 || k <= 0) return 0;
    float alpha = 1.0f, beta = 0.0f;
    return static_cast<int>(cublasGemmEx(
        static_cast<cublasHandle_t>(h),
        CUBLAS_OP_T, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        b, CUDA_R_16F, k,
        a, CUDA_R_16F, k,
        &beta,
        c, CUDA_R_16F, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // extern "C"

__device__ __forceinline__ float f16_to_f32(uint16_t x) {
    return __half2float(*reinterpret_cast<const __half*>(&x));
}
__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    __half b = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__global__ void rmsnorm_f16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y,
    int d, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const uint16_t* xr = x + static_cast<size_t>(row) * d;
    uint16_t* yr = y + static_cast<size_t>(row) * d;

    float s = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        float v = f16_to_f32(xr[i]);
        s += v * v;
    }
    s = warp_sum(s);
    __shared__ float sw[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sw[0] = rsqrtf(v / static_cast<float>(d) + eps);
    }
    __syncthreads();
    float inv = sw[0];
    for (int i = tid; i < d; i += blockDim.x) {
        float v = f16_to_f32(f32_to_f16(f16_to_f32(xr[i]) * inv)) * f16_to_f32(w[i]);
        yr[i] = f32_to_f16(v);
    }
}

extern "C" int sq_rmsnorm_f16(
    const uint16_t* x, const uint16_t* w, uint16_t* y,
    int rows, int d, float eps, sq_stream_t st) {
    if (rows <= 0) return 0;
    rmsnorm_f16_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(st)>>>(x, w, y, d, eps);
    return static_cast<int>(cudaGetLastError());
}

__global__ void swiglu_packed_f16_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t* __restrict__ out,
    int rows, int inter) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(rows) * inter;
    if (idx >= total) return;
    int r = static_cast<int>(idx / inter);
    int c = static_cast<int>(idx % inter);
    const uint16_t* row = gate_up + static_cast<size_t>(r) * (2 * inter);
    float g = f16_to_f32(row[c]);
    float u = f16_to_f32(row[inter + c]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = f32_to_f16(f16_to_f32(f32_to_f16(silu)) * u);
}

extern "C" int sq_swiglu_packed_f16(
    const uint16_t* gate_up, uint16_t* out,
    int rows, int inter, sq_stream_t st) {
    size_t total = static_cast<size_t>(rows) * inter;
    if (total == 0) return 0;
    int blocks = static_cast<int>((total + 255) / 256);
    swiglu_packed_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(
        gate_up, out, rows, inter);
    return static_cast<int>(cudaGetLastError());
}

__global__ void residual_add_f16_kernel(
    uint16_t* __restrict__ dst,
    const uint16_t* __restrict__ src,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = f32_to_f16(f16_to_f32(dst[i]) + f16_to_f32(src[i]));
    }
}

extern "C" int sq_residual_add_f16(
    uint16_t* dst, const uint16_t* src, size_t n, sq_stream_t st) {
    if (n == 0) return 0;
    int blocks = static_cast<int>((n + 255) / 256);
    residual_add_f16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(st)>>>(dst, src, n);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int sq_device_info(int* major, int* minor, size_t* free_b, size_t* total_b) {
    int count=0; auto err=cudaGetDeviceCount(&count);
    if(err!=cudaSuccess) return int(err);
    // One visible GB10 per process. Do not silently choose among devices.
    if(count!=1) return -1;
    cudaDeviceProp p; err=cudaGetDeviceProperties(&p,0); if(err!=cudaSuccess) return int(err);
    *major=p.major; *minor=p.minor;
    if(p.major!=12 || p.minor!=1) return -2;
    err=cudaSetDevice(0); if(err!=cudaSuccess) return int(err);
    return int(cudaMemGetInfo(free_b,total_b));
}

// Each request owns [capacity, nkv, 128] K and V storage for each layer.
// Equal-length requests advance together. No cache sharing or eviction in this baseline.
__global__ void qk_cache_kernel(uint16_t* qkv, const uint16_t* qw, const uint16_t* kw,
    uint16_t* kc, uint16_t* vc, int pos, int cap, int nq, int nkv, float theta, const uint32_t* current_pos = nullptr) {
    if (current_pos) pos = int(*current_pos);
    int h=blockIdx.x, b=blockIdx.y, t=threadIdx.x;
    int stride=(nq+2*nkv)*128;
    uint16_t* x=qkv+b*stride+h*128;
    const uint16_t* w=h<nq?qw:kw;
    float a=f16_to_f32(x[t]), z=f16_to_f32(x[t+64]);
    float sq=warp_sum(a*a+z*z);
    __shared__ float sums[2];
    if((t&31)==0) sums[t>>5]=sq;
    __syncthreads();
    float inv=rsqrtf((sums[0]+sums[1])/128.f+1e-6f);
    // Qwen normalizes in F32, casts, multiplies norm weight, then applies RoPE.
    a=f16_to_f32(f32_to_f16(f16_to_f32(f32_to_f16(a*inv))*f16_to_f32(w[t])));
    z=f16_to_f32(f32_to_f16(f16_to_f32(f32_to_f16(z*inv))*f16_to_f32(w[t+64])));
    float angle=pos/powf(theta,float(t)/64.f);
    // Reference uses tables cast to the activation dtype.
    float c=f16_to_f32(f32_to_f16(cosf(angle))), s=f16_to_f32(f32_to_f16(sinf(angle)));
    // Preserve separate FP16 multiplication/addition rounding as the eager reference does.
    uint16_t r0=f32_to_f16(f16_to_f32(f32_to_f16(a*c))-f16_to_f32(f32_to_f16(z*s)));
    uint16_t r1=f32_to_f16(f16_to_f32(f32_to_f16(z*c))+f16_to_f32(f32_to_f16(a*s)));
    x[t]=r0; x[t+64]=r1;
    if(h>=nq) {
        size_t off=((size_t(b)*cap+pos)*nkv+(h-nq))*128;
        kc[off+t]=r0; kc[off+t+64]=r1;
        const uint16_t* v=qkv+b*stride+(nq+nkv+h-nq)*128;
        vc[off+t]=v[t]; vc[off+t+64]=v[t+64];
    }
}
extern "C" int sq_qk_cache(uint16_t* qkv,const uint16_t* qw,const uint16_t* kw,
    uint16_t* kc,uint16_t* vc,int b,int pos,int cap,int nq,int nkv, float theta, sq_stream_t st) {
    qk_cache_kernel<<<dim3(nq+nkv,b),64,0,static_cast<cudaStream_t>(st)>>>(qkv,qw,kw,kc,vc,pos,cap,nq,nkv,theta);
    return int(cudaGetLastError());
}
extern "C" int sq_qk_cache_position(uint16_t* qkv,const uint16_t* qw,const uint16_t* kw,
    uint16_t* kc,uint16_t* vc,int b,const uint32_t* pos,int cap,int nq,int nkv, float theta, sq_stream_t st) {
    qk_cache_kernel<<<dim3(nq+nkv,b),64,0,static_cast<cudaStream_t>(st)>>>(qkv,qw,kw,kc,vc,0,cap,nq,nkv,theta,pos);
    return int(cudaGetLastError());
}
__global__ void cache_attention_kernel(const uint16_t* qkv,const uint16_t* kc,const uint16_t* vc,
    uint16_t* out,int pos,int cap,int nq,int nkv,const uint32_t* current_pos = nullptr) {
    if (current_pos) pos = int(*current_pos);
    int h=blockIdx.x,b=blockIdx.y,lane=threadIdx.x,kvh=h/(nq/nkv);
    const uint16_t* q=qkv+(size_t(b)*(nq+2*nkv)+h)*128;
    float v[4],acc[4]={0,0,0,0};
    for(int j=0;j<4;j++) v[j]=f16_to_f32(q[lane+j*32]);
    float m=-INFINITY,den=0;
    for(int t=0;t<=pos;t++) {
        size_t off=((size_t(b)*cap+t)*nkv+kvh)*128+lane;
        float dot=0; for(int j=0;j<4;j++) dot+=v[j]*f16_to_f32(kc[off+j*32]);
        dot=warp_sum(dot)*rsqrtf(128.f);
        float nm=fmaxf(m,dot), old=expf(m-nm),p=expf(dot-nm);
        den=den*old+p;
        for(int j=0;j<4;j++) acc[j]=acc[j]*old+p*f16_to_f32(vc[off+j*32]);
        m=nm;
    }
    for(int j=0;j<4;j++) out[(size_t(b)*nq+h)*128+lane+j*32]=f32_to_f16(acc[j]/den);
}
extern "C" int sq_attention(const uint16_t* qkv,const uint16_t* kc,const uint16_t* vc,
    uint16_t* out,int b,int pos,int cap,int nq,int nkv,sq_stream_t st) {
    cache_attention_kernel<<<dim3(nq,b),32,0,static_cast<cudaStream_t>(st)>>>(qkv,kc,vc,out,pos,cap,nq,nkv);
    return int(cudaGetLastError());
}
extern "C" int sq_attention_position(const uint16_t* qkv,const uint16_t* kc,const uint16_t* vc,
    uint16_t* out,int b,const uint32_t* pos,int cap,int nq,int nkv,sq_stream_t st) {
    cache_attention_kernel<<<dim3(nq,b),32,0,static_cast<cudaStream_t>(st)>>>(qkv,kc,vc,out,0,cap,nq,nkv,pos);
    return int(cudaGetLastError());
}
// Last projection accumulates to F32, as required by the FP16 Qwen comparison.
extern "C" int sq_logits(sq_cublas_t h,const uint16_t* a,const uint16_t* w,float* c,int m,int n,int k) {
    float alpha=1,beta=0;
    return int(cublasGemmEx(static_cast<cublasHandle_t>(h),CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,
        &alpha,w,CUDA_R_16F,k,a,CUDA_R_16F,k,&beta,c,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// Exact greedy selection over F32 logits. Ties choose the smallest token ID.
// Any nonfinite input poisons the whole row, matching the host-side contract.
__device__ void select_reduce(float &score, unsigned &id, unsigned &bad) {
    for (int d=16;d;d/=2) {
        float other=__shfl_down_sync(0xffffffff,score,d);
        unsigned oi=__shfl_down_sync(0xffffffff,id,d);
        bad |= __shfl_down_sync(0xffffffff,bad,d);
        if (other>score || (other==score && oi<id)) { score=other;id=oi; }
    }
}
__global__ void select_partial(const float* x,float* scores,unsigned* ids,int cols,int parts) {
    int row=blockIdx.y,part=blockIdx.x,t=threadIdx.x;
    float best=-INFINITY; unsigned id=0xffffffff,bad=0;
    for (int k=part*1024+t;k<cols && k<(part+1)*1024;k+=256) {
        float v=x[(size_t)row*cols+k];bad |= !isfinite(v);
        if(v>best || (v==best && unsigned(k)<id)) {best=v;id=k;}
    }
    select_reduce(best,id,bad);
    __shared__ float sv[8];__shared__ unsigned si[8],sb[8];
    if((t&31)==0) {sv[t/32]=best;si[t/32]=id;sb[t/32]=bad;}
    __syncthreads();
    if(t<32) {
        best=t<8?sv[t]:-INFINITY;id=t<8?si[t]:0xffffffff;bad=t<8?sb[t]:0;
        select_reduce(best,id,bad);
        if(t==0) {scores[row*parts+part]=best;ids[row*parts+part]=bad?0xffffffff:id;}
    }
}
__global__ void select_final(const float* scores,const unsigned* ids,unsigned* out,int parts) {
    int row=blockIdx.x,t=threadIdx.x;float best=-INFINITY;unsigned id=0xffffffff,bad=0;
    for(int k=t;k<parts;k+=256) {
        unsigned oi=ids[row*parts+k];float v=scores[row*parts+k];bad |= oi==0xffffffff;
        if(v>best || (v==best && oi<id)) {best=v;id=oi;}
    }
    select_reduce(best,id,bad);
    __shared__ float sv[8];__shared__ unsigned si[8],sb[8];
    if((t&31)==0) {sv[t/32]=best;si[t/32]=id;sb[t/32]=bad;}
    __syncthreads();
    if(t<32) {
        best=t<8?sv[t]:-INFINITY;id=t<8?si[t]:0xffffffff;bad=t<8?sb[t]:0;
        select_reduce(best,id,bad);if(t==0) out[row]=bad?0xffffffff:id;
    }
}
extern "C" int sq_argmax_f32(const float* x,float* scores,unsigned* ids,unsigned* out,int rows,int cols,sq_stream_t st) {
    if(rows<1 || rows>8 || cols<1) return -1;
    int parts=(cols+1023)/1024;auto stream=static_cast<cudaStream_t>(st);
    select_partial<<<dim3(parts,rows),256,0,stream>>>(x,scores,ids,cols,parts);
    auto err=cudaGetLastError();if(err!=cudaSuccess)return int(err);
    select_final<<<rows,256,0,stream>>>(scores,ids,out,parts);return int(cudaGetLastError());
}
