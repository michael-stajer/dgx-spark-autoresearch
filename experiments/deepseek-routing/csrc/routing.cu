#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
__device__ __forceinline__ float sqrt_softplus(float x) {
    // Stable softplus: preserve small nonzero scores for negative logits.
    float sp = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
    return sqrtf(sp);
}

__global__ void moe_gate_topk_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    int n_experts,
    int topk,
    float route_scale) {
    int tok = blockIdx.x;
    int lane = threadIdx.x;
    if (lane >= 32) return;
    const float* row = logits_f32 + static_cast<size_t>(tok) * n_experts;

    float reg_sc[16];
    float reg_bi[16];
    int n_local = 0;
    for (int e = lane; e < n_experts; e += 32) {
        float sc = sqrt_softplus(row[e]);
        reg_sc[n_local] = sc;
        reg_bi[n_local] = sc + bias_f32[e];
        ++n_local;
    }

    int32_t chosen_idx[8];
    float chosen_w[8];
    float sum_w = 0.0f;

    for (int k = 0; k < topk; ++k) {
        float best_v = -INFINITY;
        int best_e = 0;
        int best_li = -1;
        for (int i = 0; i < n_local; ++i) {
            if (reg_bi[i] > best_v) {
                best_v = reg_bi[i];
                best_e = lane + i * 32;
                best_li = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        float w_val = 0.0f;
        if ((best_e & 31) == lane && best_li >= 0 && (lane + best_li * 32) == best_e) {
            w_val = reg_sc[best_li];
            reg_bi[best_li] = -INFINITY;
        }
        w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
        chosen_idx[k] = best_e;
        chosen_w[k] = w_val;
        sum_w += w_val;
    }

    if (lane < topk) {
        float inv = (topk > 1) ? (route_scale / sum_w) : route_scale;
        out_indices[static_cast<size_t>(tok) * topk + lane] = chosen_idx[lane];
        out_weights[static_cast<size_t>(tok) * topk + lane] = chosen_w[lane] * inv;
    }
}

__global__ void moe_gate_topk_256_6_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    float* __restrict__ out_weights,
    int32_t* __restrict__ out_indices,
    float route_scale) {
    int tok = blockIdx.x;
    int lane = threadIdx.x;
    const float* row = logits_f32 + static_cast<size_t>(tok) * 256;

    float reg_x[8];
    float reg_b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 32;
        reg_x[i] = __ldg(row + e);
        reg_b[i] = __ldg(bias_f32 + e);
    }

    float reg_sc[8];
    float reg_bi[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sc = sqrt_softplus(reg_x[i]);
        reg_sc[i] = sc;
        reg_bi[i] = sc + reg_b[i];
    }

    __shared__ int32_t s_idx[6];
    __shared__ float s_w[6];
    float sum_w = 0.0f;

#pragma unroll
    for (int k = 0; k < 6; ++k) {
        float best_v = -INFINITY;
        int best_e = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (reg_bi[i] > best_v) {
                best_v = reg_bi[i];
                best_e = lane + i * 32;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        float w_val = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((lane + i * 32) == best_e) {
                w_val = reg_sc[i];
                reg_bi[i] = -INFINITY;
            }
        }
        w_val = __shfl_sync(0xFFFFFFFFu, w_val, best_e & 31);
        if (lane == 0) {
            s_idx[k] = best_e;
            s_w[k] = w_val;
        }
        sum_w += w_val;
    }
    __syncwarp();
    if (lane < 6) {
        float inv = route_scale / sum_w;
        out_indices[static_cast<size_t>(tok) * 6 + lane] = s_idx[lane];
        out_weights[static_cast<size_t>(tok) * 6 + lane] = s_w[lane] * inv;
    }
}


__global__ void hash_route(const float* x,const int32_t* ids,float* w,int32_t* out,int n) {
 int row=blockIdx.x;
 if(threadIdx.x) return;
 float values[6],sum=0;
 for(int k=0;k<6;k++){int e=ids[row*6+k];values[k]=sqrt_softplus(x[row*n+e]);sum+=values[k];}
 for(int k=0;k<6;k++){out[row*6+k]=ids[row*6+k];w[row*6+k]=values[k]*(1.5f/sum);}
}
static void launch(int mode,const float* x,const float* bias,const int32_t* ids,float* weights,int32_t* out,int rows) {
 if(mode==0) moe_gate_topk_kernel<<<rows,32>>>(x,bias,weights,out,256,6,1.5f);
 else if(mode==1) moe_gate_topk_256_6_kernel<<<rows,32>>>(x,bias,weights,out,1.5f);
 else hash_route<<<rows,32>>>(x,ids,weights,out,256);
}
extern "C" int route_fixture(int mode,const float* x,const float* bias,const int32_t* ids,float* weights,int32_t* out,int rows,float* us) {
 int count=0;cudaDeviceProp prop{};
 if(cudaGetDeviceCount(&count)!=cudaSuccess || count!=1) return -1;
 if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1) return -2;
 if(rows<1 || rows>8 || mode<0 || mode>2) return -3;
 if(mode==2)for(int i=0;i<rows*6;i++)if(ids[i]<0 || ids[i]>=256)return -4;
 float *dx=nullptr,*db=nullptr,*dw=nullptr;int32_t *di=nullptr,*dout=nullptr;
 cudaEvent_t start=nullptr,end=nullptr;
 cudaError_t err=cudaSuccess;
 #define CHECK(op) if((err=(op))!=cudaSuccess)goto cleanup
 CHECK(cudaMalloc(&dx,rows*256*sizeof(float)));CHECK(cudaMalloc(&db,256*sizeof(float)));
 CHECK(cudaMalloc(&di,rows*6*sizeof(int32_t)));CHECK(cudaMalloc(&dw,rows*6*sizeof(float)));CHECK(cudaMalloc(&dout,rows*6*sizeof(int32_t)));
 CHECK(cudaMemcpy(dx,x,rows*256*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(db,bias,256*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(di,ids,rows*6*sizeof(int32_t),cudaMemcpyHostToDevice));
 for(int i=0;i<20;i++)launch(mode,dx,db,di,dw,dout,rows);
 CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&end));CHECK(cudaEventRecord(start));
 for(int i=0;i<1000;i++)launch(mode,dx,db,di,dw,dout,rows);
 CHECK(cudaGetLastError());CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));CHECK(cudaEventElapsedTime(us,start,end));
 // Milliseconds / 1000 launches * 1000 = microseconds per launch.
 CHECK(cudaMemcpy(weights,dw,rows*6*sizeof(float),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(out,dout,rows*6*sizeof(int32_t),cudaMemcpyDeviceToHost));
 cleanup:
 if(start)cudaEventDestroy(start);if(end)cudaEventDestroy(end);
 cudaFree(dx);cudaFree(db);cudaFree(di);cudaFree(dw);cudaFree(dout);
 return (int)err;
}
