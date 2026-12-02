#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>

__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float fp4(unsigned x) {
    const float levels[8]={0,.5f,1,1.5f,2,3,4,6};
    return (x&8)?-levels[x&7]:levels[x&7];
}
__device__ float fp8(unsigned x) {
    int e=(x>>3)&15, m=x&7;
    float y=e ? ldexpf(1.f+m*.125f,e-7) : ldexpf(float(m),-9);
    return (x&128)?-y:y;
}
__global__ void activation(const float* gate,const float* up,const float* weight,float* out,int count,int width,float limit) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float g=bf(gate[i]),u=bf(up[i]);
    if(limit>0){g=fminf(g,limit);u=fminf(fmaxf(u,-limit),limit);}
    float sig=g>=0 ? 1.f/(1.f+expf(-g)) : expf(g)/(1.f+expf(g));
    // Expert.forward applies the route weight in FP32 before the BF16 cast.
    out[i]=bf(((g*sig)*u)*weight[i/width]);
}
__global__ void projection(const uint8_t* a,const uint8_t* w,const uint8_t* sa,const uint8_t* sw,float* out,int rows,int n,int k) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=rows*n)return;
    int r=idx/n,c=idx%n;
    float total=0;
    for(int block=0;block<k/32;block++){
        float sum=0;
        for(int j=0;j<32;j++){
            int q=block*32+j;
            unsigned packed=w[c*(k/2)+q/2];
            unsigned code=(packed>>((q&1)*4))&15;
            sum += fp8(a[r*k+q])*fp4(code);
        }
        // Reference fp4_gemm scales each 32-element partial sum before accumulation.
        float scaled=sum*ldexpf(1.f,int(sa[r*(k/128)+block/4])-127);
        total += scaled*ldexpf(1.f,int(sw[c*(k/32)+block])-127);
    }
    out[idx]=bf(total);
}
// One row/block of 128 BF16 values. Scales follow act_quant(scale_fmt="ue8m0").
__global__ void quantize(const float* input,uint8_t* output,uint8_t* scales,int blocks) {
    int block=blockIdx.x,j=threadIdx.x;
    __shared__ float maxima[128];
    float x=bf(input[block*128+j]);maxima[j]=fabsf(x);__syncthreads();
    for(int stride=64;stride;stride/=2){if(j<stride)maxima[j]=fmaxf(maxima[j],maxima[j+stride]);__syncthreads();}
    float scaled=fmaxf(maxima[0],1e-4f)*(1.f/448.f);
    int exponent;float fraction=frexpf(scaled,&exponent);
    int power=fraction==.5f ? exponent-1 : exponent;
    float scale=ldexpf(1.f,power);
    float y=fminf(fmaxf(x/scale,-448.f),448.f);
    output[block*128+j]=__nv_cvt_float_to_fp8(y,__NV_SATFINITE,__NV_E4M3);
    if(j==0)scales[block]=uint8_t(power+127);
}
extern "C" int expert_fixture(int mode,const float* gate,const float* up,const float* weight,
 const uint8_t* a,const uint8_t* w,const uint8_t* sa,const uint8_t* sw,
 float* out,int rows,int n,int k,float limit) {
    int count=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&count)!=cudaSuccess || count!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float *dg=nullptr,*du=nullptr,*dr=nullptr,*dout=nullptr;
    uint8_t *da=nullptr,*dw=nullptr,*dsa=nullptr,*dsw=nullptr;
    cudaError_t err=cudaSuccess;
    #define CHECK(op) if((err=(op))!=cudaSuccess)goto cleanup
    CHECK(cudaMalloc(&dout,rows*n*sizeof(float)));
    if(mode==0){
        CHECK(cudaMalloc(&dg,rows*n*sizeof(float)));CHECK(cudaMalloc(&du,rows*n*sizeof(float)));CHECK(cudaMalloc(&dr,rows*sizeof(float)));
        CHECK(cudaMemcpy(dg,gate,rows*n*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(du,up,rows*n*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dr,weight,rows*sizeof(float),cudaMemcpyHostToDevice));
        activation<<<(rows*n+127)/128,128>>>(dg,du,dr,dout,rows*n,n,limit);
    }else{
        CHECK(cudaMalloc(&da,rows*k));CHECK(cudaMalloc(&dw,n*k/2));CHECK(cudaMalloc(&dsa,rows*k/128));CHECK(cudaMalloc(&dsw,n*k/32));
        CHECK(cudaMemcpy(da,a,rows*k,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw,w,n*k/2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dsa,sa,rows*k/128,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dsw,sw,n*k/32,cudaMemcpyHostToDevice));
        projection<<<(rows*n+127)/128,128>>>(da,dw,dsa,dsw,dout,rows,n,k);
    }
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(out,dout,rows*n*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dg);cudaFree(du);cudaFree(dr);cudaFree(dout);cudaFree(da);cudaFree(dw);cudaFree(dsa);cudaFree(dsw);
    return int(err);
}

// Complete synthetic routed expert. w1/w3 use [hidden,dim/2]; w2 uses [dim,hidden/2].
extern "C" int full_expert_fixture(const float* input,const float* weights,
 const uint8_t* w1,const uint8_t* s1,const uint8_t* w3,const uint8_t* s3,
 const uint8_t* w2,const uint8_t* s2,float* output,int rows,int dim,int hidden) {
    int count=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&count)!=cudaSuccess || count!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float *dx=nullptr,*dg=nullptr,*du=nullptr,*dm=nullptr,*dr=nullptr,*dy=nullptr;
    uint8_t *da=nullptr,*dsa=nullptr,*dma=nullptr,*dms=nullptr,*dw1=nullptr,*dw2=nullptr,*dw3=nullptr,*ds1=nullptr,*ds2=nullptr,*ds3=nullptr;
    cudaError_t err=cudaSuccess;
    CHECK(cudaMalloc(&dx,rows*dim*sizeof(float)));CHECK(cudaMalloc(&dg,rows*hidden*sizeof(float)));CHECK(cudaMalloc(&du,rows*hidden*sizeof(float)));
    CHECK(cudaMalloc(&dm,rows*hidden*sizeof(float)));CHECK(cudaMalloc(&dr,rows*sizeof(float)));CHECK(cudaMalloc(&dy,rows*dim*sizeof(float)));
    CHECK(cudaMalloc(&da,rows*dim));CHECK(cudaMalloc(&dsa,rows*dim/128));CHECK(cudaMalloc(&dma,rows*hidden));CHECK(cudaMalloc(&dms,rows*hidden/128));
    CHECK(cudaMalloc(&dw1,hidden*dim/2));CHECK(cudaMalloc(&dw3,hidden*dim/2));CHECK(cudaMalloc(&dw2,dim*hidden/2));
    CHECK(cudaMalloc(&ds1,hidden*dim/32));CHECK(cudaMalloc(&ds3,hidden*dim/32));CHECK(cudaMalloc(&ds2,dim*hidden/32));
    CHECK(cudaMemcpy(dx,input,rows*dim*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dr,weights,rows*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dw1,w1,hidden*dim/2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw3,w3,hidden*dim/2,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw2,w2,dim*hidden/2,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ds1,s1,hidden*dim/32,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds3,s3,hidden*dim/32,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds2,s2,dim*hidden/32,cudaMemcpyHostToDevice));
    quantize<<<rows*dim/128,128>>>(dx,da,dsa,rows*dim/128);
    projection<<<(rows*hidden+127)/128,128>>>(da,dw1,dsa,ds1,dg,rows,hidden,dim);
    projection<<<(rows*hidden+127)/128,128>>>(da,dw3,dsa,ds3,du,rows,hidden,dim);
    activation<<<(rows*hidden+127)/128,128>>>(dg,du,dr,dm,rows*hidden,hidden,10.f);
    quantize<<<rows*hidden/128,128>>>(dm,dma,dms,rows*hidden/128);
    projection<<<(rows*dim+127)/128,128>>>(dma,dw2,dms,ds2,dy,rows,dim,hidden);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(output,dy,rows*dim*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dx);cudaFree(dg);cudaFree(du);cudaFree(dm);cudaFree(dr);cudaFree(dy);cudaFree(da);cudaFree(dsa);cudaFree(dma);cudaFree(dms);
    cudaFree(dw1);cudaFree(dw2);cudaFree(dw3);cudaFree(ds1);cudaFree(ds2);cudaFree(ds3);
    return int(err);
}
extern "C" int quant_fixture(const float* input,uint8_t* output,uint8_t* scales,int count) {
    int devices=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float* dx=nullptr;uint8_t *dy=nullptr,*ds=nullptr;cudaError_t err=cudaSuccess;
    CHECK(cudaMalloc(&dx,count*sizeof(float)));CHECK(cudaMalloc(&dy,count));CHECK(cudaMalloc(&ds,count/128));
    CHECK(cudaMemcpy(dx,input,count*sizeof(float),cudaMemcpyHostToDevice));
    quantize<<<count/128,128>>>(dx,dy,ds,count/128);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(output,dy,count,cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(scales,ds,count/128,cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dx);cudaFree(dy);cudaFree(ds);return int(err);
}

