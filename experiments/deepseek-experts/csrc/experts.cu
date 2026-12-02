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

// Shared expert uses E4M3 weights with 128x128 E8M0 scales, unlike routed FP4.
__global__ void shared_projection(const uint8_t* a,const uint8_t* w,const uint8_t* sa,const uint8_t* sw,float* out,int rows,int n,int k) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=rows*n)return;
    int r=idx/n,c=idx%n;float total=0;
    for(int block=0;block<k/128;block++){
        float sum=0;
        for(int j=0;j<128;j++){int q=block*128+j;sum+=fp8(a[r*k+q])*fp8(w[c*k+q]);}
        float scale=ldexpf(1.f,int(sa[r*(k/128)+block])-127)*ldexpf(1.f,int(sw[(c/128)*(k/128)+block])-127);
        total+=sum*scale;
    }
    out[idx]=bf(total);
}
extern "C" int shared_expert_fixture(const float* input,const uint8_t* w1,const uint8_t* s1,
 const uint8_t* w3,const uint8_t* s3,const uint8_t* w2,const uint8_t* s2,float* output,int rows,int dim,int hidden) {
    int count=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&count)!=cudaSuccess || count!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float *dx=nullptr,*dg=nullptr,*du=nullptr,*dm=nullptr,*dr=nullptr,*dy=nullptr;
    uint8_t *da=nullptr,*dsa=nullptr,*dma=nullptr,*dms=nullptr,*dw1=nullptr,*dw2=nullptr,*dw3=nullptr,*ds1=nullptr,*ds2=nullptr,*ds3=nullptr;
    cudaError_t err=cudaSuccess;
    const int scales=hidden*dim/(128*128);
    CHECK(cudaMalloc(&dx,rows*dim*sizeof(float)));CHECK(cudaMalloc(&dg,rows*hidden*sizeof(float)));CHECK(cudaMalloc(&du,rows*hidden*sizeof(float)));
    CHECK(cudaMalloc(&dm,rows*hidden*sizeof(float)));CHECK(cudaMalloc(&dr,rows*sizeof(float)));CHECK(cudaMalloc(&dy,rows*dim*sizeof(float)));
    CHECK(cudaMalloc(&da,rows*dim));CHECK(cudaMalloc(&dsa,rows*dim/128));CHECK(cudaMalloc(&dma,rows*hidden));CHECK(cudaMalloc(&dms,rows*hidden/128));
    CHECK(cudaMalloc(&dw1,hidden*dim));CHECK(cudaMalloc(&dw3,hidden*dim));CHECK(cudaMalloc(&dw2,dim*hidden));
    CHECK(cudaMalloc(&ds1,scales));CHECK(cudaMalloc(&ds3,scales));CHECK(cudaMalloc(&ds2,scales));
    CHECK(cudaMemcpy(dx,input,rows*dim*sizeof(float),cudaMemcpyHostToDevice));
    // Shared expert has no route weighting. Reuse the activation with an exact unit multiplier.
    {float unit[8]={1,1,1,1,1,1,1,1};CHECK(cudaMemcpy(dr,unit,rows*sizeof(float),cudaMemcpyHostToDevice));}
    CHECK(cudaMemcpy(dw1,w1,hidden*dim,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw3,w3,hidden*dim,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw2,w2,dim*hidden,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ds1,s1,scales,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds3,s3,scales,cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds2,s2,scales,cudaMemcpyHostToDevice));
    quantize<<<rows*dim/128,128>>>(dx,da,dsa,rows*dim/128);
    shared_projection<<<(rows*hidden+127)/128,128>>>(da,dw1,dsa,ds1,dg,rows,hidden,dim);
    shared_projection<<<(rows*hidden+127)/128,128>>>(da,dw3,dsa,ds3,du,rows,hidden,dim);
    activation<<<(rows*hidden+127)/128,128>>>(dg,du,dr,dm,rows*hidden,hidden,10.f);
    quantize<<<rows*hidden/128,128>>>(dm,dma,dms,rows*hidden/128);
    shared_projection<<<(rows*dim+127)/128,128>>>(dma,dw2,dms,ds2,dy,rows,dim,hidden);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(output,dy,rows*dim*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dx);cudaFree(dg);cudaFree(du);cudaFree(dm);cudaFree(dr);cudaFree(dy);cudaFree(da);cudaFree(dsa);cudaFree(dma);cudaFree(dms);
    cudaFree(dw1);cudaFree(dw2);cudaFree(dw3);cudaFree(ds1);cudaFree(ds2);cudaFree(ds3);return int(err);
}
__global__ void moe_sum(const float* parts,const float* shared,float* routed,float* output,int experts,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    float sum=0;for(int e=0;e<experts;e++)sum+=parts[e*count+i];
    routed[i]=sum;output[i]=bf(sum+shared[i]);
}
extern "C" int moe_sum_fixture(const float* parts,const float* shared,float* routed,float* output,int experts,int count) {
    int devices=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float *dp=nullptr,*ds=nullptr,*dr=nullptr,*dy=nullptr;cudaError_t err=cudaSuccess;
    CHECK(cudaMalloc(&dp,experts*count*sizeof(float)));CHECK(cudaMalloc(&ds,count*sizeof(float)));
    CHECK(cudaMalloc(&dr,count*sizeof(float)));CHECK(cudaMalloc(&dy,count*sizeof(float)));
    CHECK(cudaMemcpy(dp,parts,experts*count*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds,shared,count*sizeof(float),cudaMemcpyHostToDevice));
    moe_sum<<<(count+127)/128,128>>>(dp,ds,dr,dy,experts,count);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(routed,dr,count*sizeof(float),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(output,dy,count*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dp);cudaFree(ds);cudaFree(dr);cudaFree(dy);return int(err);
}
__global__ void router_projection(const float* x,const float* w,float* logits,int rows,int dim) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=rows*256)return;
    int r=idx/256,e=idx%256;float sum=0;
    for(int k=0;k<dim;k++)sum+=bf(x[r*dim+k])*bf(w[e*dim+k]);
    logits[idx]=sum;
}
__global__ void router_select(const float* logits,const float* bias,const int32_t* hash_ids,int32_t* ids,float* weights,int hash) {
    int row=blockIdx.x;if(threadIdx.x)return;
    float scores[256],selection[256];
    for(int e=0;e<256;e++){float x=logits[row*256+e];scores[e]=sqrtf(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));selection[e]=scores[e]+bias[e];}
    float sum=0,chosen[6];
    for(int k=0;k<6;k++){
        int id;
        if(hash)id=hash_ids[row*6+k];
        else{float best=-INFINITY;id=0;for(int e=0;e<256;e++)if(selection[e]>best){best=selection[e];id=e;}selection[id]=-INFINITY;}
        ids[row*6+k]=id;chosen[k]=scores[id];sum+=chosen[k];
    }
    for(int k=0;k<6;k++)weights[row*6+k]=chosen[k]*(1.5f/sum);
}
extern "C" int gate_fixture(const float* input,const float* weight,const float* bias,const int32_t* hash_ids,
 float* logits,int32_t* ids,float* weights,int rows,int dim,int hash) {
    int devices=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float *dx=nullptr,*dw=nullptr,*db=nullptr,*dl=nullptr,*dr=nullptr;int32_t *dh=nullptr,*di=nullptr;cudaError_t err=cudaSuccess;
    CHECK(cudaMalloc(&dx,rows*dim*sizeof(float)));CHECK(cudaMalloc(&dw,256*dim*sizeof(float)));CHECK(cudaMalloc(&db,256*sizeof(float)));
    CHECK(cudaMalloc(&dl,rows*256*sizeof(float)));CHECK(cudaMalloc(&dr,rows*6*sizeof(float)));CHECK(cudaMalloc(&di,rows*6*sizeof(int32_t)));CHECK(cudaMalloc(&dh,rows*6*sizeof(int32_t)));
    CHECK(cudaMemcpy(dx,input,rows*dim*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw,weight,256*dim*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(db,bias,256*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dh,hash_ids,rows*6*sizeof(int32_t),cudaMemcpyHostToDevice));
    router_projection<<<(rows*256+127)/128,128>>>(dx,dw,dl,rows,dim);
    router_select<<<rows,1>>>(dl,db,dh,di,dr,hash);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(logits,dl,rows*256*sizeof(float),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(ids,di,rows*6*sizeof(int32_t),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(weights,dr,rows*6*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dx);cudaFree(dw);cudaFree(db);cudaFree(dl);cudaFree(dr);cudaFree(dh);cudaFree(di);return int(err);
}
