#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cmath>
#include <cstdint>
#ifdef SPARK_RESIDENT_ENABLED
static size_t native_borrow_calls=0, native_borrow_bytes=0;
extern "C" void spark_resident_stats(size_t* calls,size_t* bytes) {*calls=native_borrow_calls;*bytes=native_borrow_bytes;}
extern "C" int spark_resident_alloc(size_t bytes, void** out) {
 int count=0; cudaDeviceProp p{};
 if(cudaGetDeviceCount(&count)!=cudaSuccess || count!=1)return -1;
 if(cudaGetDeviceProperties(&p,0)!=cudaSuccess || p.major!=12 || p.minor!=1 || !p.managedMemory)return -2;
 return int(cudaMallocManaged(out,bytes,cudaMemAttachGlobal));
}
extern "C" int spark_resident_free(void* p) { return int(cudaFree(p)); }
static bool native_managed(const void* p) {
 if(!p)return false;
 cudaPointerAttributes a{};
 cudaError_t e=cudaPointerGetAttributes(&a,p);
 if(e!=cudaSuccess){cudaGetLastError();return false;}
 return a.type==cudaMemoryTypeManaged;
}
static cudaError_t native_bind(uint8_t** dst,const uint8_t* src,size_t n) {
 if(native_managed(src)){++native_borrow_calls;native_borrow_bytes+=n;*dst=const_cast<uint8_t*>(src);return cudaSuccess;}
 cudaError_t e=cudaMalloc(dst,n);if(e!=cudaSuccess)return e;
 return cudaMemcpy(*dst,src,n,cudaMemcpyHostToDevice);
}
static void native_release(void* p) { if(p && !native_managed(p))cudaFree(p); }
#else
static cudaError_t native_bind(uint8_t** dst,const uint8_t* src,size_t n) {
 cudaError_t e=cudaMalloc(dst,n);if(e!=cudaSuccess)return e;
 return cudaMemcpy(*dst,src,n,cudaMemcpyHostToDevice);
}
static void native_release(void* p) { cudaFree(p); }
#endif


__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ float fp4(unsigned x) {
    return __half2float(__nv_cvt_fp4_to_halfraw(static_cast<__nv_fp4_storage_t>(x),__NV_E2M1));
}
__device__ float fp8(unsigned x) {
    return __half2float(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(x),__NV_E4M3));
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
    
    
    CHECK(cudaMemcpy(dx,input,rows*dim*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dr,weights,rows*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(native_bind(&dw1,w1,hidden*dim/2));CHECK(native_bind(&dw3,w3,hidden*dim/2));CHECK(native_bind(&dw2,w2,dim*hidden/2));
    CHECK(native_bind(&ds1,s1,hidden*dim/32));CHECK(native_bind(&ds3,s3,hidden*dim/32));CHECK(native_bind(&ds2,s2,dim*hidden/32));
    quantize<<<rows*dim/128,128>>>(dx,da,dsa,rows*dim/128);
    projection<<<(rows*hidden+127)/128,128>>>(da,dw1,dsa,ds1,dg,rows,hidden,dim);
    projection<<<(rows*hidden+127)/128,128>>>(da,dw3,dsa,ds3,du,rows,hidden,dim);
    activation<<<(rows*hidden+127)/128,128>>>(dg,du,dr,dm,rows*hidden,hidden,10.f);
    quantize<<<rows*hidden/128,128>>>(dm,dma,dms,rows*hidden/128);
    projection<<<(rows*dim+127)/128,128>>>(dma,dw2,dms,ds2,dy,rows,dim,hidden);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(output,dy,rows*dim*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dx);cudaFree(dg);cudaFree(du);cudaFree(dm);cudaFree(dr);cudaFree(dy);cudaFree(da);cudaFree(dsa);cudaFree(dma);cudaFree(dms);
    native_release(dw1);native_release(dw2);native_release(dw3);native_release(ds1);native_release(ds2);native_release(ds3);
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
    
    
    CHECK(cudaMemcpy(dx,input,rows*dim*sizeof(float),cudaMemcpyHostToDevice));
    // Shared expert has no route weighting. Reuse the activation with an exact unit multiplier.
    {float unit[8]={1,1,1,1,1,1,1,1};CHECK(cudaMemcpy(dr,unit,rows*sizeof(float),cudaMemcpyHostToDevice));}
    CHECK(native_bind(&dw1,w1,hidden*dim));CHECK(native_bind(&dw3,w3,hidden*dim));CHECK(native_bind(&dw2,w2,dim*hidden));
    CHECK(native_bind(&ds1,s1,scales));CHECK(native_bind(&ds3,s3,scales));CHECK(native_bind(&ds2,s2,scales));
    quantize<<<rows*dim/128,128>>>(dx,da,dsa,rows*dim/128);
    shared_projection<<<(rows*hidden+127)/128,128>>>(da,dw1,dsa,ds1,dg,rows,hidden,dim);
    shared_projection<<<(rows*hidden+127)/128,128>>>(da,dw3,dsa,ds3,du,rows,hidden,dim);
    activation<<<(rows*hidden+127)/128,128>>>(dg,du,dr,dm,rows*hidden,hidden,10.f);
    quantize<<<rows*hidden/128,128>>>(dm,dma,dms,rows*hidden/128);
    shared_projection<<<(rows*dim+127)/128,128>>>(dma,dw2,dms,ds2,dy,rows,dim,hidden);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(output,dy,rows*dim*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dx);cudaFree(dg);cudaFree(du);cudaFree(dm);cudaFree(dr);cudaFree(dy);cudaFree(da);cudaFree(dsa);cudaFree(dma);cudaFree(dms);
    native_release(dw1);native_release(dw2);native_release(dw3);native_release(ds1);native_release(ds2);native_release(ds3);return int(err);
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
// Correctness path uses double exp then FP32 rounding to avoid approximate-exp boundary flips.
__device__ float hc_exp(float x){return float(exp(double(x)));}
__device__ float stable_sigmoid(float x){return x>=0 ? 1.f/(1.f+hc_exp(-x)) : hc_exp(x)/(1.f+hc_exp(x));}
// Serial row arithmetic keeps the correctness baseline easy to inspect.
__global__ void hc_kernel(const float* input,const float* branch,const float* weight,const float* scale,const float* base,const float* norm_weight,
 float* pre,float* normalized,float* output,float* pw,float* post,float* comb,int n) {
    int r=blockIdx.x;if(threadIdx.x)return;
    const float eps=1e-6f;float squares=0,mixes[24],c[16],p[4],q[4];
    for(int j=0;j<4*n;j++){float x=bf(input[r*4*n+j]);squares+=x*x;}
    float inv=1.f/sqrtf(squares/float(4*n)+eps);
    for(int i=0;i<24;i++){float sum=0;for(int j=0;j<4*n;j++)sum+=bf(input[r*4*n+j])*weight[i*4*n+j];mixes[i]=sum*inv;}
    for(int j=0;j<4;j++){p[j]=stable_sigmoid(mixes[j]*scale[0]+base[j])+eps;q[j]=2.f*stable_sigmoid(mixes[4+j]*scale[1]+base[4+j]);pw[r*4+j]=p[j];post[r*4+j]=q[j];}
    for(int j=0;j<16;j++)c[j]=mixes[8+j]*scale[2]+base[8+j];
    for(int j=0;j<4;j++){
        float maximum=-INFINITY;for(int k=0;k<4;k++)maximum=fmaxf(maximum,c[j*4+k]);
        float sum=0;for(int k=0;k<4;k++){c[j*4+k]=hc_exp(c[j*4+k]-maximum);sum+=c[j*4+k];}
        for(int k=0;k<4;k++)c[j*4+k]=c[j*4+k]/sum+eps;
    }
    for(int k=0;k<4;k++){float sum=0;for(int j=0;j<4;j++)sum+=c[j*4+k];for(int j=0;j<4;j++)c[j*4+k]/=sum+eps;}
    for(int it=1;it<20;it++){
        for(int j=0;j<4;j++){float sum=0;for(int k=0;k<4;k++)sum+=c[j*4+k];for(int k=0;k<4;k++)c[j*4+k]/=sum+eps;}
        for(int k=0;k<4;k++){float sum=0;for(int j=0;j<4;j++)sum+=c[j*4+k];for(int j=0;j<4;j++)c[j*4+k]/=sum+eps;}
    }
    for(int i=0;i<16;i++)comb[r*16+i]=c[i];
    squares=0;
    for(int d=0;d<n;d++){
        float sum=0;for(int j=0;j<4;j++)sum+=p[j]*bf(input[(r*4+j)*n+d]);
        pre[r*n+d]=bf(sum);squares+=pre[r*n+d]*pre[r*n+d];
    }
    inv=1.f/sqrtf(squares/float(n)+eps);
    for(int d=0;d<n;d++)normalized[r*n+d]=bf((pre[r*n+d]*inv)*bf(norm_weight[d]));
    // Reference broadcasts residual[j] against comb[j,k] and reduces source axis j.
    for(int k=0;k<4;k++)for(int d=0;d<n;d++){
        float sum=0;for(int j=0;j<4;j++)sum+=c[j*4+k]*bf(input[(r*4+j)*n+d]);
        output[(r*4+k)*n+d]=bf(q[k]*bf(branch[r*n+d])+sum);
    }
}
__global__ void parallel_hc_kernel(const float* input,const float* branch,const float* weight,const float* scale,const float* base,const float* norm_weight,
 float* pre,float* normalized,float* output,float* pw,float* post,float* comb,int n) {
    int r=blockIdx.x, lane=threadIdx.x;
    __shared__ float shared_inv, shared_mixes[24], shared_p[4],shared_q[4],shared_c[16];
    const float eps=1e-6f;float squares=0,mixes[24],c[16],p[4],q[4];
    if(lane==0){for(int j=0;j<4*n;j++){float x=bf(input[r*4*n+j]);squares+=x*x;}shared_inv=1.f/sqrtf(squares/float(4*n)+eps);}
    __syncthreads();
    float inv=shared_inv;
    if(lane<24){float sum=0;for(int j=0;j<4*n;j++)sum+=bf(input[r*4*n+j])*weight[lane*4*n+j];shared_mixes[lane]=sum*inv;}
    __syncthreads();
    if(lane==0){for(int i=0;i<24;i++)mixes[i]=shared_mixes[i];
    for(int j=0;j<4;j++){p[j]=stable_sigmoid(mixes[j]*scale[0]+base[j])+eps;q[j]=2.f*stable_sigmoid(mixes[4+j]*scale[1]+base[4+j]);pw[r*4+j]=p[j];post[r*4+j]=q[j];}
    for(int j=0;j<16;j++)c[j]=mixes[8+j]*scale[2]+base[8+j];
    for(int j=0;j<4;j++){
        float maximum=-INFINITY;for(int k=0;k<4;k++)maximum=fmaxf(maximum,c[j*4+k]);
        float sum=0;for(int k=0;k<4;k++){c[j*4+k]=hc_exp(c[j*4+k]-maximum);sum+=c[j*4+k];}
        for(int k=0;k<4;k++)c[j*4+k]=c[j*4+k]/sum+eps;
    }
    for(int k=0;k<4;k++){float sum=0;for(int j=0;j<4;j++)sum+=c[j*4+k];for(int j=0;j<4;j++)c[j*4+k]/=sum+eps;}
    for(int it=1;it<20;it++){
        for(int j=0;j<4;j++){float sum=0;for(int k=0;k<4;k++)sum+=c[j*4+k];for(int k=0;k<4;k++)c[j*4+k]/=sum+eps;}
        for(int k=0;k<4;k++){float sum=0;for(int j=0;j<4;j++)sum+=c[j*4+k];for(int j=0;j<4;j++)c[j*4+k]/=sum+eps;}
    }
    for(int i=0;i<16;i++)comb[r*16+i]=c[i];
    for(int j=0;j<4;j++){shared_p[j]=p[j];shared_q[j]=q[j];}for(int j=0;j<16;j++)shared_c[j]=c[j];
    }
    __syncthreads();
    for(int d=lane;d<n;d+=blockDim.x){float sum=0;for(int j=0;j<4;j++)sum+=shared_p[j]*bf(input[(r*4+j)*n+d]);pre[r*n+d]=bf(sum);}
    __syncthreads();
    if(lane==0){squares=0;for(int d=0;d<n;d++)squares+=pre[r*n+d]*pre[r*n+d];shared_inv=1.f/sqrtf(squares/float(n)+eps);}
    __syncthreads();
    inv=shared_inv;

    for(int d=lane;d<n;d+=blockDim.x)normalized[r*n+d]=bf((pre[r*n+d]*inv)*bf(norm_weight[d]));
    // Reference broadcasts residual[j] against comb[j,k] and reduces source axis j.
    for(int k=0;k<4;k++)for(int d=lane;d<n;d+=blockDim.x){
        float sum=0;for(int j=0;j<4;j++)sum+=shared_c[j*4+k]*bf(input[(r*4+j)*n+d]);
        output[(r*4+k)*n+d]=bf(shared_q[k]*bf(branch[r*n+d])+sum);
    }
}
__global__ void hc_apply(const float* input,const float* branch,const float* post,const float* comb,float* output,int n){
 int r=blockIdx.x;for(int d=threadIdx.x;d<n;d+=blockDim.x)for(int k=0;k<4;k++){
  float sum=0;for(int j=0;j<4;j++)sum+=comb[r*16+j*4+k]*bf(input[(r*4+j)*n+d]);
  output[(r*4+k)*n+d]=bf(post[r*4+k]*bf(branch[r*n+d])+sum);
 }
}
extern "C" int hc_apply_fixture(const float* input,const float* branch,const float* post,const float* comb,float* out,int rows,int n){
 float *dx=nullptr,*db=nullptr,*dp=nullptr,*dc=nullptr,*dy=nullptr;cudaError_t err=cudaSuccess;
 CHECK(cudaMalloc(&dx,rows*4*n*sizeof(float)));CHECK(cudaMalloc(&db,rows*n*sizeof(float)));CHECK(cudaMalloc(&dp,rows*4*sizeof(float)));CHECK(cudaMalloc(&dc,rows*16*sizeof(float)));CHECK(cudaMalloc(&dy,rows*4*n*sizeof(float)));
 CHECK(cudaMemcpy(dx,input,rows*4*n*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(db,branch,rows*n*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dp,post,rows*4*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dc,comb,rows*16*sizeof(float),cudaMemcpyHostToDevice));
 hc_apply<<<rows,128>>>(dx,db,dp,dc,dy,n);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(out,dy,rows*4*n*sizeof(float),cudaMemcpyDeviceToHost));
 cleanup:cudaFree(dx);cudaFree(db);cudaFree(dp);cudaFree(dc);cudaFree(dy);return int(err);
}
extern "C" int hc_fixture(const float* input,const float* branch,const float* weight,const float* scale,const float* base,const float* norm_weight,
 float* pre,float* normalized,float* output,float* pw,float* post,float* comb,int rows,int n) {
    int devices=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float *dx=nullptr,*db=nullptr,*dw=nullptr,*ds=nullptr,*dbase=nullptr,*dn=nullptr,*dp=nullptr,*dnormalized=nullptr,*dy=nullptr,*dpw=nullptr,*dpost=nullptr,*dc=nullptr;
    cudaError_t err=cudaSuccess;
    CHECK(cudaMalloc(&dx,rows*4*n*sizeof(float)));CHECK(cudaMalloc(&db,rows*n*sizeof(float)));CHECK(cudaMalloc(&dw,24*4*n*sizeof(float)));
    CHECK(cudaMalloc(&ds,3*sizeof(float)));CHECK(cudaMalloc(&dbase,24*sizeof(float)));CHECK(cudaMalloc(&dn,n*sizeof(float)));
    CHECK(cudaMalloc(&dp,rows*n*sizeof(float)));CHECK(cudaMalloc(&dnormalized,rows*n*sizeof(float)));CHECK(cudaMalloc(&dy,rows*4*n*sizeof(float)));
    CHECK(cudaMalloc(&dpw,rows*4*sizeof(float)));CHECK(cudaMalloc(&dpost,rows*4*sizeof(float)));CHECK(cudaMalloc(&dc,rows*16*sizeof(float)));
    CHECK(cudaMemcpy(dx,input,rows*4*n*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(db,branch,rows*n*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dw,weight,24*4*n*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(ds,scale,3*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dbase,base,24*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dn,norm_weight,n*sizeof(float),cudaMemcpyHostToDevice));
    parallel_hc_kernel<<<rows,128>>>(dx,db,dw,ds,dbase,dn,dp,dnormalized,dy,dpw,dpost,dc,n);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(pre,dp,rows*n*sizeof(float),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(normalized,dnormalized,rows*n*sizeof(float),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(output,dy,rows*4*n*sizeof(float),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(pw,dpw,rows*4*sizeof(float),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(post,dpost,rows*4*sizeof(float),cudaMemcpyDeviceToHost));CHECK(cudaMemcpy(comb,dc,rows*16*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dx);cudaFree(db);cudaFree(dw);cudaFree(ds);cudaFree(dbase);cudaFree(dn);cudaFree(dp);cudaFree(dnormalized);cudaFree(dy);cudaFree(dpw);cudaFree(dpost);cudaFree(dc);return int(err);
}
__global__ void sparse_attention_core(const float* q,const float* kv,const float* sink,const int32_t* ids,float* output,
 int heads,int dim,int slots,int top,float scale) {
    int r=blockIdx.x,h=threadIdx.x;if(h>=heads)return;
    float accum[512],scores[64];for(int d=0;d<dim;d++)accum[d]=0;
    float maximum=-INFINITY,denominator=0;
    for(int block=0;block<(top+63)/64;block++){
        float next=maximum;
        for(int j=0;j<64;j++){
            int k=block*64+j;int id=k<top?ids[r*top+k]:-1;float score=-INFINITY;
            if(id>=0){score=0;for(int d=0;d<dim;d++)score+=bf(q[(r*heads+h)*dim+d])*bf(kv[(r*slots+id)*dim+d]);score*=scale;}
            scores[j]=score;next=fmaxf(next,score);
        }
        float rescale=hc_exp(maximum-next);maximum=next;
        float block_sum=0;for(int d=0;d<dim;d++)accum[d]*=rescale;
        for(int j=0;j<64;j++){
            int k=block*64+j;int id=k<top?ids[r*top+k]:-1;
            float probability=id>=0?hc_exp(scores[j]-maximum):0;
            block_sum+=probability;
            if(id>=0)for(int d=0;d<dim;d++)accum[d]+=bf(probability)*bf(kv[(r*slots+id)*dim+d]);
        }
        denominator=denominator*rescale+block_sum;
    }
    denominator+=hc_exp(sink[h]-maximum);
    for(int d=0;d<dim;d++)output[(r*heads+h)*dim+d]=bf(accum[d]/denominator);
}
extern "C" int sparse_attention_fixture(const float* q,const float* kv,const float* sink,const int32_t* ids,float* out,
 int rows,int heads,int dim,int slots,int top,float scale) {
    int devices=0;cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
    if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
    float *dq=nullptr,*dkv=nullptr,*ds=nullptr,*dy=nullptr;int32_t* di=nullptr;cudaError_t err=cudaSuccess;
    CHECK(cudaMalloc(&dq,rows*heads*dim*sizeof(float)));CHECK(cudaMalloc(&dkv,rows*slots*dim*sizeof(float)));CHECK(cudaMalloc(&ds,heads*sizeof(float)));
    CHECK(cudaMalloc(&di,rows*top*sizeof(int32_t)));CHECK(cudaMalloc(&dy,rows*heads*dim*sizeof(float)));
    CHECK(cudaMemcpy(dq,q,rows*heads*dim*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dkv,kv,rows*slots*dim*sizeof(float),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ds,sink,heads*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(di,ids,rows*top*sizeof(int32_t),cudaMemcpyHostToDevice));
    sparse_attention_core<<<rows,64>>>(dq,dkv,ds,di,dy,heads,dim,slots,top,scale);
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(out,dy,rows*heads*dim*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
    cudaFree(dq);cudaFree(dkv);cudaFree(ds);cudaFree(di);cudaFree(dy);return int(err);
}
__global__ void scalar_bf_linear(const float* x,const float* w,float* y,int rows,int n,int k,int final_fp32){
 int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=rows*n)return;int r=idx/n,c=idx%n;float sum=0;
 for(int j=0;j<k;j++)sum+=bf(x[r*k+j])*bf(w[c*k+j]);y[idx]=final_fp32?sum:bf(sum);
}
__global__ void scalar_norm(const float* x,const float* w,float* y,int n,int qnorm){
 int r=blockIdx.x;if(threadIdx.x)return;float sum=0;
 for(int j=0;j<n;j++){float a=bf(x[r*n+j]);float square=a*a;sum+=qnorm?bf(square):square;}
 float var=qnorm?bf(sum/float(n)):sum/float(n);float denom=qnorm?bf(var+1e-6f):var+1e-6f;
 float inv=1.f/sqrtf(denom);if(qnorm)inv=bf(inv);
 for(int j=0;j<n;j++){float a=bf(x[r*n+j])*inv;y[r*n+j]=bf(qnorm?a:a*bf(w[j]));}
}
__global__ void scalar_rope(const float* x,const float* frequencies,float* y,int n,int inverse){
 int r=blockIdx.x,j=threadIdx.x;if(j>=n)return;
 if(j<n-64){y[r*n+j]=bf(x[r*n+j]);return;}
 int pair=(j-(n-64))/2;float a=bf(x[r*n+(n-64)+2*pair]),b=bf(x[r*n+(n-64)+2*pair+1]);
 float c=frequencies[2*pair],s=frequencies[2*pair+1];if(inverse)s=-s;
 y[r*n+j]=bf((j&1)?a*s+b*c:a*c-b*s);
}
__global__ void scalar_kv_qat(const float* x,float* y,int n){
 int r=blockIdx.x;if(threadIdx.x)return;
 for(int start=0;start<n-64;start+=64){
  float maximum=1e-4f;for(int j=0;j<64;j++)maximum=fmaxf(maximum,fabsf(bf(x[r*n+start+j])));
  float raw=maximum*(1.f/448.f);int e;float fraction=frexpf(raw,&e);int power=fraction==.5f?e-1:e;float scale=ldexpf(1.f,power);
  for(int j=0;j<64;j++){float a=bf(x[r*n+start+j])/scale;unsigned code=__nv_cvt_float_to_fp8(a,__NV_SATFINITE,__NV_E4M3);y[r*n+start+j]=bf(fp8(code)*scale);}
 }
 for(int j=n-64;j<n;j++)y[r*n+j]=bf(x[r*n+j]);
}
// Correctness baseline: FP32 Walsh-Hadamard butterfly, then BF16 and block32 FP4 QAT.
__global__ void index_rotate_quant(const float* x,float* y,int n){
 int r=blockIdx.x;if(threadIdx.x)return;float values[128];
 for(int j=0;j<128;j++)values[j]=bf(x[r*n+j]);
 for(int step=1;step<128;step*=2)for(int base=0;base<128;base+=step*2)for(int j=0;j<step;j++){
  float a=values[base+j],b=values[base+j+step];values[base+j]=a+b;values[base+j+step]=a-b;
 }
 float factor=1.f/sqrtf(128.f);
 for(int j=0;j<128;j++)values[j]=bf(values[j]*factor);
 const float levels[8]={0,.5f,1,1.5f,2,3,4,6};
 for(int base=0;base<128;base+=32){
  float maximum=6.f*ldexpf(1.f,-126);
  for(int j=0;j<32;j++)maximum=fmaxf(maximum,fabsf(values[base+j]));
  float raw=maximum*(1.f/6.f);int e;float fraction=frexpf(raw,&e);float scale=ldexpf(1.f,fraction==.5f?e-1:e);
  for(int j=0;j<32;j++){
   float a=fminf(fabsf(values[base+j]/scale),6.f);int best=0;float distance=fabsf(a);
   for(int k=1;k<8;k++){float delta=fabsf(a-levels[k]);if(delta<distance || (delta==distance && !(k&1))){best=k;distance=delta;}}
   y[r*n+base+j]=bf(copysignf(levels[best]*scale,values[base+j]));
  }
 }
}
__global__ void index_scale_weights(const float* x,const float* scale,float* y,int count){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)y[i]=bf(bf(x[i])*scale[0]);
}
// Preserve scalar BF16 product and FP32 accumulation order while reading native weights.
__global__ void scalar_native_linear(const float* x,const uint8_t* w,const uint8_t* scale,float* y,int rows,int n,int k,int fp8_weight) {
 int idx=blockIdx.x*blockDim.x+threadIdx.x;if(idx>=rows*n)return;int r=idx/n,c=idx%n;float sum=0;
 for(int j=0;j<k;j++) {
  float value;
  if(fp8_weight) value=bf(fp8(w[c*k+j])*ldexpf(1.f,int(scale[(c/128)*(k/128)+j/128])-127));
  else value=__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w)[c*k+j]);
  sum+=bf(x[r*k+j])*value;
 }
 y[idx]=fp8_weight?bf(sum):sum;
}
extern "C" int layer_op_fixture(int mode,const float* input,const float* weights,const uint8_t* bytes,const uint8_t* scales,
 const float* auxiliary,float* output,int rows,int n,int k){
 int devices=0;cudaDeviceProp prop{};
 if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
 if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
 float *dx=nullptr,*dw=nullptr,*daux=nullptr,*dy=nullptr;uint8_t *da=nullptr,*dsa=nullptr,*db=nullptr,*dsb=nullptr;cudaError_t err=cudaSuccess;
 const int width=(mode==0 || mode==1 || mode==6 || mode==9 || mode==10)?k:n;
 CHECK(cudaMalloc(&dx,rows*width*sizeof(float)));CHECK(cudaMalloc(&dy,rows*n*sizeof(float)));CHECK(cudaMemcpy(dx,input,rows*width*sizeof(float),cudaMemcpyHostToDevice));
 if(mode==0){
  CHECK(cudaMalloc(&da,rows*k));CHECK(cudaMalloc(&dsa,rows*k/128));
  CHECK(native_bind(&db,bytes,n*k));CHECK(native_bind(&dsb,scales,(n/128)*(k/128)));
  quantize<<<rows*k/128,128>>>(dx,da,dsa,rows*k/128);shared_projection<<<(rows*n+127)/128,128>>>(da,db,dsa,dsb,dy,rows,n,k);
 }else if(mode==9 || mode==10){
  CHECK(native_bind(&db,bytes,size_t(n)*k*(mode==9?2:1)));
  if(mode==10){CHECK(native_bind(&dsb,scales,(n/128)*(k/128)));}
  scalar_native_linear<<<(rows*n+127)/128,128>>>(dx,db,dsb,dy,rows,n,k,mode==10);
 }else if(mode==1 || mode==6){
  CHECK(cudaMalloc(&dw,n*k*sizeof(float)));CHECK(cudaMemcpy(dw,weights,n*k*sizeof(float),cudaMemcpyHostToDevice));
  scalar_bf_linear<<<(rows*n+127)/128,128>>>(dx,dw,dy,rows,n,k,mode==6);
 }else if(mode==2 || mode==3){
  CHECK(cudaMalloc(&dw,n*sizeof(float)));CHECK(cudaMemcpy(dw,weights,n*sizeof(float),cudaMemcpyHostToDevice));scalar_norm<<<rows,1>>>(dx,dw,dy,n,mode==3);
 }else if(mode==4){
  CHECK(cudaMalloc(&daux,64*sizeof(float)));CHECK(cudaMemcpy(daux,auxiliary,64*sizeof(float),cudaMemcpyHostToDevice));scalar_rope<<<rows,n>>>(dx,daux,dy,n,k);
 }else if(mode==5){scalar_kv_qat<<<rows,1>>>(dx,dy,n);}
 else if(mode==7 && n==128){index_rotate_quant<<<rows,1>>>(dx,dy,n);}
 else if(mode==8){CHECK(cudaMalloc(&daux,sizeof(float)));CHECK(cudaMemcpy(daux,auxiliary,sizeof(float),cudaMemcpyHostToDevice));index_scale_weights<<<(rows*n+127)/128,128>>>(dx,daux,dy,rows*n);}
 else {err=cudaErrorInvalidValue;goto cleanup;}
 CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(output,dy,rows*n*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
 cudaFree(dx);cudaFree(dw);cudaFree(daux);cudaFree(dy);cudaFree(da);cudaFree(dsa);native_release(db);native_release(dsb);return int(err);
}

// Learned pooling is FP32 per feature across time, before the BF16 RMSNorm input.
__global__ void compressor_pool(const float* kv,const float* scores,float* output,
 int dim,int ratio,int previous,int rows){
 int idx=blockIdx.x*blockDim.x+threadIdx.x;
 int r=idx/dim,j=idx%dim;if(r>=rows)return;
 int overlap=ratio==4,width=(overlap?2:1)*dim,slots=(overlap?2:1)*ratio;
 float maximum=-INFINITY;
 int count=ratio+((overlap && previous)?ratio:0);
 for(int t=0;t<count;t++){
  int old=overlap && previous && t<ratio;
  int slot=overlap?(old?t:ratio+(t%ratio)):t;
  int feature=overlap && !old?dim+j:j;
  maximum=fmaxf(maximum,scores[(r*slots+slot)*width+feature]);
 }
 float denominator=0;
 for(int t=0;t<count;t++){
  int old=overlap && previous && t<ratio;
  int slot=overlap?(old?t:ratio+(t%ratio)):t;
  int feature=overlap && !old?dim+j:j;
  denominator+=hc_exp(scores[(r*slots+slot)*width+feature]-maximum);
 }
 float sum=0;
 for(int t=0;t<count;t++){
  int old=overlap && previous && t<ratio;
  int slot=overlap?(old?t:ratio+(t%ratio)):t;
  int feature=overlap && !old?dim+j:j;
  int index=(r*slots+slot)*width+feature;
  float probability=hc_exp(scores[index]-maximum)/denominator;
  sum+=kv[index]*probability;
 }
 output[r*dim+j]=sum;
}
extern "C" int compressor_pool_fixture(const float* kv,const float* scores,float* out,
 int rows,int dim,int ratio,int previous){
 int devices=0;cudaDeviceProp prop{};
 if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
 if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
 float *dk=nullptr,*ds=nullptr,*dy=nullptr;cudaError_t err=cudaSuccess;
 const size_t count=rows*ratio*dim*(ratio==4?4:1);
 CHECK(cudaMalloc(&dk,count*sizeof(float)));CHECK(cudaMalloc(&ds,count*sizeof(float)));
 CHECK(cudaMalloc(&dy,rows*dim*sizeof(float)));
 CHECK(cudaMemcpy(dk,kv,count*sizeof(float),cudaMemcpyHostToDevice));
 CHECK(cudaMemcpy(ds,scores,count*sizeof(float),cudaMemcpyHostToDevice));
 compressor_pool<<<(rows*dim+127)/128,128>>>(dk,ds,dy,dim,ratio,previous,rows);
 CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
 CHECK(cudaMemcpy(out,dy,rows*dim*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:
 cudaFree(dk);cudaFree(ds);cudaFree(dy);return int(err);
}

// Inputs are BF16 QAT queries/keys and already-scaled BF16 learned head weights.
__global__ void index_scores(const float* q,const float* kv,const float* weights,float* out,int rows,int heads,int slots){
 int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=rows*slots)return;int r=index/slots,t=index%slots;float total=0;
 for(int h=0;h<heads;h++){
  float score=0;for(int j=0;j<128;j++)score+=bf(q[(r*heads+h)*128+j])*bf(kv[(r*slots+t)*128+j]);
  float positive=fmaxf(bf(score),0.f);total+=bf(positive*bf(weights[r*heads+h]));
 }
 out[index]=bf(total);
}
extern "C" int index_scores_fixture(const float* q,const float* kv,const float* weights,float* out,int rows,int heads,int slots){
 int devices=0;cudaDeviceProp prop{};
 if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices!=1)return -1;
 if(cudaGetDeviceProperties(&prop,0)!=cudaSuccess || prop.major!=12 || prop.minor!=1)return -2;
 float *dq=nullptr,*dk=nullptr,*dw=nullptr,*dy=nullptr;cudaError_t err=cudaSuccess;
 CHECK(cudaMalloc(&dq,rows*heads*128*sizeof(float)));CHECK(cudaMalloc(&dk,rows*slots*128*sizeof(float)));
 CHECK(cudaMalloc(&dw,rows*heads*sizeof(float)));CHECK(cudaMalloc(&dy,rows*slots*sizeof(float)));
 CHECK(cudaMemcpy(dq,q,rows*heads*128*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dk,kv,rows*slots*128*sizeof(float),cudaMemcpyHostToDevice));CHECK(cudaMemcpy(dw,weights,rows*heads*sizeof(float),cudaMemcpyHostToDevice));
 index_scores<<<(rows*slots+127)/128,128>>>(dq,dk,dw,dy,rows,heads,slots);
 CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());CHECK(cudaMemcpy(out,dy,rows*slots*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:cudaFree(dq);cudaFree(dk);cudaFree(dw);cudaFree(dy);return int(err);
}

// Exhaustive native format conversion check. NaN encodings remain rejected as weights.
__global__ void native_conversion_codes(float* out) {
 int i=threadIdx.x;if(i<256)out[i]=fp8(i);if(i<16)out[256+i]=fp4(i);
}
extern "C" int native_conversion_fixture(float* out) {
 float* values=nullptr;cudaError_t err=cudaSuccess;
 CHECK(cudaMalloc(&values,272*sizeof(float)));
 native_conversion_codes<<<1,256>>>(values);CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
 CHECK(cudaMemcpy(out,values,272*sizeof(float),cudaMemcpyDeviceToHost));
cleanup:cudaFree(values);return int(err);
}
