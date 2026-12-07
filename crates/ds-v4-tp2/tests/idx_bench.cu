#include "v4_kernels.cu"
#include <cstdio>
#include <vector>
#define T(name, iters, call) { cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b); call; cudaEventRecord(a); for(int i=0;i<iters;++i){call;} cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); printf("%-28s B=%d: %8.1f us\n", name, B, 1000.f*ms/iters); }
int main(){
  const int stride=135168/4+4, K=512, H=64, dim=4096, ql=1024;
  int Bs[2]={6,24};
  void *x,*qr,*w8,*s8,*wp,*cache,*qb; float *wb,*sc,*cs,*sn,*kvst,*scst,*ape; int *pos,*sid,*tk; void *cwkv,*cwg,*cnorm;
  cudaMalloc(&x,4096*dim*2); cudaMalloc(&qr,4096*ql*2); cudaMalloc(&w8,8192*ql); cudaMalloc(&s8,64*8); cudaMalloc(&wp,H*dim*2);
  cudaMalloc(&cache,(size_t)4*stride*128*2); cudaMalloc(&qb,4096*H*128*2); cudaMalloc(&wb,4096*H*4); cudaMalloc(&sc,(size_t)256*stride*4);
  cudaMalloc(&cs,140000*32*4); cudaMalloc(&sn,140000*32*4); cudaMalloc(&pos,4096*4); cudaMalloc(&sid,4096*4); cudaMalloc(&tk,4096*K*4);
  cudaMalloc(&kvst,4*8*256*4); cudaMalloc(&scst,4*8*256*4); cudaMalloc(&ape,4*256*4); cudaMalloc(&cwkv,256*dim*2); cudaMalloc(&cwg,256*dim*2); cudaMalloc(&cnorm,256);
  cudaMemset(x,0x3c,4096*dim*2); cudaMemset(qr,0x3c,4096*ql*2); cudaMemset(w8,0x38,8192*ql); cudaMemset(s8,127,512); cudaMemset(wp,0x3c,H*dim*2);
  cudaMemset(cache,0x3c,(size_t)4*stride*128*2); cudaMemset(cs,0,140000*32*4); cudaMemset(sn,0,140000*32*4); cudaMemset(sid,0,4096*4);
  for(int bi=0;bi<2;++bi){ int B=Bs[bi];
    std::vector<int> p(B); for(int i=0;i<B;++i) p[i]=7400+i; cudaMemcpy(pos,p.data(),B*4,cudaMemcpyHostToDevice);
    int nt=(stride+IDX_TILE-1)/IDX_TILE;
    T("fp8 gemm wq_b", 200, v4_fp8_b128_gemm(qr,(uint8_t*)w8,(uint8_t*)s8,qb,B,8192,ql,0,0));
    T("q_prep", 200, (indexer_q_prep_kernel<<<dim3(H,B),128>>>((__nv_bfloat16*)qb,cs,sn,pos,H,64)));
    T("weights", 200, (indexer_weights_kernel<<<dim3(8,B),256>>>((__nv_bfloat16*)x,(__nv_bfloat16*)wp,wb,B,H,dim,1.f)));
    T("score (n=1850)", 200, (indexer_score_kernel<<<dim3(nt,B),128>>>((__nv_bfloat16*)qb,wb,(__nv_bfloat16*)cache,pos,sid,sc,0,4,K,stride,stride)));
    T("topk (n=1850)", 200, (indexer_topk_kernel<<<B,512>>>(sc,pos,tk,0,4,K,stride)));
    T("idx compressor step", 200, v4_compressor_step(x,cwkv,cwg,ape,cnorm,cs,sn,kvst,scst,cache,pos,sid,nullptr,nullptr,B,dim,128,64,4,1,0,stride,1e-6f,1,0));
    for(int i=0;i<B;++i) p[i]=120000+i; cudaMemcpy(pos,p.data(),B*4,cudaMemcpyHostToDevice);
    T("score (n=30K)", 100, (indexer_score_kernel<<<dim3(nt,B),128>>>((__nv_bfloat16*)qb,wb,(__nv_bfloat16*)cache,pos,sid,sc,0,4,K,stride,stride)));
    T("topk (n=30K)", 100, (indexer_topk_kernel<<<B,512>>>(sc,pos,tk,0,4,K,stride)));
  }
  printf("cuda: %s\n", cudaGetErrorString(cudaGetLastError()));
}
