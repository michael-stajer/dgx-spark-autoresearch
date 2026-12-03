#include "../deepseek-experts/csrc/experts.cu"
#include <cstdio>
#include <vector>
#include <cstring>
#include <algorithm>
#define OK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"CUDA:%s\n",cudaGetErrorString(e));return 2;}}while(0)
int main(){
 int cases=0;size_t compared=0;double old_ms=0,new_ms=0;
 for(int mode: {9,10})for(int rows:{1,4,8})for(int n:{33,1024})for(int k:{128,4096}){
  std::vector<float> x(rows*k),a(rows*n),b(rows*n);std::vector<unsigned char>w(n*k*(mode==9?2:1)),s(((n+127)/128)*(k/128));
  for(int i=0;i<rows*k;i++)x[i]=float((i*17)%257-128)/71.f;
  if(mode==9){auto* p=reinterpret_cast<__nv_bfloat16*>(w.data());for(int i=0;i<n*k;i++)p[i]=__float2bfloat16_rn(float((i*31)%251-125)/111.f);}
  else{for(size_t i=0;i<w.size();i++)w[i]=static_cast<unsigned char>((i*31)%254);for(size_t i=0;i<s.size();i++)s[i]=122+(i%7);}
  float *dx,*da,*db;unsigned char *dw,*ds;OK(cudaMalloc(&dx,x.size()*4));OK(cudaMalloc(&da,a.size()*4));OK(cudaMalloc(&db,b.size()*4));OK(cudaMalloc(&dw,w.size()));OK(cudaMalloc(&ds,s.size()));OK(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice));OK(cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice));OK(cudaMemcpy(ds,s.data(),s.size(),cudaMemcpyHostToDevice));
  cudaEvent_t start,end;OK(cudaEventCreate(&start));OK(cudaEventCreate(&end));float t[2];
  for(int which=0;which<2;which++){
   OK(cudaEventRecord(start));
   for(int repeat=0;repeat<4;repeat++){
    if(which==0)scalar_native_linear<<<(rows*n+127)/128,128>>>(dx,dw,ds,da,rows,n,k,mode==10);
    else coalesced_native_linear<<<dim3((n+31)/32,rows),32>>>(dx,dw,ds,db,rows,n,k,mode==10);
   }
   OK(cudaEventRecord(end));OK(cudaEventSynchronize(end));OK(cudaEventElapsedTime(&t[which],start,end));
  }
  OK(cudaMemcpy(a.data(),da,a.size()*4,cudaMemcpyDeviceToHost));OK(cudaMemcpy(b.data(),db,b.size()*4,cudaMemcpyDeviceToHost));
  if(memcmp(a.data(),b.data(),a.size()*4)){fprintf(stderr,"MISMATCH mode%d rows%d n%d k%d\n",mode,rows,n,k);return 3;}
  printf("{\"mode\":%d,\"rows\":%d,\"n\":%d,\"k\":%d,\"exact_values\":%zu,\"scalar_ms\":%.6f,\"coalesced_ms\":%.6f}\n",mode,rows,n,k,a.size(),t[0]/4,t[1]/4);fflush(stdout);
  old_ms+=t[0];new_ms+=t[1];compared+=a.size();cases++;
  cudaEventDestroy(start);cudaEventDestroy(end);cudaFree(dx);cudaFree(da);cudaFree(db);cudaFree(dw);cudaFree(ds);
 }
 printf("{\"status\":\"pass\",\"cases\":%d,\"bit_exact_values\":%zu,\"scalar_ms\":%.6f,\"coalesced_ms\":%.6f,\"full_model_speedup\":false}\n",cases,compared,old_ms,new_ms);
}
