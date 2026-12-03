// Independent CPU matrix oracle. Reads raw inputs, never candidate code or CUDA.
// Compile with -ffp-contract=off. Python reference supplies independently quantized activations.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
float bf(float x) { uint32_t u;std::memcpy(&u,&x,4);u=(u+32767+((u>>16)&1))&0xffff0000;std::memcpy(&x,&u,4);return x; }
float e4(uint8_t b) { int exponent=(b>>3)&15,mantissa=b&7;float v=exponent?std::ldexp(1.f+mantissa/8.f,exponent-7):std::ldexp(float(mantissa),-9);return b&128?-v:v; }
template<class T> std::vector<T> readn(size_t n) { std::vector<T> a(n);if(std::fread(a.data(),sizeof(T),n,stdin)!=n)std::exit(2);return a; }
int main() {
 auto shape=readn<int32_t>(4);int mode=shape[0],rows=shape[1],n=shape[2],k=shape[3];
 if(rows<1||rows>8||n<1||n>32768||k<1||k>8192)return 3;
 std::vector<float> out(rows*n);
 if(mode==0) {
  if(k%128||n%128)return 4;
  auto x=readn<uint8_t>(rows*k),sx=readn<uint8_t>(rows*k/128),w=readn<uint8_t>(n*k),sw=readn<uint8_t>(n*k/16384);
  for(int r=0;r<rows;r++)for(int c=0;c<n;c++) {
   float answer=0;
   for(int block=0;block<k/128;block++) {
    float dot=0;for(int j=0;j<128;j++)dot+=e4(x[r*k+block*128+j])*e4(w[c*k+block*128+j]);
    float multiplier=std::ldexp(1.f,int(sx[r*(k/128)+block])-127)*std::ldexp(1.f,int(sw[(c/128)*(k/128)+block])-127);
    answer+=dot*multiplier;
   }out[r*n+c]=bf(answer);
  }
 }else if(mode==1) {
  auto x=readn<float>(rows*k),w=readn<float>(n*k);
  for(int r=0;r<rows;r++)for(int c=0;c<n;c++) {
   float answer=0;for(int j=0;j<k;j++)answer+=bf(x[r*k+j])*bf(w[c*k+j]);out[r*n+c]=bf(answer);
  }
 }else if(mode==2) {
  if(k%128)return 7;
  auto x=readn<uint8_t>(rows*k),sx=readn<uint8_t>(rows*k/128),w=readn<uint8_t>(n*k/2),sw=readn<uint8_t>(n*k/32);
  const float levels[8]={0,.5,1,1.5,2,3,4,6};
  for(int r=0;r<rows;r++)for(int c=0;c<n;c++) {
   float answer=0;
   for(int block=0;block<k/32;block++) {
    float dot=0;
    for(int j=0;j<32;j++){int q=block*32+j;uint8_t packed=w[c*(k/2)+q/2],nibble=(packed>>((q%2)*4))&15;float weight=levels[nibble&7]*(nibble&8?-1.f:1.f);dot+=e4(x[r*k+q])*weight;}
    float a=std::ldexp(1.f,int(sx[r*(k/128)+block/4])-127),b=std::ldexp(1.f,int(sw[c*(k/32)+block])-127);
    answer+=(dot*a)*b;
   }out[r*n+c]=bf(answer);
  }
 }else if(mode==3) {
  auto x=readn<float>(rows*k),w=readn<float>(n*k);
  for(int r=0;r<rows;r++)for(int c=0;c<n;c++){float sum=0;for(int j=0;j<k;j++)sum+=bf(x[r*k+j])*bf(w[c*k+j]);out[r*n+c]=sum;}
 }else return 5;
 return std::fwrite(out.data(),4,out.size(),stdout)==out.size()?0:6;
}
