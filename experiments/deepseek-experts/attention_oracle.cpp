// Independent CPU online-softmax oracle. Input/output is little-endian host binary.
// Compile with -ffp-contract=off. No CUDA, candidate includes, or GPU calls.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
float bf(float x) { uint32_t a; std::memcpy(&a,&x,4); a=(a+0x7fff+((a>>16)&1))&0xffff0000; std::memcpy(&x,&a,4);return x; }
template<class T> std::vector<T> readn(size_t n) {
    std::vector<T> a(n);if(std::fread(a.data(),sizeof(T),n,stdin)!=n)std::exit(2);return a;
}
int main() {
    auto shape=readn<int32_t>(5);
    int rows=shape[0],heads=shape[1],dim=shape[2],slots=shape[3],top=shape[4];
    if(rows<1||rows>8||heads<1||heads>64||dim<1||dim>512||slots<1||slots>4096||top<1||top>4096)return 3;
    float scale=readn<float>(1)[0];auto q=readn<float>(rows*heads*dim),kv=readn<float>(rows*slots*dim),sink=readn<float>(heads);
    auto ids=readn<int32_t>(rows*top);auto out=std::vector<float>(rows*heads*dim);
    for(int r=0;r<rows;r++)for(int h=0;h<heads;h++) {
        float maximum=-INFINITY,total=0;std::vector<float> values(dim,0);
        for(int start=0;start<top;start+=64) {
            int count=std::min(64,top-start);std::vector<float> score(count,-INFINITY);float m=maximum;
            for(int j=0;j<count;j++) {
                int id=ids[r*top+start+j];if(id<0)continue;if(id>=slots)return 4;
                float dot=0;for(int d=0;d<dim;d++)dot+=bf(q[(r*heads+h)*dim+d])*bf(kv[(r*slots+id)*dim+d]);
                score[j]=dot*scale;m=std::max(m,score[j]);
            }
            float change=float(std::exp(double(maximum-m)));maximum=m;
            for(float& v:values)v*=change;
            float sum=0;
            for(int j=0;j<count;j++) {
                int id=ids[r*top+start+j];float p=id<0?0:float(std::exp(double(score[j]-maximum)));sum+=p;
                if(id>=0)for(int d=0;d<dim;d++)values[d]+=bf(p)*bf(kv[(r*slots+id)*dim+d]);
            }
            total=total*change+sum;
        }
        total+=float(std::exp(double(sink[h]-maximum)));
        for(int d=0;d<dim;d++)out[(r*heads+h)*dim+d]=bf(values[d]/total);
    }
    return std::fwrite(out.data(),sizeof(float),out.size(),stdout)==out.size()?0:5;
}
