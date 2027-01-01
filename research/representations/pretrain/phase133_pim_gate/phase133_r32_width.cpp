// Exact directed R32 width admission for the same private complete source packet.
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
using U=uint64_t;using I=int64_t;using W=__uint128_t;using S=__int128_t;
struct R{U m;I e;U n;I f;};static_assert(sizeof(R)==32);
int bits(W x){U h=U(x>>64);return h?128-__builtin_clzll(h):x?64-__builtin_clzll(U(x)):0;}
int cmp(W a,I e,W b,I f){if(!a||!b)return (a>0)-(b>0);S x=S(bits(a))+e,y=S(bits(b))+f;if(x!=y)return x<y?-1:1;if(e>f)a<<=unsigned(S(e)-f);else if(f>e)b<<=unsigned(S(f)-e);return(a>b)-(a<b);}
int main(int ac,char**av){if(ac!=4)return 2;U N=strtoull(av[2],nullptr,10),D=strtoull(av[3],nullptr,10);if(!N||!D||D>UINT64_MAX-4||N>SIZE_MAX/32)return 2;
 int fd=open(av[1],O_RDONLY);struct stat st;if(fd<0||fstat(fd,&st)||U(st.st_size)!=32*N)return 3;void*p=mmap(nullptr,32*N,PROT_READ,MAP_PRIVATE,fd,0);close(fd);if(p==MAP_FAILED)return 3;
 U bad=0,invalid=0;auto*r=static_cast<const R*>(p);for(U i=0;i<N;++i){const auto&v=r[i];if(!v.m||!v.n||cmp(v.m,v.e,v.n,v.f)>0){++invalid;continue;}if(cmp(W(D)*v.n,v.f,W(D+4)*v.m,v.e)>=0)++bad;}
 munmap(p,32*N);std::printf("{\"rows\":%llu,\"grid_bound\":%llu,\"invalid\":%llu,\"width_violations\":%llu,\"strict_D_times_width_lt_4lo\":%s}\n",(unsigned long long)N,(unsigned long long)D,(unsigned long long)invalid,(unsigned long long)bad,(!bad&&!invalid)?"true":"false");return invalid?4:0;}
