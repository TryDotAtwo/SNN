// SPDX-License-Identifier: Apache-2.0
// Differential check against the original synchronous scalar update.
// Exhaust every byte at the selected source, without enumerating a state cube.
#include "clip_word.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace gpu_lm;
struct Control { int p,s,d,l,r; };
using Packet = std::array<Word,256>;
Packet after(const Packet& f, const Packet& g) {
    Packet h;
    for (int i=0;i<256;++i) h[i]=compose(f[src(g[i])],g[i]);
    return h;
}
Packet tree(const std::vector<Packet>& v, size_t a, size_t b) {
    if (b-a==1) return v[a];
    size_t m=a+(b-a)/2;
    return after(tree(v,a,m),tree(v,m,b));
}
int main() {
    // Boundary values include full width, sign, adjacent and constant intervals.
    // Distinct positions exercise conflicting many-to-one and reversed routes.
    std::vector<std::array<Control,256>> stream;
    for (int phase : {0,1,2,3,4}) {
        std::array<Control,256> c;
        for(int i=0;i<256;++i) {
            int p=255-i;
            if (phase==0) c[i]={p, i&1?-1:1, i&1?255-i/2:i/2,0,255};
            if (phase==1) c[i]={i, -1,255+(i-128)/2,i/4,255-i/4};
            if (phase==2) c[i]={i^1,1,(i-128)/2,0,255};
            if (phase==3) c[i]={i/2, i&1?1:0, i&1?-i/4:i,0,255};
            if (phase==4) c[i]={p,-1, i&1?510:-255, i/2,i/2+1};
        }
        stream.push_back(c);
    }
    Packet run;
    for(int i=0;i<256;++i) run[i]=identity(i);
    std::vector<Packet> packets;
    std::array<std::array<int,256>,256> x{},y{};
    for(int z=0;z<256;++z) for(int i=0;i<256;++i) x[z][i]=(z+i)&255;
    size_t n=0;
    for(const auto& c : stream) {
        Packet step;
        for (int i=0;i<256;++i) {
            auto v=c[i];
            step[i]=leaf(v.p,v.s,v.d,v.l,v.r);
        }
        packets.push_back(step);
        run=after(run,step);
        if(run!=tree(packets,0,packets.size())) return 1;
        for(int z=0;z<256;++z) for(int i=0;i<256;++i) {
            auto v=c[i];
            y[z][i]=std::clamp(v.s*x[z][v.p]+v.d,v.l,v.r);
            if(apply(run[i],(z+src(run[i]))&255)!=y[z][i]) return 2;
            ++n;
        }
        x.swap(y);
    }
    std::printf("prefixes=%zu scalar_comparisons=%zu failures=0\n",packets.size(),n);
}
