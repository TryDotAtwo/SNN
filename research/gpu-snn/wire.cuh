// Wire format shared by host, packed and CSR kernels. All arrays are
// immutable while an invocation is running, except frames and counters.
#pragma once

struct LinkSignal {
    unsigned *publish; // this rank's single-writer word in the other inbox
    unsigned *consume; // corresponding peer's word in this inbox
};
struct Wire {
    unsigned count, localWarps, neighbors;
    const LinkSignal* signal;
    unsigned* cancelled; // portable, mapped, CPU is the only writer
    unsigned* quit;      // local, set by grid leader
    unsigned* const* input;
    unsigned* const* copy;
    const unsigned* start;
    const unsigned* csr;
};

#ifdef SNN_PEER_KERNEL
#include <cuda/atomic>
#include <cooperative_groups.h>
namespace snn_peer {
using Sys=cuda::atomic_ref<unsigned,cuda::thread_scope_system>;

// The first grid boundary orders every local producer before the release
// from the leader. No rank waits before sending all of its notifications.
// A neighbor reads an epoch >= requested. Two frames suffice because to
// overwrite t at t+2 it first needs t+1 from every reader, also on one-way
// data edges. See literature/peer-clock.md for the induction.
__device__ __noinline__ bool exchange(const Wire* x,unsigned epoch){
    auto grid=cooperative_groups::this_grid();
    grid.sync();
    if(grid.thread_rank()==0){
        for(unsigned i=0;i<x->neighbors;++i)
            Sys(*x->signal[i].publish).store(epoch,cuda::memory_order_release);
        unsigned stop=0;
        for(unsigned i=0;i<x->neighbors&&!stop;++i){
            auto ready=Sys(*x->signal[i].consume);
            while(ready.load(cuda::memory_order_acquire)<epoch){
                if(Sys(*x->cancelled).load(cuda::memory_order_acquire)){stop=1;break;}
            }
        }
        *x->quit=stop;
    }
    grid.sync();
    return *x->quit==0;
}
__device__ __forceinline__ void post(const Wire* x,unsigned* local,
                                      unsigned phase,unsigned id,unsigned word){
    local[phase+id]=word;
    for(unsigned i=x->start[id];i<x->start[id+1];++i)
        x->copy[i][phase]=word;
}
}
#endif
