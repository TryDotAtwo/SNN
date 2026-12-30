# SPDX-License-Identifier: Apache-2.0
"""Two different experiments. Never apply the one-bit bound to a dense head."""
import math
import time
import numpy as np


def load(name,seed):
    if name!="memory": raise ValueError(name)
    # A word is a warp. Give each possible query an equal number of training
    # and independent test presentations. Resolve an advantage on the scale
    # of one coordinate (1/d) in pooled accuracy.
    d=32
    n=d*d
    rng=np.random.default_rng(seed)
    bits=rng.integers(0,2,(2*n,d),dtype=np.uint32)
    address=np.tile(np.arange(d,dtype=np.uint32),2*n//d)
    for a in (address[:n],address[n:]): rng.shuffle(a)
    target=bits[np.arange(2*n),address]
    delay=int(math.log2(d))
    ticks=2*delay
    x=np.zeros((2*n,ticks,d),np.float32)
    x[:,0]=2*bits.astype(np.float32)-1
    x[:,delay-1]=np.eye(d,dtype=np.float32)[address]
    y=np.zeros((2*n,ticks,2),np.float32)
    y[:,-1]=np.eye(2,dtype=np.float32)[target]
    mask=np.zeros(y.shape[:2],bool)
    mask[:,-1]=True
    return dict(x=x,y=y,mask=mask,ntrain=n,family="end_class",
                private=dict(address=address,bits=bits,query_tick=delay),
                meta=dict(dataset="late-index",width=d,query_tick=delay,seed=int(seed)))


def compact(name,task):
    if name!="memory": raise ValueError(name)
    n=task["ntrain"]
    p=task["private"]
    x=task["x"][n:]
    a=x[:,p["query_tick"]-1].argmax(1)
    ans=x[np.arange(len(x)),0,a]>0
    out=np.zeros_like(task["y"][n:])
    out[:,-1]=np.eye(2,dtype=np.float32)[ans.astype(int)]
    return out


BUS=r'''
extern "C" __global__
void retrieve(const unsigned* x,const unsigned* address,const unsigned* replay,
              unsigned* response,int mode){
    int i=blockIdx.x, lane=threadIdx.x&31;
    __shared__ volatile unsigned command;
    // One bistable cell per wire. Unit recurrent gain maintains the bit.
    // The upper warp learns the query only after encoding.
    int bit=threadIdx.x<32 ? x[i*32+lane] : 0;
    __syncthreads();
    if(threadIdx.x==32)
        command=mode==1 ? address[i] : mode==2 ? replay[i] : 0;
    __syncthreads();
    if(threadIdx.x<32){
        int local=mode==3 ? address[i] : command;
        unsigned bits=__ballot_sync(0xffffffffu,bit!=0);
        unsigned reply=mode==0 ? (__popc(bits)>16) : ((bits>>local)&1);
        if(!lane) response[i]=reply;
    }
}
'''


def limited(task):
    import cupy as cp
    n=task["ntrain"]
    p=task["private"]
    x=cp.asarray(p["bits"][n:])
    a=cp.asarray(p["address"][n:])
    replay=cp.asarray(p["address"][:len(a)])
    kernel=cp.RawKernel(BUS,"retrieve")
    out=cp.empty_like(a)
    truth=task["y"][n:,-1].argmax(-1)
    d=x.shape[1]
    rows={}
    kernel.compile()
    for mode,key in enumerate(("best_one_bit","return","independent","common_address","constant")):
        cp.cuda.get_current_stream().synchronize()
        t=time.perf_counter()
        kernel((len(x),),(64,),(x,a,replay,out,np.int32(mode)))
        pred=out.get()
        elapsed=time.perf_counter()-t
        rows[key]=dict(correct=int((pred==truth).sum()),n=len(a),seconds=elapsed,
                       logical_forward_bits=1,logical_command_bits=int(math.log2(d)),
                       common_query_bits=int(math.log2(d)) if mode==3 else 0)
    return dict(rows=rows,one_bit_ceiling=.5+math.comb(d,d//2)/2**(d+1),
                physical_store_bytes=4,physical_reply_bytes=4)
