"""Causal bank with learned transition/read tables. Compile on the execution host.

    c++ -O3 -std=c++17 -fPIC -shared bank.cpp -o libbank.so
"""
import ctypes as ct
import heapq
import math
from pathlib import Path
import numpy as np
from counterfactual import log_scores

P = ct.c_void_p
U = ct.c_uint32
DEFAULT_LIB = Path(__file__).resolve().with_name('libbank.so')


class Events:
    def __init__(self, keys, labels, reset=None, use=None):
        x, y = np.asarray(keys), np.asarray(labels)
        if (x.ndim != 1 or not x.size or y.shape != x.shape
                or x.dtype.kind not in 'ui' or y.dtype.kind not in 'ui'
                or x.min() < 0 or int(x.max()) >= 2**32-1
                or y.min() < 0 or y.max() >= 256):
            raise ValueError("expected uint32 addresses and byte labels")
        self.x = np.ascontiguousarray(x, np.uint32)
        self.y = np.ascontiguousarray(y, np.uint8)
        self.n = len(y)
        self.keys = int(x.max())+1
        self.reset = np.zeros_like(self.y) if reset is None else np.ascontiguousarray(reset, bool).view(np.uint8)
        self.use = np.ones_like(self.y) if use is None else np.ascontiguousarray(use, bool).view(np.uint8)
        if self.reset.shape != x.shape or self.use.shape != x.shape:
            raise ValueError("mask dimensions")
        self.reset = self.reset.copy()
        self.reset[0] = 1
        self.N = int(self.use.sum())
        if not self.N:
            raise ValueError("no supervision")
        self.args = tuple(v.ctypes.data for v in (self.x,self.y,self.reset,self.use))


class Bank:
    def __init__(self, code, vocab, lib=DEFAULT_LIB):
        z = np.asarray(code)
        if (z.ndim != 3 or z.shape[-1]!=3 or not 1<=vocab<=256
                or not 1<=z.shape[0]<2**32 or not 1<=z.shape[1]<2**32
                or z.dtype.kind not in 'ui' or z.min()<0
                or z[:,:,0].max()>3 or z[:,:,1:].max()>=vocab):
            raise ValueError("invalid rules or alphabet")
        self.rules = np.ascontiguousarray(z, dtype=np.uint8).copy()
        self.H,self.K = z.shape[:2]
        self.V = int(vocab)
        self.lib = ct.CDLL(str(lib))
        self.lib.sweep.argtypes = [ct.c_size_t,U,U]+[P]*8+[ct.c_int,ct.c_int]
        self.lib.changes.argtypes = [ct.c_size_t,U]+[P]*8
        self.lib.eval_bank.argtypes = [ct.c_size_t,U,U,U]+[P]*7
        self.table = {}
    @classmethod
    def memoryless(cls, ev, width, vocab, seed, keys=None):
        """Greedy allocation for log reward in double precision, with uniform dormant maps."""
        K = ev.keys if keys is None else keys
        if ev.keys>K or ev.y.max()>=vocab or not 1<=width<2**32:
            raise ValueError("alphabet or table too small")
        counts = {}
        # Stable grouping is shared by all cells. The same frequencies
        # initialize all controls. No observations from a held-out split.
        pair = ev.x.astype(np.uint64)*vocab + ev.y
        ix, freq = np.unique(pair[ev.use.astype(bool)], return_counts=True)
        for p,n in zip(ix.tolist(),freq.tolist()):
            k,y = divmod(int(p),vocab)
            counts.setdefault(k,[]).append((y,n))
        gen=np.random.default_rng(seed)
        rules=np.empty((width,K,3),dtype=np.uint8)
        rules[:,:,0]=gen.integers(0,4,(width,K),dtype=np.uint8)
        for k in range(K):
            pool=[(-n*math.log(3),y,n,0) for y,n in counts.get(k,())]
            heapq.heapify(pool)
            labels=[]
            for j in range(width):
                if pool:
                    _,y,n,m=heapq.heappop(pool)
                    labels.append(y)
                    m+=1
                    heapq.heappush(pool,(-n*math.log1p(2/(2*m+1)),y,n,m))
                else:
                    labels.append(j%vocab)
            gen.shuffle(labels)
            rules[:,k,1]=rules[:,k,2]=labels
        return cls(rules,vocab)
    def _check(self, e):
        if e.keys>self.K or e.y.max()>=self.V:
            raise ValueError("unknown key or label")
    def fit_step(self,e,write=True):
        self._check(e)
        if e.N not in self.table:
            scale,raw = log_scores(self.H,e.N)
            self.table[e.N] = (scale,np.array(raw,dtype=np.int64))
        scale,r=self.table[e.N]
        counts=np.empty(e.n,dtype=np.int64)
        out=np.empty(6,dtype=np.int64)
        rc=self.lib.sweep(e.n,self.K,self.H,*e.args,self.rules.ctypes.data,
                          r.ctypes.data,counts.ctypes.data,out.ctypes.data,int(write),1)
        if rc or out[1]<out[0]:
            raise RuntimeError(("sweep",rc,out.tolist()))
        return dict(zip(("before","after","read_changes","write_changes","joint","single"),
                        map(int,out)),scale=scale)
    def evaluate(self,e):
        self._check(e)
        votes=np.zeros(e.n,dtype=np.uint32)
        preds=np.zeros(e.n,dtype=np.uint8)
        rc=self.lib.eval_bank(e.n,self.K,self.H,self.V,*e.args,self.rules.ctypes.data,
                              votes.ctypes.data,preds.ctypes.data)
        if rc: raise RuntimeError(("eval",rc))
        ok=e.use.astype(bool)
        nll=math.log(2*self.H+self.V)-np.log1p(2.0*votes[ok]).mean()
        return {"n":e.N,"nll":float(nll),"bits":float(nll/math.log(2)),
                "correct":int((preds[ok]==e.y[ok]).sum())}
    def pack(self):
        """Far end reconstructs logical weights only. No cached states or counters."""
        bits=(self.V-1).bit_length()
        f,a,b=self.rules.astype(np.uint32).transpose(2,0,1)
        raw=f|(a<<2)|(b<<(2+bits))
        return np.packbits((raw.reshape(-1,1)>>np.arange(2+2*bits))&1,bitorder='little')
    @classmethod
    def unpack(cls, binary, H, K, V):
        bits=(V-1).bit_length()
        width=2+2*bits
        data=np.frombuffer(binary,np.uint8)
        if len(data)!=(H*K*width+7)//8: raise ValueError("wrong size")
        raw=(np.unpackbits(data,bitorder='little',count=H*K*width).reshape(H,K,width)
             @ (1<<np.arange(width,dtype=np.uint32)))
        return cls(np.stack((raw&3,(raw>>2)&((1<<bits)-1),raw>>(bits+2)),axis=-1),V)
