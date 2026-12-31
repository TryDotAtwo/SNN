"""Native exact nearest edit-distance baseline, same contract as scan_protocol.Nearest.
No corpus/test access. Caller supplies already authorized dictionary."""
from pathlib import Path
import ctypes as C,time,subprocess,array,resource,hashlib
NIL=(1<<32)-1
def compile_native(src=None,out=None):
    root=Path(__file__).parent;src=Path(src or root/'native_nearest.cpp');out=Path(out or root/'native_nearest_kernel.so')
    t=time.perf_counter();subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(out)],check=True)
    return str(out),time.perf_counter()-t
def bind(path):
    L=C.CDLL(str(path))
    L.nn_build.argtypes=[C.POINTER(C.c_uint32),C.POINTER(C.c_uint64),C.c_uint32];L.nn_build.restype=C.c_void_p
    L.nn_free.argtypes=[C.c_void_p];L.nn_free.restype=None
    for n in ('nn_nodes','nn_payload'):
        f=getattr(L,n);f.argtypes=[C.c_void_p];f.restype=C.c_uint64
    L.nn_query.argtypes=[C.c_void_p,C.POINTER(C.c_uint32),C.c_uint64,C.POINTER(C.c_int64),C.POINTER(C.c_uint64),C.c_int]
    L.nn_query.restype=C.c_uint32;return L
class NativeNearest:
    def __init__(self,L,library=None):
        t=time.perf_counter();self.L=L;self.keys=tuple(sorted(L));self.p=None;self.stats=[0]*5;self.calls=0;self.exact_hits=0
        self.compile_seconds=0.;self.setup={}
        if not self.keys:return
        assert len(self.keys)<NIL and all(isinstance(v,int)for x in self.keys for v in x)
        vals=sorted({a for x in self.keys for a in x});assert len(vals)<NIL
        self.ids={x:i for i,x in enumerate(vals)}
        a=array.array('I');o=array.array('Q',[0]);assert a.itemsize==4 and o.itemsize==8
        for x in self.keys:a.extend(self.ids[t]for t in x);o.append(len(a))
        path=Path(library or Path(__file__).with_name('native_nearest_kernel.so')).resolve()
        if not path.exists():path,self.compile_seconds=compile_native(out=path)
        self.lib=bind(path);av=(C.c_uint32*len(a)).from_buffer(a);ov=(C.c_uint64*len(o)).from_buffer(o)
        self.p=self.lib.nn_build(av,ov,len(self.keys))
        if not self.p:raise MemoryError('native trie build failed')
        self.setup=dict(keys=len(self.keys),tokens=len(a),alphabet=len(vals),nodes=self.lib.nn_nodes(self.p),
                        native_payload=self.lib.nn_payload(self.p),seconds=time.perf_counter()-t,compile_seconds=self.compile_seconds)
    def close(self):
        if self.p:self.lib.nn_free(self.p);self.p=None
    def __del__(self):self.close()
    def nearest(self,x,backend='auto'):
        x=tuple(x)
        if not self.keys:return None
        if x in self.L:self.exact_hits+=1;return 0,x
        a=array.array('I',(self.ids.get(t,NIL)for t in x));q=(C.c_uint32*len(a)).from_buffer(a)
        d=C.c_int64();S=(C.c_uint64*5)()
        r=self.lib.nn_query(self.p,q,len(a),C.byref(d),S,int(backend=='dp'))
        if r==NIL:raise RuntimeError('native nearest failed')
        self.calls+=1
        for j in range(5):self.stats[j]=max(self.stats[j],S[j])if j==4 else self.stats[j]+S[j]
        return d.value,self.keys[r]
    def decode(self,x):
        z=self.nearest(x)
        return None if z is None else self.L[z[1]]
    def ledger(self):
        return dict(**self.setup,calls=self.calls,exact_hits=self.exact_hits,
                    visited=self.stats[0],generated=self.stats[1],pruned=self.stats[2],work=self.stats[3],stack_peak=self.stats[4])
def distance(x,y):
    R=list(range(len(y)+1))
    for a in x:
        S=[R[0]+1]
        for j,b in enumerate(y,1):S.append(min(R[j]+1,S[-1]+1,R[j-1]+(a!=b)))
        R=S
    return R[-1]
def selftest():
    import random
    rng=random.Random(188);n=0
    for _ in range(60):
        L={tuple(rng.randrange(-3,5)for _ in range(rng.randrange(8))):i for i in range(40)}
        A=NativeNearest(L)
        for j in range(40):
            q=tuple(rng.randrange(-5,7)for _ in range(rng.randrange(12)))
            z=min((distance(x,q),x)for x in L)
            assert A.nearest(q)==z,(q,z,A.nearest(q))
            assert A.nearest(q,'dp')==z;n+=1
        A.close()
    # Exact m64 bit boundary and longer DP fallback, prefix and tie cases.
    L={tuple(rng.randrange(4)for _ in range(rng.randrange(40,90))):i for i in range(50)}
    A=NativeNearest(L)
    for m in (0,1,63,64,65,75,100):
        for j in range(10):
            q=tuple(rng.randrange(5)for _ in range(m));z=min((distance(x,q),x)for x in L)
            assert A.nearest(q)==z and A.nearest(q,'dp')==z;n+=1
    A.close()
    # Arbitrary Python-sized integer labels and unknowns; ordering is original numeric.
    L={(10**80,):1,(-10**90,):2,():3};A=NativeNearest(L)
    assert A.nearest((1,1))==min((distance(x,(1,1)),x)for x in L)
    A.close()
    return n
if __name__=='__main__':print('exact controls',selftest())
