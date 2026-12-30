"""Independent native checkpoint integration. No WikiText, bAbI, user files or GPU. To run:
python run_native.py /tmp/chunk.so; import the generic one-probe planner as portfolio.
"""
import ctypes as ct,hashlib,json,os,sys,time
from itertools import product


def debruijn(k):
    """Order-two cyclic cover of all ordered symbol pairs; equal horizon for both workloads."""
    out=[]
    for i in range(k):
        out.append(i)
        for j in range(i+1,k):out.extend([i,j])
    assert len(out)==k*k
    assert len(set(zip(out,out[1:]+out[:1])))==k*k
    return bytes(out)
def work(k,variant):
    axis=debruijn(k); seq=(axis*((256*256)//len(axis)))
    if variant:
        seq=seq[::-1];offset=variant%len(seq);seq=seq[offset:]+seq[:offset]
    return seq+seq[:1]
def make(libname):
    so=ct.CDLL(libname);f=so.chunk_eval
    f.argtypes=[ct.POINTER(ct.c_ubyte),ct.c_size_t,ct.c_size_t,ct.c_int,ct.POINTER(ct.c_int),
                ct.c_int,ct.c_int,ct.POINTER(ct.c_int64)];f.restype=ct.c_int
    mapping=(ct.c_int*256)(*([0]*256))
    def score(x,m):
        begin=time.perf_counter_ns()
        raw=(ct.c_ubyte*len(x)).from_buffer_copy(x);result=(ct.c_int64*257)()
        if f(raw,len(x),256,0,mapping,1,m,result):raise RuntimeError('native scorer')
        out=list(result)
        return time.perf_counter_ns()-begin,out
    return score

def main():
    score=make(sys.argv[1]); xs=[work(k,j+1) for j,k in enumerate((2,256,256,2))]
    total=[0]*257; n=0; modes=[0,1,2,0]
    for i,(x,m) in enumerate(zip(xs,modes)):
        _,v=score(x,m)
        total=[a+b for a,b in zip(total,v)];n+=len(x)-1
        if i==1:
            preserved=json.loads(json.dumps(dict(next=i+1,total=total,n=n)))
            assert preserved['next']==2 and preserved['n']==131072;total=preserved['total'];n=preserved['n']
    digest=hashlib.sha256(repr(total).encode()).hexdigest()
    assert digest=='6d6238b69f47181ab064bcc1ed2bd03be3b206019089a75f523d6cc11463b66a'
    print(json.dumps(dict(mode_ids=modes,targets=n,digest=digest)))
if __name__=='__main__':main()
