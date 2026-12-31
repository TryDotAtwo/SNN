"""Exact dyadic Dirichlet-state predictive law; floating rank is only proposal.
Per-state concentration edits share every use of a causal state.
Wire: BAS1, default int16 exponent, uint16 record count, (state u16,e i16).
"""
import numpy as np,struct,math,sys,json,hashlib,time
from pathlib import Path
def load(path):
    r=Path(path).read_bytes();K,T=struct.unpack_from('<II',r);dt=np.dtype([('q','<u2'),('y','u1'),('b','<u8')]);x=np.frombuffer(r,dt,offset=8);assert len(x)==T
    return K,T,x
def counts(K,T,x):
    n=np.zeros(T,dtype=np.int64);c=n.copy();N=np.zeros(K,dtype=np.int64);C=np.zeros((K,256),dtype=np.int64)
    for i,(q,y,b) in enumerate(x):
        n[i]=N[q];c[i]=C[q,y];N[q]+=1;C[q,y]+=1
    return n,c
def pack(e,pairs):
    return b'BAS1'+struct.pack('<hH',e,len(pairs))+b''.join(struct.pack('<Hh',q,a) for q,a in sorted(pairs))
def fit(path,cap,out):
    start=time.perf_counter();K,T,x=load(path);n,c=counts(K,T,x);q=x['q'].astype(int);p=x['b'].astype(float)/2.**64
    # Actual count and uint128 numerator/denominator bound. For negative exponent,
    # (n<<(-e)+1)<<64 <2^127; for positive, (2^e+n)<<64 <2^127.
    lo=-(126-64-math.ceil(math.log2(T+1)));hi=126-64
    assert lo<=0<=hi
    es=np.arange(lo,hi+1);L=np.empty((len(es),K))
    for i,e in enumerate(es):
        a=2.**int(e);loss=-np.log2((a*p+c)/(a+n));L[i]=np.bincount(q,weights=loss,minlength=K)
    J=np.argmin(L,axis=0);lm=L[J,np.arange(K)];off=np.argmin(L.sum(axis=1));default=int(es[off]);simple=pack(default,[]);simple_loss=float(L[off].sum());Path(out+'_simple.bin').write_bytes(simple)
    # Fixed record price, exact physical 4 bytes. Global default and override capacity
    # enumerated jointly; floating only chooses proposal, exact certify after.
    maxov=(cap-8)//4;best=None
    for i,e in enumerate(es):
        gains=L[i]-lm-32
        ids=np.argsort(-gains,kind='stable')[:maxov];ids=ids[gains[ids]>0]
        pairs=[(int(q),int(es[J[q]]))for q in ids];wire=pack(int(e),pairs);raw=float(L[i].sum()-(L[i,ids]-lm[ids]).sum())
        val=raw+8*len(wire)
        if best is None or val<best[0]:best=(val,raw,wire,int(e),len(ids))
    val,raw,wire,e,nedit=best;Path(out+'_adapt.bin').write_bytes(wire)
    r=dict(K=K,T=T,range=[lo,hi],cap=cap,base_bits=float(-np.log2(p).sum()),simple=dict(e=default,loss=simple_loss,wire=len(simple)),adapt=dict(e=e,loss=raw,wire=len(wire),overrides=nedit,price=val),fit_sec=time.perf_counter()-start,scope='all integer dyadic exponents allowed by 128-bit resource bound; float rank only, exact certificate to follow')
    Path(out+'_fit.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]),sys.argv[3])
