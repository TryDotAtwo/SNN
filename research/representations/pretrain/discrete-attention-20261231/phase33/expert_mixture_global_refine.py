"""Sparse learned expert-program prior, exact per-state latent mixture.
Finite prior transfers FP rank; actual whole evidence GMP comparisons for commits.
"""
import math,sys,struct,time,subprocess,json,hashlib
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
LOG2=math.log(2)
def packet(P,k):
    z=bytearray(b'AEX1'+struct.pack('<H',len(P)))
    for (a,b),w in zip(P,k):
        z+=struct.pack('<hB',a,b is not None)
        if b is not None:z+=struct.pack('<h',b)
        z+=struct.pack('<H',int(w))
    return bytes(z)
def fit(path,baseline,cap,out,budget,resume):
    st=time.perf_counter();K,T,x=load(path);q=x['q'].astype(int);y=x['y'].astype(int);B=x['b'].astype(float)/2.**64;n,c=counts(K,T,x);N=np.arange(T);C=np.zeros(T,np.int64)
    for v in np.unique(y):
        I=np.flatnonzero(y==v);C[I]=np.arange(len(I))
    h=math.ceil(math.log2(T+1));lo=-(62-h);hi=62;cache={}
    def row(a,b):
        if (a,b) not in cache:
            A=2.**a;num=A*B+c;den=A+n
            if b is not None:W=2.**b;num=num+W*C;den=den+W*N
            z=np.log(num)-np.log(den);cache[a,b]=np.bincount(q,weights=z,minlength=K)
        return cache[a,b]
    direct=[(a,None)for a in range(lo,hi+1)]
    for p in direct:row(*p)
    def score(P,k):
        L=np.array([row(*p)for p in P]).T;m=L.max(axis=1);return float(np.sum(np.log(np.exp(L-m[:,None])@(np.asarray(k)/256))+m))/LOG2
    p=max(direct,key=lambda p:float(row(*p).sum()));P=[p];k=[256]
    raw=Path(resume).read_bytes();assert raw[:4]==b'AEX1';j,=struct.unpack_from('<H',raw,4);i=6;P=[];k=[]
    for _ in range(j):
        a,g=struct.unpack_from('<hB',raw,i);i+=3;b=None
        if g:b,=struct.unpack_from('<h',raw,i);i+=2
        w,=struct.unpack_from('<H',raw,i);i+=2;P.append((a,b));k.append(w)
    assert i==len(raw) and sum(k)==256
    cd='expert_cache_'+hashlib.sha256(Path(path).read_bytes()).hexdigest()
    curr=Path(out+'_working.bin');curr.write_bytes(packet(P,k));trail=[]
    def cert(P0,k0,tag):
        nonlocal P,k
        # Canonicalize zero-ticket and charge actual record births.
        P1=[p for p,w in zip(P0,k0)if w];k1=[int(w)for w in k0 if w];b=packet(P1,k1)
        if len(b)>cap:return False
        t=Path(out+'_trial.bin');t.write_bytes(b);r=json.loads(subprocess.check_output(['./expert_mixture_cert_shared',path,str(curr),str(t),cd]))
        trail.append(dict(kind=tag,P=P1,k=k1,cert=r))
        if r['exact_cmp_new_vs_old']>0:
            P,k=P1,k1;curr.write_bytes(b);print('ACCEPT',tag,'P',P,'k',k,r,flush=True);return True
        return False
    def proposal(Cand):
        # Each transfer from an active expert to an existing/new expert is a
        # one-dimensional concave likelihood along integer mass. Compare actual
        # support fee including removal; enumerate all feasible transfer endpoints
        # and interior optimum, then certify the best global proposal.
        s0=score(P,k)-8*len(packet(P,k));best=(s0,None,None)
        for p in Cand:
            if time.perf_counter()-st>=budget:break
            if p not in cache:row(*p)
            PP=P if p in P else P+[p];kk=k if p in P else k+[0];j=PP.index(p);L=np.array([row(*z)for z in PP]).T;m=L.max(axis=1);V=np.exp(L-m[:,None]);S=V@(np.asarray(kk)/256)
            for i,wi in enumerate(kk):
                if i==j or not wi:continue
                d=(V[:,j]-V[:,i])/256
                def val(t):
                    z=S+t*d
                    if np.any(z<=0):return -math.inf
                    return float(np.sum(np.log(z)+m))/LOG2
                a,b=0,wi
                while a<b:
                    mid=(a+b)//2
                    if val(mid+1)>val(mid):a=mid+1
                    else:b=mid
                for t in {a,1,wi,max(0,wi-1)}:
                    if not 0<t<=wi:continue
                    w=kk.copy();w[i]-=t;w[j]+=t;C0=[x for x,z in zip(PP,w)if z];K0=[z for z in w if z];wire=packet(C0,K0)
                    if len(wire)>cap:continue
                    s=val(t)-8*len(wire)
                    if s>best[0]:best=(s,PP,w)
        return best
    
    Path(out+'_direct.bin').write_bytes(curr.read_bytes());D=dict(P=P.copy(),k=k.copy(),wire=len(curr.read_bytes()),bits=-score(P,k),sec=time.perf_counter()-st);print('DIRECT_FROZEN',D,flush=True)
    # Global-memory experts initialized from actually paid direct concentrations,
    # not exhaustive Cartesian grid; all resource-safe β candidates for them.
    G=[]
    for a,b in P:
        if b is None:
            l=-(62-max(a,h));u=62-h-max(0,-a)
            G.extend((a,w)for w in range(l,u+1))
    while time.perf_counter()-st<budget:
        b=proposal(G)
        if b[1] is None or not cert(b[1],b[2],'global memory program prior'):break
    Path(out+'_global.bin').write_bytes(curr.read_bytes());R=dict(direct=D,final=dict(P=P,k=k,wire=len(curr.read_bytes()),bits=-score(P,k)),trail=trail,seconds=time.perf_counter()-st,scope='all direct exponent candidates, global candidates from paid direct α support; FP transfer rank, GMP exact commit; no global library optimality')
    # Compare actual model price to strong BAS1 overrides; no conditional before.
    for t in ('direct','global'):
        R[t+'_vs_adapt']=json.loads(subprocess.check_output(['./expert_mixture_cert_shared',path,baseline,out+'_'+t+'.bin',cd]))
    Path(out+'.json').write_text(json.dumps(R,indent=2));print('FROZEN',R,flush=True)
if __name__=='__main__':fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],float(sys.argv[5]),sys.argv[6])
