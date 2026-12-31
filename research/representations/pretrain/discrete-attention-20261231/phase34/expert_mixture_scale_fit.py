"""Sparse learned expert-program prior, exact per-state latent mixture.
Finite prior transfers FP rank; actual whole evidence GMP comparisons for commits.
"""
import math,sys,struct,time,subprocess,json,hashlib
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
from wtq_grouped_attention import fitmix
LOG2=math.log(2)
def packet(P,k):
    z=bytearray(b'AEX1'+struct.pack('<H',len(P)))
    for (a,b),w in zip(P,k):
        z+=struct.pack('<hB',a,b is not None)
        if b is not None:z+=struct.pack('<h',b)
        z+=struct.pack('<H',int(w))
    return bytes(z)
def fit(path,baseline,cap,out,budget):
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
    curr=Path(out+'_working.bin');curr.write_bytes(packet(P,k));trail=[]
    # One actual cold decision probe: necessary simple-vs-override exact check,
    # compare two equivalent direct evidence compilers. Their shared-denominator
    # consumer/cache law is identical; choose minimum measured end-to-end.
    simple=baseline.replace('_adapt.bin','_simple.bin');probes=[]
    for exe in ('./expert_mixture_cert_shared','./expert_mixture_cert_scale'):
        t0=time.perf_counter();v=json.loads(subprocess.check_output([exe,path,simple,baseline]));probes.append((exe,time.perf_counter()-t0,v))
    assert probes[0][2]['exact_cmp_new_vs_old']==probes[1][2]['exact_cmp_new_vs_old']
    assert abs(probes[0][2]['new_bits']-probes[1][2]['new_bits'])<1.e-5
    exe=min(probes,key=lambda v:v[1])[0];cd=exe.split('/')[-1]+'-v1-'+hashlib.sha256(Path(path).read_bytes()).hexdigest()
    Path(out+'_selector.json').write_text(json.dumps(dict(probes=probes,selected=exe,scope='one necessary actual direct prior comparison; cold elapsed proxy; common denominator cache reused subsequently'),indent=2))
    print('SELECTOR',exe,[(v[0],v[1])for v in probes],flush=True)
    def cert(P0,k0,tag):
        nonlocal P,k
        # Canonicalize zero-ticket and charge actual record births.
        P1=[p for p,w in zip(P0,k0)if w];k1=[int(w)for w in k0 if w];b=packet(P1,k1)
        if len(b)>cap:return False
        t=Path(out+'_trial.bin');t.write_bytes(b);r=json.loads(subprocess.check_output([exe,path,str(curr),str(t),cd]))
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
            if p in P:continue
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
        # Once a new support was selected, jointly optimize all its ticket
        # transfers as one proposal. No repeated tiny exact replays of prior-only moves.
        if best[1] is not None:
            PP=[p for p,w in zip(best[1],best[2])if w];kk=[w for w in best[2]if w]
            L=np.array([row(*p)for p in PP]).T;m=L.max(axis=1);V=np.exp(L-m[:,None])
            w,ll=fitmix(V,m,np.asarray(kk,np.int32),st+budget)
            w=w.tolist()
            if score(PP,w)-8*len(packet([p for p,k0 in zip(PP,w)if k0],[k0 for k0 in w if k0]))>best[0]:
                best=(score(PP,w)-8*len(packet([p for p,k0 in zip(PP,w)if k0],[k0 for k0 in w if k0])),PP,w)
        return best
    while time.perf_counter()-st<budget:
        b=proposal(direct)
        if b[1] is None or not cert(b[1],b[2],'direct concentration prior'):break
    Path(out+'_direct.bin').write_bytes(curr.read_bytes());D=dict(P=P.copy(),k=k.copy(),wire=len(curr.read_bytes()),bits=-score(P,k),sec=time.perf_counter()-st);print('DIRECT_FROZEN',D,flush=True)
    # Global-memory experts initialized from actually paid direct concentrations,
    # not exhaustive Cartesian grid; all resource-safe β candidates for them.
    G=[]
    for a,b in P:
        if b is None:
            l=-(62-max(a,h));u=62-h-max(0,-a)
            G.extend((a,w)for w in range(l,u+1))
    while time.perf_counter()-st<budget:
        b=proposal(direct+G)
        if b[1] is None or not cert(b[1],b[2],'global memory program prior'):break
    Path(out+'_global.bin').write_bytes(curr.read_bytes());R=dict(direct=D,final=dict(P=P,k=k,wire=len(curr.read_bytes()),bits=-score(P,k)),trail=trail,seconds=time.perf_counter()-st,scope='new support births plus joint FP prior reoptimization; exact final candidate via sufficient count/shared denominator/cache; finite explored library, no global optimum')
    # Compare actual model price to strong BAS1 overrides; no conditional before.
    for t in ('direct','global'):
        R[t+'_vs_adapt']=json.loads(subprocess.check_output([exe,path,baseline,out+'_'+t+'.bin',cd]))
    Path(out+'.json').write_text(json.dumps(R,indent=2));print('FROZEN',R,flush=True)
if __name__=='__main__':fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],float(sys.argv[5]))
