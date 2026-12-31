"""Positive exact-in-real-arithmetic positional kernel learning from raw next-byte likelihood.
All D=4 column-substochastic one/two-state recurrence coefficients, primitive readout ratios.
Equivalent kernels deduplicated algebraically, before observing scores. Float log implementation.
"""
import json,base64,math,time,sys,itertools
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import gcd
import numpy as np
D=4
def wire(r,M,v,k,g):
    return bytes([1,r,k,g,*[int(x) for row in M for x in row],*v])
def candidates():
    found={};raw=0
    for r in (1,2):
      cols=[x for x in itertools.product(range(D+1),repeat=r) if sum(x)<=D]
      vv=[x for x in itertools.product(range(D+1),repeat=r) if any(x) and gcd(*x)==1] if r==2 else [(1,)]
      for c in itertools.product(cols,repeat=r):
        M=tuple(zip(*c));u=[1]+[0]*(r-1);a=[]
        for d in range(4):
            a.append(tuple(u));u=[sum(M[i][j]*u[j] for j in range(r)) for i in range(r)]
        for v in vv:
            raw+=1;w=[F(sum(x*y for x,y in zip(v,z)),D**d) for d,z in enumerate(a)]
            z=next((x for x in w if x),0)
            if not z:continue
            key=tuple(x/z for x in w)
            x=(r,M,v);b=wire(r,M,v,0,0)
            if key not in found or (len(b),b)<(len(found[key][0]),found[key][0]):found[key]=(b,x)
    return [x for b,x in found.values()],raw
def bgtrain(ds,n):
    C=defaultdict(Counter)
    for d in ds:
        h=[256]*n
        for y in d:
            for k in range(n+1):C[tuple(h[-k:]) if k else ()][y]+=1
            h=(h+[y])[-n:] if n else []
    return {k:(sum(c.values()),len(c),c) for k,c in C.items()}
def bgtrace(B,d,n):
    h=[256]*n;ret=[]
    for y in d:
        c,z,co=B[()];p=(co[y]+.5)/(c+128)
        for k in range(1,n+1):
            if q:=B.get(tuple(h[-k:])):
                c,z,co=q;p=(co[y]+z*p)/(c+z)
        ret.append(math.log(p));h=(h+[y])[-n:] if n else []
    return np.array(ret)
def logs(x):
    a=np.full(x.shape,-np.inf);np.log(x,where=x>0,out=a);return a
def setup(C,L):
    """One replay per distinct transition in each rank, readout projections grouped."""
    groups=[]
    for r in (1,2):
      specs=[x for x in C if x[0]==r]
      if not specs:continue
      matrices=sorted({x[1] for x in specs});mid={m:i for i,m in enumerate(matrices)}
      M=np.array(matrices,dtype=float)/D;lm=logs(M);n=len(M)
      powers=np.full((L+1,n,r,r),-np.inf)
      for i in range(r):powers[0,:,i,i]=0.
      for d in range(1,L+1):
        powers[d]=np.logaddexp.reduce(lm[:,:,:,None]+powers[d-1][:,None,:,:],axis=2)
      ix=np.array([mid[x[1]] for x in specs]);lv=logs(np.array([x[2] for x in specs],float))
      groups.append((r,specs,lm,powers,ix,lv))
    return groups
def evolve(G,d,lB,k,gates):
    r,specs,lM,P,ix,lv=G;N=len(lM);V=len(specs);hist=[256]*k;state={};empty=np.full((N,r),-np.inf);out=np.zeros((V,len(gates)));total_fallback=0
    def query(key,t):
      old=state.get(key)
      if old is None:return empty
      j,z=old
      return np.logaddexp.reduce(P[t-j]+z[:,None,:],axis=2)
    def put(key,z,t):
      w=np.logaddexp.reduce(lM+z[:,None,:],axis=2);w[:,0]=np.logaddexp(w[:,0],0.);state[key]=(t+1,w)
    gate=np.array(gates)
    logg=logs(gate);log1g=np.log1p(-gate)
    for t,y in enumerate(d):
      key=tuple(hist);totkey=(key,None);hitkey=(key,y);a=query(totkey,t);b=query(hitkey,t)
      den=np.logaddexp.reduce(lv+a[ix],axis=1);num=np.logaddexp.reduce(lv+b[ix],axis=1)
      q=np.full(V,lB[t])
      with np.errstate(invalid='ignore'):
        np.subtract(num,den,out=q,where=np.isfinite(den))
      total_fallback+=int((~np.isfinite(den)).sum())
      # All possible positive model probabilities are evaluated by stable log mixture.
      out+=np.logaddexp(log1g[None,:]+lB[t],logg[None,:]+q[:,None])-lB[t]
      put(totkey,a,t);put(hitkey,b,t)
      hist=(hist+[y])[-k:] if k else []
    return out,total_fallback
def score(ds,C,keys,baseorder,base=None,gates=(0,.25,.5,.75)):
    B=base or bgtrain(ds,baseorder);p=[bgtrace(B,d,baseorder) for d in ds];L=max(map(len,ds));groups=setup(C,L)
    out={k:[] for k in keys};counts=0
    for k in keys:
      for G in groups:
        a=np.zeros((len(G[1]),len(gates)))
        for d,b in zip(ds,p):
            z,f=evolve(G,d,b,k,gates);a+=z;counts+=f
        out[k].extend((x,val) for x,val in zip(G[1],a))
    return out,-sum(float(z.sum()) for z in p),counts
def pick(out,gates):
    best={r:dict(net=0.,gain=0.,active=False) for r in (1,2)}
    for k,vals in out.items():
      for (r,M,v),z in vals:
        for j,gain in enumerate(z):
          b=wire(r,M,v,k,j);net=float(gain)-len(b)*8*math.log(2)
          if net>best[r]['net']:best[r]=dict(net=net,gain=float(gain),active=True,wire_hex=b.hex(),wire_bytes=len(b),rank=r,transition=M,readout=v,key_order=k,tick=j)
    return best
def parse(h):
    z=bytes.fromhex(h);_,r,k,g=z[:4];M=tuple(tuple(z[4+r*i:4+r*(i+1)]) for i in range(r));v=tuple(z[4+r*r:]);return r,M,v,k,g
def load(p):return [base64.b64decode(s) for s in json.load(open(p))['docs_base64']]
def main(tr,te):
    t=time.perf_counter();ds=load(tr);ev=load(te);C,raw=candidates();gates=(0,.25,.5,.75);B2=bgtrain(ds,2);B4=bgtrain(ds,4)
    print('raw and unique',raw,len(C),Counter(x[0] for x in C),file=sys.stderr,flush=True)
    out,N,fb=score(ds,C,range(3),2,B2,gates);fit=time.perf_counter()-t;win=pick(out,gates)
    # Unweighted positive kernel constrained comparator, same grid and all context choices.
    static=[(1,((D,),),(1,))];s0,_,_=score(ds,static,range(3),2,B2,gates)
    const=pick(s0,gates)[1];ans={}
    for k,z in [('rank1',win[1]),('rank2',win[2]),('unweighted',const)]:
        if not z['active']:continue
        r,M,v,h,j=parse(z['wire_hex'])
        row={}
        for n,B in [(2,B2),(4,B4)]:
            s,L,_=score(ev,[(r,M,v)],[h],n,B,gates);gain=float(s[h][0][1][j]);z0=sum(map(len,ev))*math.log(2)
            row[str(n)]=dict(baseline_bpb=L/z0,learned_bpb=(L-gain)/z0,gain_nats=gain)
        ans[k]=row
    print(json.dumps(dict(raw_candidates=raw,unique_equivalent_kernels=len(C),rank_counts=Counter(x[0] for x in C),train_bytes=sum(map(len,ds)),other_rows_bytes=sum(map(len,ev)),train_bg_bpb=N/(sum(map(len,ds))*math.log(2)),best_by_rank=win,unweighted=const,previous_used_other_rows=ans,numerical_fallback_instances=fb,fit_s=fit,total_s=time.perf_counter()-t,no_official_final=True),indent=2))
if __name__=='__main__':main(*sys.argv[1:])

