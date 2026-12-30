"""Certify the possible improvement of ANY continuous document mixture over concrete root fold experts, without float-based trajectory deduplication. The empirical concavity tangent supplies a globally valid upper on log-likelihood gain from the frozen prior. All lower/upper vectors use IEEE binary64 round-to-nearest plus an outward neighboring float, with exact positive rational background/token factors. A finite-data audit, not a bound on new data or different architectures."""
from fractions import Fraction as F
import numpy as np, math,itertools,time
from record_fold import rows,folds,read,bgtrain
from raw_mixture_grammar import unpackprogram

def bracket(fr):
    h=float(fr);f=F.from_float(h)
    return (math.nextafter(h,-math.inf) if f>fr else h, math.nextafter(h,math.inf) if f<fr else h)
def probs(bg,d):
    h=[256,256];V=[]
    for b in d:
        n,k,c=bg[()];p=F(2*c[b]+1,2*n+256)
        for z in (1,2):
            f=bg.get(tuple(h[-z:]))
            if f:
                n,k,c=f;p=(c[b]+k*p)/(n+k)
        V.append(p);h=(h+[b])[-2:]
    return V
def atoms(ds,pp,o,i):
    out=[];gate=range(4);no=[(1-j/4,1-j/4) for j in gate]
    for d,p in zip(ds,pp):
        rr=rows(d,o,i);j=0;rs=[]
        for row,s,c in rr:
            mass=math.prod(p[j:j+len(s)]);j+=len(s)
            yes=[bracket(F(4-v,4)+F(v,4)/mass) for v in gate]
            rs.append((row,s,c,yes,no))
        out.append(rs)
    return out
def profile(RD,spec,pol):
    n=len(RD);o,i,a,ki,v,f=spec;ob=bytes([o]);K=len(ki)
    upper=np.ones((2,4,n));lower=np.ones_like(upper)
    for ix,rr in enumerate(RD):
        mem={}
        # Collect rows once and then outward solid products of exact-factor brackets.
        lo=[[1.]*4 for _ in range(2)];hi=[[1.]*4 for _ in range(2)]
        for t in range(len(rr)-1):
            r,s,closed,_,_=rr[t]
            if not closed:break
            key=tuple(r[k] for k in ki) if len(r)==a else None
            w=(key is not None and (not pol&2 or key not in mem))
            if w and not pol&1:mem[key]=r[v]
            x,_=read(mem,r,f,K)
            if w and pol&1:mem[key]=r[v]
            if x is None:continue
            _,y,c,yes,no=rr[t+1];z=x+ob;hit=(y==z if c else z.startswith(y));Fj=yes if hit else no;g=int(key is not None)
            for j in (1,2,3):
                lo[g][j]=max(0.,math.nextafter(lo[g][j]*Fj[j][0],-math.inf));hi[g][j]=math.nextafter(hi[g][j]*Fj[j][1],math.inf)
        lower[:,:,ix]=lo;upper[:,:,ix]=hi
    return lower,upper
def upper_sum(r):
    r=np.asarray(r,dtype=np.float64)
    while r.shape[-1]>1:
        if r.shape[-1]&1:r=np.concatenate((r,np.zeros(r.shape[:-1]+(1,))),axis=-1)
        r=np.nextafter(r[...,::2]+r[...,1::2],np.inf)
    return r[...,0]
def run(ds,seps,components):
    bg=bgtrain(ds);p=[probs(bg,d) for d in ds];n=len(ds)
    R={k:atoms(ds,p,*k) for k in itertools.permutations(seps,2)}
    den=np.zeros(n)
    for ticks,w in components:
        if w:
            s,g,pol=unpackprogram(w);lo,_=profile(R[s[:2]],s,pol)
            term=np.nextafter(lo[0,g[0]]*lo[1,g[1]],0.)
        else:term=np.ones(n)
        den=np.nextafter(den+np.nextafter((ticks/4)*term,0.),0.)
    assert np.all(den>0)
    hi=float(upper_sum(np.nextafter(1/den,np.inf)));calls=0
    ix,jx=np.array(list(itertools.product(range(4),repeat=2))).T
    for (o,i),rd in R.items():
        ar=sorted({len(r) for rr in rd for r,s,c,_,_ in rr if c and 2<=len(r)<=255})
        for a in ar:
            for k in range(1,a):
                for fields in itertools.permutations(range(a),k+1):
                    for f in folds(max(ar),k):
                        spec=(o,i,a,fields[:-1],fields[-1],f)
                        for pol in range(4):
                            _,up=profile(rd,spec,pol);diff=np.nextafter(up[0,ix]*up[1,jx],np.inf)
                            su=upper_sum(np.nextafter(diff/den,np.inf));hi=max(hi,float(max(su)));calls+=1
    gap=math.nextafter(hi-n,math.inf)
    return dict(calls=calls,nonzero_gate_programs=15*calls,documents=n,proved_gap_nats_upper=gap,no_extra_bit_pays=gap<.5,interpretation='concavity bound for any continuous weight vector on these programs; 0.5 < ln(2), not a generalization bound')
