"""Discover a spelling-addressed source role from causal latent antecedent responsibilities."""
from collections import defaultdict
import numpy as np, math
from affix_edges import dec,ID,measures,applyrule
from lexical_edges import var
def links(ds,rows,aff):
    rg=[(ID,aff['identity_gate'])]+[(dec(r),k) for r,k in aff['layers']]
    vocab={};keys=[];t=0;rec=[];base=[];ll=[]
    for raw in ds:
        allids=[[] for r,k in rg];ys=[defaultdict(list) for r,k in rg]
        for w,end,lp in measures(rows,raw,set(aff['mask'])):
            terms=[];lb=0.
            for j in reversed(range(len(rg))):
                r,k=rg[j];d=allids[j]
                if not d or not k:continue
                h=ys[j].get(w,[]) if end else [i for v,ii in ys[j].items() if v.startswith(w) for i in ii]
                if h:terms.append((lb+math.log(k/256)+math.log(len(h)/len(d)),tuple(d),tuple(h)))
                lb+=math.log1p(-k/256)
            b=lb+lp;mx=max([b]+[a for a,i,h in terms]);z=mx+math.log(math.exp(b-mx)+sum(math.exp(a-mx) for a,i,h in terms))
            base.append(math.exp(b-z));ll.append(z)
            for a,i,h in terms:rec.append((t,math.exp(a-z),i,h))
            if w and end:
                if w not in vocab:vocab[w]=len(keys);keys.append(w)
                i=vocab[w]
                for j,(r,k) in enumerate(rg):
                    v=applyrule(r,w)
                    if v is not None and k:allids[j].append(i);ys[j][v].append(i)
            t+=1
    return keys,rec,np.array(base),np.array(ll)
def feat(w,j):
    pos=j//2
    return (w[pos] if j%2==0 else w[-1-pos]) if pos<len(w) else 256
def dat(X,j):
    keys,rec,base,ll=X;ids=np.array([feat(w,j) for w in keys]);A=np.zeros((len(rec),257));B=A.copy();ts=[];cred=[]
    for e,(t,v,di,hi) in enumerate(rec):
        A[e]=np.bincount(ids[list(hi)],minlength=257)/len(hi);B[e]=np.bincount(ids[list(di)],minlength=257)/len(di)
        ts.append(t);cred.append(v)
    return A,B,np.array(ts,dtype=np.int64),np.array(cred)
def maskwire(j,S,e):return b'RW1'+var(j)+var(e)+var(len(S))+b''.join(var(x) for x in sorted(S))
def rates(z,a,b,ts,v,base):
    f=np.ones(len(a));i=b>0;f[i]=(a[i]+(1-a[i])*z)/(b[i]+(1-b[i])*z)
    return base+np.bincount(ts,weights=v*f,minlength=len(base)),f
def fit(X,axis_count=None):
    keys,rec,base,ll=X
    # two native endpoints cheapest; higher offsets are allowed. If limit supplied, only report tested scope.
    available=2*max(map(len,keys),default=0);lim=available if axis_count is None else min(available,axis_count)
    best=None;bestval=0.;evals=0;axes=0
    if not rec:return None,dict(axes=0,evaluations=0)
    for j in range(lim):
        A,B,ts,v=dat(X,j);delta=(A-B).T@v;non=np.where((A+B).sum(0)>0)[0]
        if len(non)<2:continue
        axes+=1
        # top-k maximizes derivative for cardinality k at neutral positive gate, not global best finite-weight subset.
        order=sorted(non,key=lambda b:(-delta[b],b));a=np.zeros(len(rec));b=a.copy()
        for k,x in enumerate(order[:-1],1):
            a+=A[:,x];b+=B[:,x];S=order[:k];zl,_=rates(0.,a,b,ts,v,base);e=1
            while True:
                # Uniform upper for any larger exponent from monotonic component bounds. Cap encoded if float64 becomes inconclusive.
                rr,f=rates(math.ldexp(1.,-e),a,b,ts,v,base);ev=float(np.log(rr).sum());evals+=1
                price=len(maskwire(j,S,e))*8*math.log(2);net=ev-price
                if net>bestval+1e-10:
                    bestval=net;best=dict(axis=j,bytes=[int(x) for x in sorted(S)],shift=e,raw_gain=ev,wire=len(maskwire(j,S,e)),net=net)
                f_inf=np.divide(a,b,out=np.ones_like(a),where=b>0)
                upper=base+np.bincount(ts,weights=v*np.maximum(f,f_inf),minlength=len(base))
                if float(np.log(upper).sum())-(len(maskwire(j,S,e+1))*8*math.log(2))<=bestval+1e-9:break
                if e>=1022:break
                e+=1
    return best,dict(axes=axes,available=available,scope_endpoints=lim,evaluations=evals,correct_edges=len(rec))
def score(X,head):
    keys,rec,base,ll=X
    if head is None or not rec:return np.zeros(len(base))
    A,B,ts,v=dat(X,head['axis']);S=head['bytes'];a=A[:,S].sum(1);b=B[:,S].sum(1)
    p,_=rates(math.ldexp(1.,-head['shift']),a,b,ts,v,base);return np.log(p)
