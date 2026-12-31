"""Teacher-forced exact structure scores for discrete finite-key softmax attention.
FP for training selection; certified integer semantics in CAT1 reference.
"""
import numpy as np,math,heapq,time
from pretrain_architecture_categorical_attention_codec_20261231 import pack
L2=math.log(2)
class Trace:
 def __init__(self,source,raw,page):
    self.raw=bytes(raw);self.page=page;n=len(raw);self.y=np.frombuffer(raw,np.uint8).astype(int)
    self.q=np.roll(self.y,1);self.q[::page]=256;self.by=[(int(k),np.where(self.q==k)[0]) for k in np.unique(self.q)]
    dtype=np.min_scalar_type(max(min(page,n),1));self.C=np.zeros((n,257),dtype=dtype);self.H=np.zeros_like(self.C);self.b=np.empty(n)
    for t,(k,y) in enumerate(zip(self.q,self.y)):
        if t%page==0:c=np.zeros(257,dtype=dtype);h=np.zeros((257,256),dtype=dtype);source.reset()
        self.C[t]=c;self.H[t]=h[:,y];self.b[t]=source.mass(y)/65536.;source.observe(y);c[k]+=1;h[k,y]+=1
    self.offset=np.arange(n)%page;self.nonempty=self.offset>0
 def score_matrix(self,diag,rec):
    s=np.eye(257,dtype=int)*diag
    for Q,K,e in rec:s[np.ix_(list(Q),list(K))]+=e
    return s
 def nd(self,w,K=None,Q=None):
    n=len(self.y);d=np.empty(n);a=np.empty(n)
    if K is not None:K=np.array(sorted(K),dtype=int)
    for k,t in self.by:
        row=w[k]
        if Q is not None and k not in Q:a[t]=d[t]=0;continue
        if K is not None:
            a[t]=self.H[np.ix_(t,K)]@row[K];d[t]=self.C[np.ix_(t,K)]@row[K]
        else:a[t]=self.H[t]@row;d[t]=self.C[t]@row
    return a,d
 def attention(self,n,d):
    return np.divide(n,d,out=self.b.copy(),where=(d>0))
 def rate(self,att):
    h=att/self.b-1;lo=0;hi=256
    while hi-lo>1:
        t=(lo+hi)//2
        if (h/(1+(t/256)*h)).sum()>0:lo=t
        else:hi=t
    def ev(t):return float(np.log1p((t/256)*h).sum())
    a=ev(lo);b=ev(hi) if hi<256 else -math.inf
    return (lo,a) if a>=b else (hi,b)
 def optimize_exp(self,n0,d0,n1,d1,lo=-128,hi=127):
    cache={};best=(-math.inf,None,None)
    def linear(e):
        if e not in cache:
            u=2.**e;a=self.attention(n0+u*n1,d0+u*d1);t,g=self.rate(a);cache[e]=(a,t,g)
        return cache[e]
    # Endpoint optimistic per-event target att for this affine fraction. Floating upper not a formal certificate.
    def evaluate(e):
        nonlocal best
        a,t,g=linear(e)
        if g>best[0]+1e-9 or (abs(g-best[0])<=1e-9 and (best[1] is None or (abs(e),e)<(abs(best[1]),best[1]))):best=(g,e,t)
    if lo>hi:return best
    for e in set([lo,hi,min(hi,max(lo,0))]):evaluate(e)
    stack=[(lo,hi)]
    while stack:
        l,r=stack.pop()
        if r<=l+1:continue
        a=linear(l)[0];b=linear(r)[0];_,upper=self.rate(np.maximum(a,b))
        if upper<=best[0]+1e-9:continue
        m=(l+r)//2;evaluate(m);stack.extend([(l,m),(m,r)])
    return best
 def gradient(self,w,den,att,t):
    g=t/256;p=self.b*(1-g)+att*g
    # If OFF, use the exact derivative of potential cache gain at infinitesimal positive gate,
    # i.e. p=b; scale is irrelevant to rectangle proposal, not evidence acceptance.
    h=np.divide(1,den*p,out=np.zeros_like(den),where=(den>0));M=np.zeros((257,257))
    for k,j in self.by:
        M[k]=w[k]*(h[j]@self.H[j]-(h[j]*att[j])@self.C[j])
    return M
 def payload(self,diag,rec):
    s=self.score_matrix(diag,rec);w=np.exp2(s-s.max(axis=1,keepdims=True));w,j=np.unique(w,axis=0,return_inverse=True)
    n=len(self.y);out=np.empty((n,256))
    for t,(q,y) in enumerate(zip(self.q,self.y)):
        if t%self.page==0:H=np.zeros((len(w),256))
        z=H[j[q]];D=z.sum()
        if D:out[t]=z/D
        else:out[t]=0
        H[:,y]+=w[:,q]
    return out
def rects(M):
    out=[];u,s,vt=np.linalg.svd(M,full_matrices=False)
    for sign in (1,-1):
        A=sign*M;chosen=None
        for seed in (vt[0]>0,vt[0]<0):
            a=seed.copy();old=-math.inf
            while True:
                q=A[:,a].sum(axis=1)>0;k=A[q].sum(axis=0)>0
                val=A[np.ix_(q,k)].sum()
                if val<=old or np.array_equal(a,k):break
                old=val;a=k
            if q.any() and k.any() and (chosen is None or val>chosen[0]):chosen=(val,set(np.flatnonzero(q)),set(np.flatnonzero(k)))
        if chosen:out.append((chosen[1],chosen[2],sign))
    return out
def train_structure(z,budget):
    zero=np.arange(len(z.y));eqn=z.H[zero,z.q].astype(float);eqd=z.C[zero,z.q].astype(float)
    allhit=z.H.sum(axis=1).astype(float);alld=z.offset.astype(float)
    tc,gc=z.rate(z.attention(allhit,alld));blank=(0,0,[],{},0.)
    cache=(tc,0,[],{},gc);dg,e,te=z.optimize_exp(allhit-eqn,alld-eqd,eqn,eqd)
    diag=(te,e,[],{},dg);wire=lambda c:pack(*c[:4])
    def net(c):return c[4]-8*L2*len(wire(c))
    cq=max((blank,cache,diag),key=net);log=[];ns=0
    while True:
        t,e,rec,val,m0=cq;s=z.score_matrix(e,rec);w=np.exp2(s-s.max(axis=1,keepdims=True));N,D=z.nd(w)
        M=z.gradient(w,D,z.attention(N,D),t);best=cq
        for Q,K,sg in rects(M):
            if any(Q==q and K==k for q,k,_ in rec):continue
            s1=s[np.ix_(sorted(Q),sorted(K))];a=-128-int(s1.min());b=127-int(s1.max())
            lo=max(-128,a,-128 if sg<0 else 1);hi=min(127,b,-1 if sg<0 else 127)
            if lo>hi:continue
            # Compute BOTH nonnegative halves separately: avoid catastrophic cancellation for very concentrated weights.
            A,B=z.nd(w,K,Q);Ac,Bc=z.nd(w,set(range(257))-K,Q);other=np.array([int(q) not in Q for q in z.q]);Ac[other]=N[other];Bc[other]=D[other]
            g,ex,tnew=z.optimize_exp(Ac,Bc,A,B,lo,hi);trial=(tnew,e,rec+[(Q,K,ex)],{},g);ns+=1
            if len(wire(trial))<=budget and net(trial)>net(best)+1e-8:best=trial
        if best is cq:break
        cq=best;log.append(dict(steps=len(cq[2]),gain=cq[4],net=net(cq),bytes=len(wire(cq))))
    return cq,dict(off=blank,cache=cache,eq_best=max((blank,cache,diag),key=net)),dict(steps=log,tested_rectangles=ns)

def train_values(z,struct,budget):
    t,diag,rec,val,g0=struct
    if not t:return struct,dict(scanned=0,accepted=0)
    h=z.payload(diag,rec);y=z.y;ix=np.arange(len(y));u=t/256
    p=(1-u)*z.b+u*h[ix,y];p[~z.nonempty]=z.b[~z.nonempty]
    val={};by=[np.where(y==q)[0] for q in range(256)];seen=np.unique(y);moves=[];cand=0
    def scores(weights,current):
        return np.bincount(y,weights=weights/current,minlength=256)
    # Initial order is a proposal, not a certified order after other rows have moved.
    priority=[]
    for v in seen:
        a=scores(u*h[:,v],p);priority.append((float(a.max()-a[v]),int(v)))
    for _,v in sorted(priority,key=lambda z:(-z[0],z[1])):
        w=u*h[:,v];g=scores(w,p);zbest=int(g.argmax())
        # Tangent gain upper for any possible replacement of this formerly identity row.
        if g[zbest]-g[v]<=4*8*L2:continue
        cand+=1;base=p.copy();base[by[v]]-=w[by[v]]
        # Positive reserved BG and actual data guarantee positivity.
        assert np.all(base>0)
        a=w/base;unit=np.zeros(256,dtype=int);unit[v]=255
        def objective(row):
            r=base+w*row[y]/255
            return float(np.log(r/p).sum()),r
        # Exact conditional continuous/discrete-first method for the strongest simple pair proposal.
        ii=by[zbest];jj=by[v];aa=a[ii];bb=a[jj];lo=0;hi=255
        while hi-lo>1:
            n=(lo+hi)//2;slope=(aa/(255+n*aa)).sum()-(bb/(255+(255-n)*bb)).sum()
            if slope>=0:lo=n
            else:hi=n
        trial=[]
        for n in (lo,hi):
            b=unit.copy();b[v]-=n;b[zbest]+=n;trial.append(b)
        # For the full row, the ticket utility G_j(n)=Σ_{target=j} log(1+n*a_i/255)
        # is separable discretely concave. Heap picks maximum still available marginal 255 times.
        first=np.bincount(y,weights=np.log1p(a/255),minlength=256);heap=[(-first[j],j) for j in range(256)];heapq.heapify(heap)
        row=np.zeros(256,dtype=int)
        for _t in range(255):
            _,j=heapq.heappop(heap);row[j]+=1;aj=a[by[j]]
            nxt=float(np.log1p(aj/(255+row[j]*aj)).sum());heapq.heappush(heap,(-nxt,j))
        trial.append(row);basewire=len(pack(t,diag,rec,val));best=(0.,None,None,0.)
        for r in trial:
            if np.array_equal(r,unit):continue
            g,pr=objective(r);wire=len(pack(t,diag,rec,{**val,v:r}))
            net=g-(wire-basewire)*8*L2
            if wire<=budget and net>best[0]+1e-8:best=(net,r,pr,g)
        if best[1] is not None:
            _,r,p,gg=best;val[v]=r;moves.append(dict(v=v,support=int((r>0).sum()),gain=gg,net=best[0]))
    # Refit gate for learned contents, independent of training order. Empty memory always uses source.
    att=(p-(1-u)*z.b)/u;att[~z.nonempty]=z.b[~z.nonempty];att=np.maximum(att,0)
    rt,rg=z.rate(att)
    return (rt,diag,rec,val,rg),dict(scanned=cand,accepted=len(moves),moves=moves)
