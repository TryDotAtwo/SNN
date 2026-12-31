"""Exact finite edit optimum for compiled positive rational likelihoods.
Shared normalizer factors, signed log elasticity, Descartes interval variation.
No corpus or fixed neural architecture.
"""
from fractions import Fraction as F
from collections import Counter
from math import comb
import mixture_power as P
from shared_rat_graph import Arithmetic,Limit,peval,split,poly,scale,Rat,Rational,ONE,ZERO,signed_score,path_elasticity

class Objective:
    """Product of graph partition/marginal masses with signed integral counts.
    A negative weight is a divisor, required positive on the domain x>0.
    """
    def __init__(self,rows):
        self.zero=False;self.E=0;self.const=Counter();self.f=Counter()
        self.log=Counter();self.pcache={};self.mcache={}
        for r,w in rows:
            assert isinstance(w,int)
            if not w:continue
            if not r.p:
                assert w>0,"zero partition"
                self.zero=True;continue
            self.factor(r.p,w)
            for q,m in r.d:self.factor(q,-w*m)
        self.f=Counter({p:w for p,w in self.f.items()if w})
        self.const=Counter({p:w for p,w in self.const.items()if w})
        self.log['distinct_dynamic_factors']=len(self.f)
        self.log['derivative_degree_bound']=sum(p[-1][0]for p in self.f)
        self.log['largest_abs_multiplicity']=max((abs(w)for w in self.f.values()),default=0)
    def factor(self,p,w):
        j,c,q=split(p);self.E+=j*w
        if c!=1:self.const[c]+=w
        if q!=ONE:self.f[q]+=w
    def ev(self,p,x):
        key=p,x
        if key not in self.pcache:
            self.pcache[key]=peval(p,x);self.log['polynomial_eval_terms']+=len(p)
        return self.pcache[key]
    def score(self,x,bits):
        x=F(x);assert x>0 and isinstance(bits,int)and bits>=0
        if self.zero:return P.zero()
        rows=list(self.const.items())+[(x,self.E)]
        rows.extend((self.ev(p,x),w)for p,w in self.f.items())
        self.log['score_calls']+=1
        return signed_score(rows,bits)
    def mu(self,p,x,A):
        key=p,x
        if key not in self.mcache:
            A.charge(2*len(p),'elasticity_terms')
            j=poly((i,i*c)for i,c in p if i)
            self.mcache[key]=peval(j,x)/self.ev(p,x)
        return self.mcache[key]
    def range(self,lo,hi,A):
        """d log objective / d log x in exact interval, derivative wrt
        log x of log positive polynomial = exponent mean, monotone in x.
        """
        s=t=F(self.E)
        for p,w in self.f.items():
            a,b=self.mu(p,lo,A),self.mu(p,hi,A)
            assert a<=b
            if w>0:s+=w*a;t+=w*b
            else:s+=w*b;t+=w*a
        return s,t
    def derivative(self,A):
        """Positive denom product of DISTINCT dynamic factors. Signed numerator
        of log derivative, degree ≤ sum of their degrees (multiplicity does
        not increase degree). Balanced exact product+sum tree.
        """
        T=[]
        for p,w in self.f.items():
            A.charge(len(p),'derivative_leaf_terms')
            T.append((p,poly((i,w*i*c)for i,c in p if i)))
        if not T:return poly(((0,self.E),))
        while len(T)>1:
            V=[]
            for j in range(0,len(T),2):
                if j+1==len(T):V.append(T[j]);continue
                a,u=T[j];b,v=T[j+1]
                V.append((A.mul(a,b),A.add(A.mul(u,b),A.mul(a,v))))
            T=V
        p,d=T[0]
        A.charge(len(p),'derivative_scale_terms')
        d=A.add(d,scale(p,self.E))
        # Positive x**shift does not affect signs or positive roots.
        if d:d=tuple((i-d[0][0],c)for i,c in d)
        assert not d or d[-1][0]<=self.log['derivative_degree_bound']
        return d

def variation(p,lo,hi,A):
    """Exact sign sequence of degree-d Bernstein coefficients on [lo,hi].
    Möbius t=u/(1+u) gives Descartes positive-root count for open interval.
    Endpoint zero coefficients skipped. Returns changes and endpoint-near signs.
    """
    assert 0<lo<hi
    if not p:return 0,0,0
    d=p[-1][0];A.charge((d+1)*(d+2),'bernstein_transform_terms')
    # Dense algebra only after declared coefficient-work charge.
    H=dict(p);c=[H.get(d,F(0))];w=hi-lo
    for k in range(d-1,-1,-1):
        r=[F(0)]*(len(c)+1)
        for j,a in enumerate(c):r[j]+=lo*a;r[j+1]+=w*a
        r[0]+=H.get(k,0);c=r
    assert len(c)==d+1
    b=[sum(c[k]*F(comb(i,k),comb(d,k))for k in range(i+1))for i in range(d+1)]
    S=[1 if a>0 else -1 for a in b if a]
    assert S
    return sum(a!=b for a,b in zip(S,S[1:])),S[0],S[-1]

def optimize(obj,candidates,analysis_budget='auto'):
    """Global exact finite optimum. candidates=(key, positive rational x,
    actual nonnegative integer code bits), already resource-feasible.
    Equal-price subgrids may skip different price points; only their hull
    matters for derivative certificate. Ties need not have a fixed ordering.
    """
    X=[(k,F(x),b)for k,x,b in candidates];assert X and all(x>0 and isinstance(b,int)and b>=0 for k,x,b in X)
    group={}
    for r in X:group.setdefault(r[2],[]).append(r)
    if obj.zero:return P.zero(),X[0],{'zero_likelihood':1,'grid':len(X)}
    direct=sum(max(1,len(p))for p in obj.f)+len(obj.const)+1
    if analysis_budget=='auto':analysis_budget=direct*len(X)
    A=Arithmetic(analysis_budget);L=Counter(grid=len(X));D=None;disabled=False
    if not obj.f and obj.E==0:
        v=min(X,key=lambda r:r[2]);z=obj.score(v[1],v[2]);return z,v,dict(L,constant_law=1,evaluated=1)
    cache={};best=None;ans=None
    def evaluate(r):
        nonlocal best,ans
        k,x,b=r;t=x,b
        if t not in cache:
            cache[t]=obj.score(x,b);L['evaluated']+=1
        z=cache[t]
        if best is None or z>best:best,ans=z,r
        return z
    def scan(G,i,j):
        for t in range(i,j+1):evaluate(G[t])
        L['fallback_grid_cells']+=j-i+1
    def peak(G,i,j):
        # Unique interior max of positive continuous function ⇒ strict rise
        # then strict fall. At most one adjacent crossing comparison.
        while i<j:
            m=(i+j)//2
            if evaluate(G[m])<evaluate(G[m+1]):i=m+1
            else:j=m
        evaluate(G[i])
    for b,G0 in group.items():
        # Duplicate numerical replacements at identical code price are ties.
        G=sorted({r[1]:r for r in G0}.values(),key=lambda r:r[1])
        Q=[(0,len(G)-1)]
        while Q:
            i,j=Q.pop();L['intervals']+=1
            if j-i<=1:scan(G,i,j);continue
            if disabled:scan(G,i,j);continue
            lo,hi=G[i][1],G[j][1]
            try:
                a,c=obj.range(lo,hi,A)
                if a>=0:
                    evaluate(G[j]);L['elasticity_monotone']+=1;continue
                if c<=0:
                    evaluate(G[i]);L['elasticity_monotone']+=1;continue
                if D is None:D=obj.derivative(A)
                v,s,t=variation(D,lo,hi,A)
                if v==0:
                    evaluate(G[j]if s>0 else G[i]);L['descartes_monotone']+=1;continue
                if v==1:
                    assert s!=t
                    if s>0:peak(G,i,j);L['descartes_peak']+=1
                    else:evaluate(G[i]);evaluate(G[j]);L['descartes_valley']+=1
                    continue
                m=(i+j)//2;Q.extend(((i,m),(m+1,j)));L['split_intervals']+=1
            except Limit:
                disabled=True;L['symbolic_analysis_refused']+=1;scan(G,i,j)
    assert best is not None
    return best,ans,dict(L,analysis=dict(A.log),objective=dict(obj.log),
                         signed_derivative_degree=None if D is None else(D[-1][0]if D else 0))

def bounded_replay(queries,candidates,budget='auto',force_scan=False):
    """No rational polynomial compiler. Exact interval min/max latent path
    elasticity from the same VE graph; monotonic intervals endpoint-only,
    other intervals split or full scalar replay after operation refusal.
    """
    Q=tuple(queries);X=tuple(candidates);G=list(dict.fromkeys(g for g,w in Q))
    direct=sum(g.estimate['scalar_scheduled_ops']+g.estimate['leaf_terms']for g in G)*len(X)
    if budget=='auto':budget=direct
    A=Arithmetic(budget);L=Counter();S=Counter();cache={};best=None;ans=None;disabled=force_scan
    def evaluate(r):
        nonlocal best,ans
        k,x,b=r
        if x not in cache:
            M={}
            for g in G:
                v,log=g.numeric(x);M[g]=v
                for q,z in log.items():
                    if q.startswith('peak_')or q.startswith('largest_'):S[q]=max(S[q],z)
                    else:S[q]+=z
            cache[x]=signed_score(((M[g],w)for g,w in Q),0)
        v=cache[x].with_bits(b)
        if best is None or v>best:best,ans=v,r
        return v
    def scan(C,i,j):
        for t in range(i,j+1):evaluate(C[t])
        L['replay_grid_cells']+=j-i+1
    groups={}
    for r in X:groups.setdefault(r[2],[]).append(r)
    for b,C0 in groups.items():
        C=sorted({r[1]:r for r in C0}.values(),key=lambda r:r[1])
        todo=[(0,len(C)-1)]
        while todo:
            i,j=todo.pop();L['path_intervals']+=1
            if j-i<=1 or disabled:scan(C,i,j);continue
            try:
                lo,hi=C[i][1],C[j][1];R={};a=z=F(0);zero=False
                for g in G:
                    v,log=path_elasticity(g,lo,hi,A);R[g]=v
                    for q,n in log.items():
                        if q.startswith('peak_')or q.startswith('largest_'):L[q]=max(L[q],n)
                        else:L[q]+=n
                for g,w in Q:
                    if R[g]is None:
                        assert w>0,"zero partition"
                        zero=True;continue
                    x,y=R[g]
                    if w>0:a+=w*x;z+=w*y
                    else:a+=w*y;z+=w*x
                if zero:
                    # Positive-x support does not change; all scores zero.
                    evaluate(C[i]);L['zero_interval']+=1;continue
                if a>=0:evaluate(C[j]);L['path_monotone']+=1;continue
                if z<=0:evaluate(C[i]);L['path_monotone']+=1;continue
                m=(i+j)//2;todo.extend(((i,m),(m+1,j)));L['path_splits']+=1
            except Limit:
                disabled=True;L['path_analysis_refused']+=1;scan(C,i,j)
    return best,ans,dict(L,analysis=dict(A.log),numeric=dict(S,distinct_replays=len(cache)))


def select(queries,candidates,compile_budget='auto',analysis_budget='auto',
           force=None,allowed=lambda key,x,bits:True):
    """Exact marginal/partition-normalized likelihood over finite menu.
    Query list (Graph, signed integer multiplicity). Common graph factors and
    routing fixed; structural edits that change support must recompile union.
    Candidate code/physical resource rules supplied by caller. Structural
    operation estimate chooses symbolic compilation and caps coefficient work;
    scalar exact VE for every remaining candidate is always fallback.
    """
    X=[]
    for k,x,b in candidates:
        x=F(x);assert x>0 and isinstance(b,int)and b>=0
        if allowed(k,x,b):X.append((k,x,b))
    if not X:return None,None,{'infeasible':True}
    Q=tuple((g,w)for g,w in queries if w);assert all(isinstance(w,int)for g,w in Q)
    unique=list(dict.fromkeys(g for g,w in Q))
    structural=sum(g.estimate['scalar_scheduled_ops']+g.estimate['leaf_terms']for g in unique)*len(X)
    if compile_budget=='auto':compile_budget=structural
    L={'scalar_scheduled_grid_ops':structural,'graphs':len(unique),'grid':len(X),
       'source_cells':sum(g.estimate['source_cells']for g in unique),
       'max_bag':max((g.estimate['largest_bag_cells']for g in unique),default=0)}
    if force not in ('scalar','bounds'):
        R=Rational(compile_budget);M={}
        try:
            for g in unique:M[g]=g.symbolic(R)[0]
            L['compile']=dict(R.log);L['method']='symbolic'
            obj=Objective((M[g],w)for g,w in Q)
            v,r,log=optimize(obj,X,analysis_budget)
            L['optimization']=log
            return v,r,L
        except Limit:
            L['compile']=dict(R.log);L['compile_refused']=True
    v,r,M=bounded_replay(Q,X,analysis_budget,force_scan=(force=='scalar'))
    L['method']='scalar'if force=='scalar'else'interval_replay'
    L['replay']=M
    return v,r,L
