"""Decision-directed bounded-width per-state Bayesian expert odds.
No latent expert is pruned by small posterior mass. Exact run fallback.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from expert_dyadic import Arithmetic,Box,D,Limit,intersection,compare_positive
from expert_runs import Runs,prior,experts,paired_block,exact_key,key_size
import mixture_power as P
from copy import deepcopy

def merge_log(dst,src):
    for k,v in src.items():
        if k.startswith('largest_')or k.startswith('max_'):dst[k]=max(dst[k],v)
        else:dst[k]+=v

def coefs(B,X,A):
    return A.sum(A.mul(A.cast(b),A.exact(c))for b,c in zip(B,X)if c)
def contrast(B,coeff,A):
    p=coefs(B,[max(x,0)for x in coeff],A)
    n=coefs(B,[max(-x,0)for x in coeff],A)
    return p,n
def try_argmax(B,pi,V,A):
    K=len(V[0]);J=len(B)
    W=tuple(A.mul(A.cast(b),A.exact(w))for b,w in zip(B,pi))
    # Concentration shortcut: dominant expert's own margin pays worst-case
    # all rival expert mass (all probability differences in [-1,1]).
    j=max(range(J),key=lambda j:W[j].lo)
    if K==1:return 0,'one_symbol'
    o=sorted(range(K),key=lambda i:(V[j][i],-i),reverse=True)
    m=V[j][o[0]]-V[j][o[1]]
    if m>0 and A.mul(W[j],A.exact(m)).lo>A.sum(W[i]for i in range(J)if i!=j).hi:
        return o[0],'posterior_margin'
    # Best guaranteed lower mass is a provisional winner; contrast avoids
    # losing common terms. Strict/weak tests respect smallest-ID tie rule.
    Y=[coefs(W,[V[j][i]for j in range(J)],A)for i in range(K)]
    w=max(range(K),key=lambda i:(Y[i].lo,-i))
    while True:
        known_better=None;unknown=False
        for y in range(K):
            if y==w:continue
            d=[pi[j]*(V[j][w]-V[j][y])for j in range(J)]
            p,n=contrast(B,d,A)
            if p.lo>n.hi or (w<y and p.lo>=n.hi):continue
            if p.hi<n.lo or (y<w and p.hi<=n.lo):
                known_better=y;break
            unknown=True
        if known_better is not None:w=known_better;continue
        if not unknown:return w,'contrast'
        return None,'unresolved'

def grouped_coeff(B,keys,A):
    """Intersect equivalent exact odds intervals, return groups and boxes."""
    G={}
    for j,k in enumerate(keys):G.setdefault(k,[]).append(j)
    I=tuple(G.values());Z=[]
    for group in I:
        b=A.cast(B[group[0]])
        for j in group[1:]:b=intersection(b,A.cast(B[j]))
        Z.append(b)
    return I,tuple(Z)

def grouped_argmax(B,pi,V,keys,A):
    I,Z=grouped_coeff(B,keys,A);K=len(V[0])
    # Need no normalized new expert distribution; group coefficients are
    # exact sums π_j p_j(y) sharing a common likelihood ratio.
    C=tuple(sum(pi[j]for j in g)for g in I)
    X=[]
    for g,c in zip(I,C):
        X.append(tuple(sum(pi[j]*V[j][y]for j in g)/c for y in range(K)) if c else V[g[0]])
    return try_argmax(Z,C,tuple(X),A)

def ratio_box(B,a,b,A):
    """Tight continuous-box linear fractional extrema, outward arithmetic.
    a,b nonnegative priors (or grouped sums); denominator positive.
    Sort slopes a_i/b_i; maximum vertices are low-before/high-after,
    minimum vertices reverse. Positive prefix/suffix sums avoid large
    exponent subtraction and preserve shared weight dependence.
    """
    I=[i for i in range(len(B))if a[i]or b[i]]
    assert I and any(b[i]for i in I) and all(B[i].lo.m for i in I)
    k=next(i for i in I if b[i]);r=a[k]/b[k]
    if all(a[i]==r*b[i]for i in I):return A.exact(r),'proportional',r
    I.sort(key=lambda i:(not bool(b[i]),a[i]/b[i]if b[i]else F(0)))
    def terms(use_hi):
        U=[]
        for i in I:
            v=A.cast(B[i]);x=v.hi if use_hi else v.lo;z=Box(x,x)
            U.append((A.mul(z,A.exact(a[i])),A.mul(z,A.exact(b[i]))))
        return U
    L,U=terms(False),terms(True)
    zero=(A.zero,A.zero)
    def plus(x,y):return A.add(x[0],y[0]),A.add(x[1],y[1])
    def pref(T):
        Z=[zero]
        for x in T:Z.append(plus(Z[-1],x))
        return Z
    def suff(T):return list(reversed(pref(list(reversed(T)))))
    PL,PU=pref(L),pref(U);SL,SU=suff(L),suff(U);m=len(I)
    lows=[];highs=[]
    for j in range(m+1):
        lo=plus(PU[j],SL[j]);hi=plus(PL[j],SU[j])
        lows.append(A.div(lo[0],lo[1]).lo)
        highs.append(A.div(hi[0],hi[1]).hi)
    return Box(min(lows),max(highs)),'vertex_envelope',None

class State:
    """Shared count state + exact compact run history + directed odds cache.
    Reference is any full-support expert (prefer beta=0). Prior not baked
    into odds, so zero incumbent tickets may become active in FIT.
    """
    def __init__(self,B,E,p,ref=None,keep_external=None):
        self.E=experts(E);self.ref=next((j for j,e in enumerate(self.E)if not e[1]),0)if ref is None else ref
        assert 0<=self.ref<len(self.E)
        if keep_external is None:keep_external=any(b for a,b in self.E)
        assert keep_external or all(not b for a,b in self.E)
        self.runs=Runs(B,keep_external);self.p=p;self.boxes=tuple(Arithmetic(p).one for e in self.E)
        self.keys=None;self.coarse_done=False;self.log=Counter();self.spent_refine=0
    def observe(self,y,N,C,verify_counts=True):
        if verify_counts:assert sum(C)==N and all(isinstance(x,int)and x>=z for x,z in zip(C,self.runs.c))
        A=Arithmetic(self.p);V=self.runs.one_factor(self.E,y,N,C);r=V[self.ref]
        self.boxes=tuple(A.one if j==self.ref or v==r and self.boxes[j]==A.one
                         else A.cast(self.boxes[j])if v==r
                         else A.mul(A.cast(self.boxes[j]),A.exact(v/r))for j,v in enumerate(V))
        self.runs.observe(y,N,C);self.keys=None;self.coarse_done=False;self.spent_refine=0
        merge_log(self.log,A.log);self.log['observations']+=1
    def vectors(self,N,C):return self.runs.vector(self.E,N,C)
    def make_keys(self):
        if self.keys is None:self.keys=tuple(self.runs.key(e,self.E[self.ref])for e in self.E)
        return self.keys
    def exact_odds(self):
        Z={}
        for k in self.make_keys():
            if k not in Z:Z[k]=exact_key(k)
        self.log['exact_expansions']+=1
        self.log['exact_unique_products']+=len(Z)
        self.log['max_exact_ratio_bits']=max(self.log['max_exact_ratio_bits'],max((max(v.numerator.bit_length(),v.denominator.bit_length())for v in Z.values()),default=0))
        return tuple(Z[k]for k in self.keys)
    def exact_cost(self):
        # Structural schoolbook proxy for exact product tree/ratio fallback.
        # Not a physical-time/VRAM bound; source ranges and Python gcd charged
        # separately. p-width chooser refuses work beyond this proxy.
        Z={k:key_size(k)for k in self.make_keys()}
        bit=max((a+b for a,b,n in Z.values()),default=2)
        work=sum((a+b)**2*max(1,n)for a,b,n in Z.values())
        return bit,work
    def rebuild(self,p,target,cap):
        A=Arithmetic(p,cap);Z={};R=self.E[self.ref]
        try:
            for j,e in enumerate(self.E):
                k=self.keys[j]
                if k not in Z:
                    z=A.one
                    if k:
                        for a,b,n in self.runs.pairs(e,R):z=A.mul(z,paired_block(a,b,n,A,target))
                    Z[k]=z
            B=tuple(intersection(A.cast(v),Z[k])for v,k in zip(self.boxes,self.keys))
            self.boxes=B;self.p=p;ok=True
        except Limit:ok=False
        self.spent_refine+=A.log['bitwork'];merge_log(self.log,A.log)
        self.log['rebuild_attempts']+=1;self.log['rebuild_successes']+=int(ok)
        return ok
    def refine(self):
        """True if another finite-width enclosure can be attempted; false
        chooses exact expansion. Width doubling overshoots first sufficient
        width by <2; refuse once mantissa no longer below expansion bound.
        """
        bit,work=self.exact_cost();cap=max(0,work-self.spent_refine)
        if not self.coarse_done:
            self.coarse_done=True
            if self.p<bit and self.p*self.p<=cap:
                if self.rebuild(self.p,None,cap):return True
        q=2*self.p
        if q>=bit or q*q>cap:return False
        return self.rebuild(q,F(2)**-q,cap)
    def greedy(self,pi,N,C):
        pi=prior(pi);assert len(pi)==len(self.E)
        V=self.vectors(N,C);A=Arithmetic(self.p)
        y,m=try_argmax(self.boxes,pi,V,A);merge_log(self.log,A.log)
        if y is not None:return y,m
        self.make_keys()
        while True:
            A=Arithmetic(self.p);y,m=grouped_argmax(self.boxes,pi,V,self.keys,A);merge_log(self.log,A.log)
            if y is not None:return y,'grouped_'+m
            if not self.refine():break
        W=self.exact_odds();u=[sum(w*p*v[y]for w,p,v in zip(W,pi,V))for y in range(len(V[0]))]
        return max(range(len(u)),key=lambda y:(u[y],-y)),'exact'
    def ratio(self,a,b,p,group=True):
        a,b=prior(a),prior(b);assert len(a)==len(b)==len(self.E)
        A=Arithmetic(p)
        if group:
            I,B=grouped_coeff(self.boxes,self.make_keys(),A)
            a=tuple(sum(a[j]for j in g)for g in I);b=tuple(sum(b[j]for j in g)for g in I)
        else:B=self.boxes
        z,m,exact=ratio_box(tuple(A.cast(v)for v in B),a,b,A)
        merge_log(self.log,A.log);return z,m,exact
    def try_reset(self,verify=False):
        """True exact projective return to the prior on THIS fixed union menu.
        Can erase earlier odds runs, not shared counts or absolute evidence.
        New library members need retained original history/replay.
        """
        A=Arithmetic(self.p)
        ok=all(v.point()and v.lo==A.one.lo for v in self.boxes)
        if not ok:
            if any(not(v.lo<=A.one.lo<=v.hi)for v in self.boxes):return False
            ok=all(not k for k in self.make_keys())
            if not ok and verify:ok=all(v==1 for v in self.exact_odds())
        if not ok:return False
        self.runs.reset_projective();self.boxes=tuple(A.one for e in self.E)
        self.keys=tuple(()for e in self.E);self.coarse_done=False;self.spent_refine=0
        self.log['exact_projective_resets']+=1
        return True
    def rebind(self,E,p=None,ref=None):
        """Score a new union candidate menu from retained sufficient runs,
        without raw replay. If exact prior-return reset dropped history,
        only experts from the prior union remain provably valid.
        """
        E=experts(E)
        assert not self.runs.start_n or all(e in self.E for e in E),"new library needs pre-reset history"
        assert self.runs.keep_external or all(not b for a,b in E),"new beta needs external history"
        U=State(self.runs.B,E,self.p if p is None else p,ref,keep_external=self.runs.keep_external)
        U.runs=deepcopy(self.runs);K=U.make_keys();A=Arithmetic(U.p);Z={}
        for e,k in zip(U.E,K):
            if k not in Z:
                z=A.one
                if k:
                    for a,b,n in U.runs.pairs(e,U.E[U.ref]):z=A.mul(z,paired_block(a,b,n,A))
                Z[k]=z
        U.boxes=tuple(Z[k]for k in K);merge_log(U.log,A.log)
        U.coarse_done=True;U.log['run_rebinds']+=1
        return U
    def exact_ratio(self,a,b):
        W=self.exact_odds()
        return sum(x*y for x,y in zip(a,W))/sum(x*y for x,y in zip(b,W))
    def footprint(self):
        L=self.runs.footprint();L.update(experts=len(self.E),mantissa_max=max((max(v.lo.m.bit_length(),v.hi.m.bit_length())for v in self.boxes),default=0),
                   exponent_bits_max=max((max(abs(v.lo.e).bit_length(),abs(v.hi.e).bit_length())for v in self.boxes),default=0),
                   declared_p=self.p)
        return L

def fit_compare(states,old,new,delta_bits,p):
    """Strict exact priced comparison of two prior vectors on same expert
    menu/route/B/reset scopes. delta_bits=new actual code bits-old.
    States iterable independent document/state latent experts; same prior
    shared on their library. Refine largest relative-uncertainty state
    only; exact power comparison final fallback (no aggregate giant product).
    """
    old,new=prior(old),prior(new);S=list(states);assert isinstance(delta_bits,int)
    assert all(len(s.E)==len(old)==len(new)for s in S)
    A=Arithmetic(p);T=D(1,delta_bits)
    B=[];X={};L=Counter();GL=Counter()
    def put(i,r,exact):
        if exact is not None:X[i]=exact
        elif r.point():X[i]=r.lo
    for i,s in enumerate(S):
        r,m,e=s.ratio(new,old,p,group=False);B.append(r);put(i,r,e);L['initial_state_boxes']+=1
    def total():
        nonlocal A
        q=max([p]+[max(b.lo.m.bit_length(),b.hi.m.bit_length())for b in B])
        if q>A.p:merge_log(GL,A.log);A=Arithmetic(q)
        U=A.product(A.cast(b)for b in B)
        if U.lo>T:return True
        if U.hi<=T:return False
        return None
    def answer(v,method):
        merge_log(GL,A.log);return v,dict(L,method=method,global_arithmetic=dict(GL))
    out=total()
    if out is not None:return answer(out,'bounded')
    # Structural equivalence only when needed. Refine largest multiplicative
    # uncertainty; exact proportional and point intervals need no expansion.
    while len(X)<len(S):
        I=[i for i in range(len(S))if i not in X]
        i=max(I,key=lambda i:A.width(B[i]));s=S[i]
        r,m,e=s.ratio(new,old,max(p,s.p),group=True);B[i]=intersection(B[i],r);put(i,B[i],e);L['grouped_state_boxes']+=1
        out=total()
        if out is not None:return answer(out,'grouped')
        if i in X:continue
        if s.refine():
            r,m,e=s.ratio(new,old,max(p,s.p),group=True);B[i]=intersection(B[i],r);put(i,B[i],e);L['state_refinements']+=1
        else:
            X[i]=s.exact_ratio(new,old);B[i]=intersection(B[i],Arithmetic(max(p,s.p)).exact(X[i]));L['exact_states']+=1
        out=total()
        if out is not None:return answer(out,'adaptive')
    terms=[];bits=delta_bits
    for x in X.values():
        if isinstance(x,D):
            assert x.m>0;terms.append((F(x.m),1));bits-=x.e
        else:terms.append((x,1))
    z=P.product(terms,bits)
    return answer(z>P.product((),0),'exact_power')

class Routed:
    """Example common raw-route/count consumer: caller supplies causal q_t.
    New object at real document boundary, no reset on concentration alone.
    """
    def __init__(self,B,E,p,keep_external=None):
        self.B={q:prior(v)for q,v in B.items()};self.E=experts(E);self.p=p
        assert self.B and len({len(v)for v in self.B.values()})==1
        self.C=[0]*len(next(iter(self.B.values())));self.N=0;self.S={}
        self.keep_external=keep_external
    def state(self,q):
        if q not in self.S:self.S[q]=State(self.B[q],self.E,self.p,keep_external=self.keep_external)
        return self.S[q]
    def observe(self,q,y):
        self.state(q).observe(y,self.N,self.C);self.C[y]+=1;self.N+=1
    def greedy(self,q,pi):return self.state(q).greedy(pi,self.N,self.C)

