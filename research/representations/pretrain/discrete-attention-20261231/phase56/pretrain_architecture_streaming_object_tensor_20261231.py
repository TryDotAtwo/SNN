"""Finite-capacity exact event-sparse tensor circuit for LRP1.
No assumption of independent posterior; nonnegative mixture of product
factors, exact merge across one axis, shared future capture interval sums.
Reference backend with named cap refusal, no corpus fit/speed claim."""
from collections import defaultdict
from pretrain_architecture_streaming_object_20261231 import *


def axis(D):return tuple(sorted((a,v) for a,v in D.items() if v))
def point(a):return ((a,1),)
def asum(A):return sum(v for _,v in A)
def scale(T,q):return [(c*q,A) for c,A in T if c and q]
def total(T):return sum(c*prod(asum(x) for x in A) for c,A in T)
def exact_compact(T):
    """Sum duplicates, then one-axis merges; nonnegative semiring,
    no division or numerical factorization, not minimum-rank search."""
    D={}
    for c,A in T:
        if c and all(A):add(D,A,c)
    T=[(c,A) for A,c in D.items()];k=len(T[0][1]) if T else 0
    while True:
        n=len(T)
        for j in range(k):
            groups=defaultdict(list)
            for c,A in T:groups[A[:j]+A[j+1:]].append((c,A[j]))
            U=[]
            for key,g in groups.items():
                if len(g)==1:
                    c,a=g[0];U.append((c,key[:j]+(a,)+key[j:]));continue
                D={}
                for c,a in g:
                    for s,v in a:add(D,s,c*v)
                U.append((1,key[:j]+(axis(D),)+key[j:]))
            T=U
        if len(T)==n:return T

def insert(T,a):return [(c,(point(a),)+A) for c,A in T]
def restrict_move(T,j,pred):
    out=[]
    for c,A in T:
        a=tuple((s,v) for s,v in A[j] if pred(s))
        if a:out.append((c,(a,)+A[:j]+A[j+1:]))
    return out
def marginal(T,j,pred):
    return sum(c*prod(sum(v for s,v in X if h!=j or pred(s)) for h,X in enumerate(A)) for c,A in T)
def release(T,R,q):
    S=set(R)
    return [(c*q*prod(asum(a) for j,a in enumerate(A) if j not in S),tuple(A[j] for j in R)) for c,A in T if q]

class Cap(Exception):pass
class CaptureRanges:
    """Positive canonical interval sums. Start tensors only enter future
    nodes after observed launch prefix; known raw future used solely to
    evaluate its cylinder. Never renormalize omitted support."""
    def __init__(self,n,NT,compact,charge):
        self.base=1<<(n-1).bit_length();self.NT=NT;self.compact=compact;self.charge=charge;self.nodes={}
    def geom(self,i):
        h=i.bit_length()-1;d=self.base>>h
        return ((i-(1<<h))*d,d)
    def put(self,l,r,k,d,T,a,q):
        assert a<l<r
        l+=self.base;r+=self.base
        def one(i):
            s,_=self.geom(i);v=scale(T,q*self.NT.range(a+1,s))
            if not v:return
            self.charge(len(v));z=self.nodes.setdefault(i,{});key=(k,d)
            z[key]=self.compact(z.get(key,[])+v)
        while l<r:
            if l&1:one(l);l+=1
            if r&1:r-=1;one(r)
            l//=2;r//=2
    def point(self,t):
        i=t+self.base;out=defaultdict(list)
        while i:
            if i in self.nodes:
                s,d=self.geom(i);q=self.NT.range(s,t)
                for k,T in self.nodes[i].items():
                    self.charge(len(T));out[k].extend(scale(T,q))
                if t==s+d-1:del self.nodes[i]
            i//=2
        return {k:self.compact(T) for k,T in out.items()}

def factored(m,w,base=None,moments=False,index=None,max_tensor_terms=None,max_work=None,merge=True):
    """Exact finite-C structural compiler. max_tensor_terms is per tensor
    (after compaction), max_work named term/event charges, not total RAM.
    Factor graph/sparse/direct representations interchangeable by linearity."""
    assert isinstance(m,LRP);w=bytes(w);n=len(w);c=C(m,moments)
    base=(F(1,256),)*n if base is None else tuple(map(F,base));assert len(base)==n and all(0<=x<=1 for x in base)
    if not n:return result(c.e(1),m,work=0,peak_terms=1)
    L,R,tail=simple_index(w) if index is None else index
    assert len(L)==len(R)==n
    work=0;peak=1;peak_axis=0;merges=0
    def charge(k=1):
        nonlocal work
        work+=k
        if max_work is not None and work>max_work:raise Cap
    def compact(T):
        nonlocal peak,peak_axis,merges
        charge(len(T));z=exact_compact(T) if merge else [(a,A) for a,A in T if a and all(A)]
        merges+=len(T)-len(z);peak=max(peak,len(z));peak_axis=max(peak_axis,sum(len(a) for _,A in z for a in A))
        if max_tensor_terms is not None and len(z)>max_tensor_terms:raise Cap
        return z
    B={0:[(c.e(1),())]};P={};born=defaultdict(list);arrive=defaultdict(list)
    pending=0;fc=[c.nh(False)*c.n(x) for x in w];nc=[c.n(x) for x in w]
    NT=Tree(fc,lambda a,b:a*b,1);ranges=CaptureRanges(n+1,NT,compact,charge)
    h=c.nh(True);pi=tuple(c.pi(j) for j in range(m.r))
    def extend(D,key,T):
        if T:charge(len(T));D[key]=D.get(key,[])+T
    def birth_to(P,k,kind,s,T):
        for j in range(m.r):extend(P,(k+1,j),insert(scale(T,h*pi[j]),(kind,s,j if m.persistent else 0)))
    def match_tail(a,d):
        kind,s,_=a
        return len(s)>d and s[:d]==w[n-d:] if kind==0 else s>=d and w[n-s:n].startswith(w[n-d:])
    probe={d for D in tail.values() for d in D}
    try:
        for t in range(n+1):
            for k,j,T in arrive.pop(t,()):extend(P,(k,j),T)
            caps=ranges.point(t)
            if t==n:
                assert not born and not arrive
                pending+=sum(total(T) for T in caps.values())
                return result(pending+sum(total(T) for T in B.values())+sum(total(T) for T in P.values()),m,work=work,peak_terms=peak,peak_axis_entries=peak_axis,merges=merges)
            for a,k,T in born.pop(t,()):
                birth_to(P,k,0,w[a:t],scale(T,nc[a]*NT.range(a+1,t)))
            for (k,d),T in caps.items():birth_to(P,k,1,d,T)
            b={};p={}
            # Payload stop closure and continuation.
            for (k,j),T in P.items():
                T=compact(T)
                extend(p,(k,j),scale(T,c.ph(j,False)*c.p(j,w[t])))
                for R0,q in c.release(tuple(range(k)),True):
                    extend(B,len(R0),release(T,R0,c.ph(j,True)*q))
            # Boundary actions.
            for k,T0 in B.items():
                T=compact(T0)
                if not T:continue
                M=tuple(range(k));A=m.available(M)
                for R0,q in c.release(M,False):
                    extend(b,len(R0),release(T,R0,c.act(M,RAW)*base[t]*q))
                if NEW in A:
                    V=scale(T,c.act(M,NEW))
                    if V:
                        for l in range(1,int(R[t])+1):
                            charge();born[t+l].append((t,k,V))
                        # Dead capture spells never become full-readable
                        # after reaching length R[t]+1. At sparse breakpoints
                        # terminal partial signatures grow to longer suffix.
                        l=int(R[t])+1;end=n-t+1;ds=tuple(sorted(tail.get(t,())))
                        d=max((x for x in ds if x<l),default=0)
                        for x in (*[x for x in ds if x>=l],end):
                            e=min(end,x+1)
                            if l<e:ranges.put(t+l,t+e,k,d,V,t,nc[t])
                            l=e;d=x
                if READ in A:
                    for j in range(k):
                        a=c.act(M,READ)*c.addr(M,j)
                        for l in range(1,int(L[t])+1):
                            charge();s=w[t:t+l];e=t+l
                            if e==n:
                                pending+=a*marginal(T,j,lambda v:v[0]==0 and v[1]==s);continue
                            for z in range(m.r):
                                q=restrict_move(T,j,lambda v:v[0]==0 and v[1]==s and (not m.persistent or v[2]==z))
                                q=scale(q,a*(1 if m.persistent else pi[z]))
                                if q:charge(len(q));arrive[e].append((k,z,q))
                        d=n-t
                        if d in probe:pending+=a*marginal(T,j,lambda v:match_tail(v,d))
            B=b;P=p
    except Cap:return dict(status='unresolved_cap',work=work,peak_terms=peak,peak_axis_entries=peak_axis,merges=merges)

def score(m,w,base=None,moments=False,index=None,*,max_cells=None,max_incidence=None,max_events=None,max_tensor_terms=None,max_work=None,max_plain_states=None,max_plain_edges=None):
    """Adaptive exact front door. Named resource dimensions, not total
    RAM/wall. No automatic unbounded fallback after a cap. C=1 uses the
    proven common transfer; if inadmissible, tensor only with an explicitly
    supplied work cap; direct reference fallback only with BOTH declared
    caps. All attempted result metadata retained."""
    from pretrain_architecture_streaming_object_index_20261231 import build_index
    if base is not None:base=tuple(map(F,base))
    if m.C==0:return dict(plain(m,w,base,moments,max_plain_states,max_plain_edges),backend='plain_no_memory')
    if index is None and len(w):index=build_index(w)
    attempts=[]
    def attempt(name,z):
        attempts.append({k:v for k,v in dict(z,backend=name).items() if k not in ('mass','moments')})
        return dict(z,backend=name,attempts=tuple(attempts))
    if m.C==1:
        q=attempt('lazy_one',lazy_one(m,w,base,moments,index,max_events,max_cells,max_incidence))
        if q['status']=='exact':return q
        if max_work is None:
            if max_plain_states is not None and max_plain_edges is not None:return attempt('plain',plain(m,w,base,moments,max_plain_states,max_plain_edges))
            return q
    q=attempt('tensor',factored(m,w,base,moments,index,max_tensor_terms,max_work))
    if q['status']=='exact':return q
    if max_plain_states is not None and max_plain_edges is not None:return attempt('plain',plain(m,w,base,moments,max_plain_states,max_plain_edges))
    return q
