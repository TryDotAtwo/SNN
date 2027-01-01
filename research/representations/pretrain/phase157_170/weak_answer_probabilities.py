"""Exact all-use learning on a shared random finite typed operation carrier.

A decision variable denotes ONE draw of a tied operation/definition cell
per reset frame/world, NOT a fresh random draw at each occurrence. Thus the
answer likelihood represented by the ordered semantic MDD is affine in each
proper row regardless of how many times that cell is used by a program.
Independent per-use sampling is another model and must NOT use this identity.

Terminal values are complete positive observed full-answer probabilities
(or ratios against the SAME frozen old law) with directed exact endpoints.
The source graph is answer-blind; weak labels enter terminal likelihoods.
One forward and root-conditioned reverse computes exact all-use coefficient
profiles, aggregate posterior counts and rowwise globally valid tangent upper.
Joint EM lower covers all linked row updates (including changing computation
routing inside the same finite carrier). Dirty ancestor evaluation and full
actual decoded replay are the general exact candidate/acceptance fallback.
No source access, no run; named records and rational bitcap are NOT hard AS.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import gcd
from functools import reduce
from predictive_state_operations import Refused,ticks
from weak_answer_witness import DiagramLimit,checked_interval,Replay
from semantic_shared_renewal_io import Unresolved


def pair(x):
    a,b=(F(x),F(x))if isinstance(x,(int,F))else tuple(map(F,x))
    if not 0<=a<=b:raise ValueError('positive directed source factor')
    return a,b

def proper(a,k,strict=False):
    a=tuple(map(F,a))
    if len(a)!=k or any(x<0 or strict and x==0 for x in a)or sum(a,F(0))!=1:raise ValueError('actual proper shared choice row')
    return a

def limbs(x):return max(abs(x.numerator).bit_length(),x.denominator.bit_length())

def floor(x):return x.numerator//x.denominator

def ceil(x):return -floor(-x)

@dataclass(frozen=True)
class Root:
    node:int
    multiplicity:int=1
    def __post_init__(self):
        if type(self.node)is not int or type(self.multiplicity)is not int or self.multiplicity<1:raise ValueError('actual source root extent')

@dataclass(frozen=True)
class Use:
    """A frame likelihood Z(p)=bypass+dot(p,coef), ALL tied uses."""
    count:int
    base:tuple
    bypass:tuple
    coeff:tuple
    def value(self,a):
        return self.bypass[0]+sum((x*c[0]for x,c in zip(a,self.coeff)),F(0)),self.bypass[1]+sum((x*c[1]for x,c in zip(a,self.coeff)),F(0))

@dataclass(frozen=True)
class Panel:
    frames:int
    gradient:dict # var -> (c/z directed positive endpoints per option)
    posterior:dict # var -> exact directed posterior draws aggregated per frame
    visits:dict # number frames where variable might be reached (not use count)
    def tangent(self,v,row):
        G=self.gradient.get(v)
        if G is None:return F(0)
        # Natural logarithm. Valid for ALL proper replacement rows with same
        # other choices; code lower separate, may be negative.
        return max(b for a,b in G)-sum((p*a for p,(a,b)in zip(row,G)),F(0))
    def tangent_ticks(self,v,row,bits):
        # ln2>2/3 exactly; conservative directed conversion to bits.
        return ceil(max(F(0),self.tangent(v,row))*F(3,2)*(1<<bits))

class Weighted:
    def __init__(self,D,roots,rows,bit_cap,records,W=None):
        self.D=D;D.freeze();self.W=D.W if W is None else W;self.bit_cap=bit_cap;self.cap=records
        if min(bit_cap,records)<1:raise ValueError('actual arithmetic/resource caps')
        self.rows=tuple(proper(rows[k],len(A))for k,A in zip(D.keys,D.options))
        C=Counter()
        for r in roots:C[D.valid(r.node)]+=r.multiplicity
        self.roots=tuple(Root(r,n)for r,n in C.items());self.N=sum(C.values())
        self.nodes=set();stack=list(C)
        while stack:
            self.admit(len(stack)+len(self.nodes),1,'actual probability witness closure',persistent=0)
            r=stack.pop()
            if r in self.nodes:continue
            self.nodes.add(r);b=D.A[r]
            if b is not None:stack.extend(b.ch)
        self.order=tuple(sorted(self.nodes));self.by_var=defaultdict(list);self.parents=defaultdict(list);self.V={};self.edges=0
        self.base=len(self.rows)+sum(map(len,self.rows))+len(self.roots)+2*len(self.nodes)
        for r in self.order:
            b=D.A[r]
            if b is not None:
                if any(x>=r for x in b.ch):raise ValueError('actual acyclic witness DAG order')
                self.by_var[b.v].append(r)
                for c in set(b.ch):self.parents[c].append(r);self.edges+=1
        self.base+=self.edges+sum(map(len,self.by_var.values()))
        self.admit(len(self.V)+1,1,'actual probability witness prepared')
        for r in self.order:
            a=self.eval_node(r,self.V,self.rows);self.admit(len(self.V)+1,1,'actual baseline marginal');self.V[r]=a
        self.base+=len(self.V)
        self.admit(0)
        if any(self.V[r.node][0]<=0 for r in self.roots):raise Refused('positive terminal likelihood enclosure unresolved')
    def admit(self,n=0,w=1,k='weighted witness',persistent=None):
        b=self.base if persistent is None else persistent
        if b+n>self.cap:raise DiagramLimit('weighted witness logical records')
        self.W.charge(w,records=self.D.records+b+n,kind=k)
    def check(self,x):
        if limbs(x)>self.bit_cap:raise Refused('exact probability limb cap')
        return x
    def scalar(self,a,b):return self.check(a*b)
    def box(self,a,b):return self.check(a),self.check(b)
    def eval_node(self,r,V,rows):
        b=self.D.A[r]
        if b is None:
            a=pair(self.D.value[r]);return self.box(*a)
        lo=hi=F(0);p=rows[b.v];self.admit(0,len(p),'positive actual marginal row')
        for q,c in zip(p,b.ch):
            if q:
                a,z=V[c];lo=self.check(lo+self.scalar(q,a));hi=self.check(hi+self.scalar(q,z))
        return lo,hi
    def baseline(self,bits):
        L=H=0
        for r in self.roots:
            a,b=self.V[r.node];L+=r.multiplicity*ticks(a,bits)[0];H+=r.multiplicity*ticks(b,bits)[1]
        return L,H
    def changed(self,changes,bits):
        """Exact simultaneous linked edits, same immutable MDD semantics.
        Re-evaluate only union of dirty actual ancestors. If no affected
        root, raw gain EXACTLY0 even if its terminal interval is uncertain."""
        rows=list(self.rows);dirty=set();todo=[]
        for k,A in changes.items():
            v=self.D.ids[k];A=proper(A,len(rows[v]))
            if A!=rows[v]:rows[v]=A;todo.extend(self.by_var.get(v,()))
        while todo:
            self.admit(len(rows)+len(todo)+len(dirty),1,'linked row dirty union')
            r=todo.pop()
            if r in dirty:continue
            dirty.add(r);todo.extend(self.parents.get(r,()))
        class Overlay:
            def __init__(self,V):self.new={};self.old=V
            def __getitem__(self,k):return self.new[k]if k in self.new else self.old[k]
        V=Overlay(self.V)
        for r in sorted(dirty):
            self.admit(len(rows)+len(dirty)+len(V.new)+1,1,'exact dirty marginal')
            V.new[r]=self.eval_node(r,V,rows)
        L=H=0
        for r in self.roots:
            if r.node not in dirty:continue
            a,b=V[r.node];c,d=self.V[r.node]
            if a<=0:raise Refused('positive edited likelihood enclosure unresolved')
            L+=r.multiplicity*ticks(a/d,bits)[0];H+=r.multiplicity*ticks(b/c,bits)[1]
        return (L,H),len(dirty)
    def reverse(self,root,only=None,reserved=0):
        """Actual reach adjoints A_n=P(visited n) for one root, positive.
        For one variable row collect ALL nodes with this var: no path can
        visit two by ordered invariant. Coeff c_j=sum A_n*child_j.
        Missing path mass is retained as exact endpoint bypass."""
        if root not in self.nodes:raise ValueError('actual source root')
        A={root:F(1)};C={};cn=0
        # Reverse over reachable decreasing IDs. Heap avoids scanning ALL
        # unrelated roots/nodes per frame; each live node once.
        from heapq import heappush,heappop
        Q=[-root];done=set()
        while Q:
            r=-heappop(Q)
            if r in done:continue
            done.add(r);a=A.pop(r,F(0));b=self.D.A[r]
            self.admit(reserved+len(Q)+len(A)+len(done)+cn,1,'actual root reverse')
            if b is None or not a:continue
            p=self.rows[b.v]
            if only is None or b.v in only:
                if b.v not in C:
                    self.admit(reserved+len(Q)+len(A)+len(done)+cn+2*len(p),1,'actual row coefficients');C[b.v]=[[F(0),F(0)]for _ in p];cn+=2*len(p)
                M=C[b.v]
                for j,c in enumerate(b.ch):
                    x,y=self.V[c];M[j][0]=self.check(M[j][0]+self.scalar(a,x));M[j][1]=self.check(M[j][1]+self.scalar(a,y))
            for q,c in zip(p,b.ch):
                if q:
                    z=self.scalar(a,q);old=A.get(c)
                    if old is None:heappush(Q,-c);A[c]=z
                    else:A[c]=self.check(old+z)
        Z=self.V[root];out={};on=0
        for v,B in C.items():
            p=self.rows[v];B=tuple(map(tuple,B))
            # SAME endpoint forward and reverse; NOT interval subtraction.
            # Each endpoint equals bypass endpoint + all reached row terms.
            h0=self.check(Z[0]-sum((q*c[0]for q,c in zip(p,B)),F(0)))
            h1=self.check(Z[1]-sum((q*c[1]for q,c in zip(p,B)),F(0)))
            if not 0<=h0<=h1:raise ValueError('actual disjoint row reach/bypass inconsistent')
            self.admit(reserved+cn+on+2+2*len(B),1,'actual row bypass');out[v]=((h0,h1),B);on+=2+2*len(B)
        return out
    def profile(self,key):
        v=self.D.ids[key];out=[];n=0
        for r in self.roots:
            C=self.reverse(r.node,{v},reserved=n).get(v)
            if C is not None:
                b,c=C;out.append(Use(r.multiplicity,self.V[r.node],b,c));n+=len(c)+1
                self.admit(n,1,'selected all-use affine profile')
        return tuple(out)
    def panel(self):
        """One complete root reverse per distinct actual source root.
        Accumulate gradients and posterior counts WITHOUT frame*row storage.
        Every frame draws even a skipped row; omitted roots contribute prior
        p_v. Posterior counts count distinct tied draws, NOT operation calls.
        All prior draws independent per frame, answer-conditioned joint law
        retained through actual same MDD.
        """
        G={};R={};V=Counter();n=0
        for r in self.roots:
            Z=self.V[r.node];C=self.reverse(r.node,reserved=n);cn=sum(2+2*len(c)for _,c in C.values())
            for v,(b,B)in C.items():
                p=self.rows[v];V[v]+=r.multiplicity
                if v not in G:G[v]=[[F(0),F(0)]for _ in p];R[v]=[[F(0),F(0)]for _ in p];n+=4*len(p)
                self.admit(n+cn,len(p),'all-use posterior accumulation')
                for j,(x,y)in enumerate(B):
                    g=G[v][j];q=R[v][j];m=r.multiplicity
                    g[0]=self.check(g[0]+m*x/Z[1]);g[1]=self.check(g[1]+m*y/Z[0]);
                    q[0]=self.check(q[0]+m*p[j]*(x+b[0])/Z[1]);q[1]=self.check(q[1]+m*p[j]*(y+b[1])/Z[0]);
        for v,Q in R.items():
            p=self.rows[v];m=self.N-V[v]
            R[v]=tuple((max(F(0),a+m*p[j]),min(F(self.N),b+m*p[j]))for j,(a,b)in enumerate(Q))
            if sum(a for a,b in R[v])>self.N or sum(b for a,b in R[v])<self.N:raise ValueError('actual posterior draw simplex')
        return Panel(self.N,{v:tuple(map(tuple,A))for v,A in G.items()},R,dict(V))


def coordinate_gain(profile,row,bits):
    """Exact directed whole-source gain for one shared proper row using its
    affine profile; frames where the row is bypassed identically contribute0.
    This is independent of number of physical occurrences of that row."""
    L=H=0
    for U in profile:
        a,b=U.value(row);c,d=U.base
        if a<=0:raise Refused('positive edited answer likelihood unresolved')
        L+=U.count*ticks(a/d,bits)[0];H+=U.count*ticks(b/c,bits)[1]
    return L,H


def em_lower(P,weighted,changes,bits):
    """Joint exact source Jensen/ELBO improvement lower vs actual old law.
    Same global choice carrier, same answer evidence; proper draw rows.
    Unknown zero posterior outside old support does not impose log0.
    A candidate with zero weight on any possible old posterior refuses;
    portable positive reserve is recommended. This is a true raw lower,
    not actual CP acceptance (independent decoded replay still required)."""
    S=1<<bits;L=0
    for k,new in changes.items():
        v=weighted.D.ids[k];p=weighted.rows[v];q=proper(new,len(p),True)
        A=P.posterior.get(v,tuple((P.frames*x,P.frames*x)for x in p))
        for x,y,(a,b)in zip(p,q,A):
            if x==0:
                if b:raise ValueError('zero old draw has positive posterior')
                continue
            l,h=ticks(y/x,bits);L+=floor((a if l>=0 else b)*l)
    return L


def quantize(row,D):
    """Positive primitive tickets; each returned weight >= (1-K/D)*row.
    D is a caller actual field/budget/derived regret cap, not a rate grid."""
    p=proper(row,len(row));K=len(p)
    if type(D)is not int or D<=K:raise ValueError('positive ticket mass')
    a=[max(1,ceil((D-K)*x))for x in p]
    rest=D-sum(a)
    if rest<0:raise ValueError('ticket rounding mass contradiction')
    j=max(range(K),key=lambda j:p[j]);a[j]+=rest;g=reduce(gcd,a)
    return tuple(x//g for x in a)


def byte_regret_mass(K,affected_frames):
    """Loss <8 bits for rounding ANY optimum of one shared random row,
    using its actual affected-frame count; each draw used at most once.
    For linked upstream changes use possible reach in the whole new menu,
    not only positive reach under the incumbent posterior.
    Physical one-byte dominance only for a certified additive row codec.
    For joint edits accumulate actual per-row regret separately."""
    if type(K)is not int or K<1 or type(affected_frames)is not int or affected_frames<0:raise ValueError('actual width/frame count')
    return K+(3*K*affected_frames)//16+1


def posterior_offer(P,weighted,key,denominator):
    v=weighted.D.ids[key];p=weighted.rows[v];C=P.posterior.get(v,tuple((P.frames*x,P.frames*x)for x in p))
    if not P.frames:return p
    m=tuple(a+b for a,b in C);z=sum(m,F(0))
    if z<=0:raise Refused('positive source posterior offer')
    a=quantize(tuple(x/z for x in m),denominator);return tuple(F(x,sum(a))for x in a)


@dataclass(frozen=True)
class VerifiedOffer:
    cp:bytes
    paid:tuple
    changes:dict
    dirty:int


def verify_offer(W,changes,bits,source_token,old_token,old_bytes,build,verify,required_paid,accept=None):
    """Actual full physical CP plus strict independent paid lower acceptance.
    This callback takes the exact currently decoded weighted graph/rows;
    if structural changes invalidate the carrier use full fallback instead.
    build -> actual canonical bytes; verify -> same-source Replay of raw
    gain vs SAME incumbent. W.changed is a certificate, not a proxy.
    """
    cp=build(changes)
    if type(cp)is not bytes:raise ValueError('actual portable CP')
    fee=8*(len(cp)-old_bytes)*(1<<bits);(a,b),n=W.changed(changes,bits)
    if b-fee<=required_paid:return None, (a-fee,b-fee)
    if a-fee<=required_paid:return None,(a-fee,b-fee)
    R=verify(cp)
    if not isinstance(R,Replay)or not R.complete or R.cp!=cp or R.bits!=bits or R.frames!=W.N or R.source_token!=source_token or R.old_token!=old_token:raise Refused('actual independent answer replay mismatch')
    l,h=checked_interval(R.raw)
    if l>b or h<a:raise ValueError('actual all-use marginal/direct disagreement')
    paid=max(a,l)-fee,min(b,h)-fee
    if l-fee<=required_paid:return None,paid
    O=VerifiedOffer(cp,paid,dict(changes),n)
    if accept is not None:accept(O,R,required_paid)
    return O,paid
