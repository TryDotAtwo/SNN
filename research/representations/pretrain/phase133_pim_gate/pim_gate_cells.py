"""Actual rounded PIM1 gate trace cells and sparse source plan.

Neutral gate=0 shadow trajectory is the DEPLOYED rounded trajectory,
not an unrounded moment approximation. Exact affine posterior
half-cell inequalities and lattice exception certify a whole odds
interval preserving every reached state for ALL actual p endpoints.
Outside that cell the neutral profile is only a proposal. Native
absent runs count reserve and still execute actual shadow rounding.
"""
from array import array
from collections import Counter,defaultdict
from fractions import Fraction as F
from dataclasses import dataclass
from portable_predictive_instrument import (Model,Filter,Limits,square,itr,num_map,scale,raw_grid,
    finalize_grid,grid_numerator,checked_affine,payload_bytes,possible_grids,mix_interval,common_ray)
from pst_memory_bridge import Gate
from signed_sequence_fit import Profile
from joint_predictive_instrument import tr
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from sqa_tied_replacement import bind,rational

def positive_pair(p):
    a,b=tuple(map(rational,p))
    if not 0<a<=b<=1:raise ValueError('actual positive corrected target interval')
    return a,b

class Plan:
    """Actual structure-specific compact sparse informative event
    index. Missing-native, same-type default-shadow bytes between
    events are one run. No semantic assumption that rounded identity
    shadow is idempotent. Complete structure scan once, not per gate.
    """
    def __init__(self,M,raw,O,packet,W,*,records=None):
        bind(packet,M.old,raw,O);self.M=M;self.raw=raw;self.O=tuple(O);self.packet=packet;self.W=W
        self.P=array('Q');self.D=[];
        if self.P.itemsize!=8:raise ValueError('actual uint64 sparse type event storage')
        self.N=Counter();self.dest=Counter();self.present=Counter()
        B=M.bank;over=defaultdict(set)
        for (t,y),U in M.overrides:over[t].add(y)
        self.keys=tuple(set(A.D)|set(A.R)|over[t]for t,A in enumerate(B.modes))
        cap=W.rc if records is None else records
        if type(cap)is not int or cap<0:raise ValueError('actual sparse source record cap')
        for a,b in zip(O,O[1:]):
            start=len(self.P);t=M.initial_type
            for j in range(a,b):
                y=raw[j];d=B.dest(t,y);self.N[t]+=1
                if j+1<b:self.dest[d]+=1
                if y in self.keys[t]:
                    if len(self.P)+2*len(self.D)>=cap:raise Refused('actual sparse type event index cap')
                    self.P.append(j)
                    if y in B.modes[t].D:self.present[t]+=1
                t=d;W.charge(1,len(self.P)+2*len(self.D),'actual sparse PIM source plan')
            if len(self.P)+2*(len(self.D)+1)>cap:raise Refused('actual sparse type document index cap')
            self.D.append((start,len(self.P)))
        self.records=len(self.P)+2*len(self.D)
    @property
    def bytes(self):return self.P.itemsize*len(self.P)
    def doc(self,j):
        a,b=self.O[j:j+2];l,h=self.D[j];t=self.M.initial_type;p=a
        for k in range(l,h):
            i=self.P[k];y=self.raw[i]
            if p<i:yield t,p,i,None # same type, native absent, default shadow
            yield t,i,i+1,y
            t=self.M.bank.dest(t,y);p=i+1
        if p<b:yield t,p,b,None
    def p(self,i):return positive_pair(self.packet.pair(i))

def channel_step(U,x,D,L):
    n=U.mode.n;m=U.out;L.scratch(6*(n*n+m*m+n*m+1))
    return grid_numerator(num_map(U.mode,0,square(x,n),m,L),D,L)

def shadow_repeat(U,x,D,L,n,stats=None,retained=0):
    """Actual finite grid shadow map repetition. Cycle jumping uses
    true exact state equality; if orbit retention does not fit,
    direct exact replay, not a claimed constant shadow state.
    """
    if type(n)is not int or n<0 or U.out!=U.mode.n:raise ValueError('actual same-type shadow run')
    P={};i=0;size=payload_bytes(U.out,D);cap=max(0,(L.state_bytes-retained)//size-2)
    L.states(retained,2*size)
    while i<n:
        if x in P:
            k=i-P[x]
            if k:
                d=(n-i)//k*k
                if d:
                    i+=d
                    if stats is not None:stats['shadow_cycle_skips']+=d
                    continue
        if len(P)<cap:P[x]=i
        y=channel_step(U,x,D,L);L.charge(1,kind='actual shadow grid run step')
        i+=1
        if stats is not None:stats['shadow_steps']+=1
        if y==x:
            if stats is not None:stats['shadow_fixed_skips']+=n-i
            return x
        x=y
    return x

def upper_effect(M,y,W=None):
    if y not in M.D:return F(0)
    E=M.effect(y,W);n=M.n
    g=max(E[i][i]+sum(abs(E[i][j])for j in range(n)if i!=j)for i in range(n))
    z=min(F(1),tr(E),g)
    if z<0:raise ArithmeticError('actual PSD effect upper')
    return z

@dataclass(frozen=True)
class Edge:
    hi:object # nonnegative exact odds bound, None=unbounded
    closed:bool
    def contains(self,t):
        return t>=0 and(self.hi is None or t<self.hi or self.closed and t==self.hi)
    def meet(self,b):
        if self.hi is None:return b
        if b.hi is None:return self
        if self.hi<b.hi:return self
        if self.hi>b.hi:return b
        return Edge(self.hi,self.closed and b.closed)

def safe_k(S,J,D,L,positive=False):
    """S+kJ, k>=0, actual neutral rounded state. Max raw rounding
    cone from zero, including all exact-lattice exceptions in that
    raw cell. S,J same integer native/shadow denominator units.
    Conservative if an adjacent raw cell canonicalizes same state.
    """
    n=len(S);a=itr(S,L);b=itr(J,L)
    if a<=0 or b<0:raise ValueError('actual positive shadow numerator')
    raw,ex=raw_grid(S,D,L);z=finalize_grid(raw,n,D,L,ex)
    if not b:return Edge(None,True),z
    vary=None;k=0;right=list(raw)
    for i in range(n):
        for j in range(i,n):
            # sign derivative of normalized coordinate in k
            d=L.sub(L.mul(J[i][j],a),L.mul(S[i][j],b))
            if d:
                if vary is None:vary=i,j,k
                if positive:
                    q=L.rat(L.mul(L.mul(2,D),S[i][j]),a)
                    if q.denominator==1 and q.numerator%2:
                        # Exactly half-integer at k=0: choose side
                        # of actual derivative, not tie-at-zero.
                        v=(q.numerator-1)//2;right[k]=v+int(d>0)
            k+=1
    if vary is None:return Edge(None,True),z
    if positive:
        # For a genuinely varying fractional coordinate, every
        # sufficiently small positive k is nonlattice, regardless
        # exact-lattice state at k=0. This is actual right limit.
        raw=tuple(right);ex=False;z=finalize_grid(raw,n,D,L,False)
    else:
        non=finalize_grid(raw,n,D,L,False)
        if ex and non!=z:return Edge(F(0),True),z
    R=Edge(None,True)
    def constrain(c,d,strict):
        nonlocal R
        if c<0 or strict and not c and(not positive or d<=0):raise ArithmeticError('actual one-sided raw rounding witness')
        if d<0:R=R.meet(Edge(L.rat(c,-d),not strict))
    k=0
    for i in range(n):
        for j in range(i,n):
            m=raw[k];k+=1
            # every signed coordinate half-away bin exactly
            x=L.mul(L.mul(2,D),S[i][j]);y=L.mul(L.mul(2,D),J[i][j])
            p=L.sub(L.mul(2,m),1);q=L.add(L.mul(2,m),1)
            constrain(L.sub(x,L.mul(p,a)),L.sub(y,L.mul(p,b)),m<=0)
            constrain(L.sub(L.mul(q,a),x),L.sub(L.mul(q,b),y),m>=0)
            L.charge(1,kind='actual PIM neutral half-cell inequality')
    # Within fixed raw rounded vector m, a varying coordinate can
    # be integral only at its unique m crossing. If ALL coordinates
    # then exact and exact canonical grid differs, exclude that point.
    if not ex:
        i,j,k=vary;m=raw[k];den=L.sub(L.mul(D,J[i][j]),L.mul(m,b));num=L.sub(L.mul(m,a),L.mul(D,S[i][j]))
        if den:
            r=L.rat(num,den)
            if (r>0 if positive else r>=0)and R.contains(r):
                Y=checked_affine(J,S,r,L);v,e=raw_grid(Y,D,L)
                if e and finalize_grid(v,n,D,L,True)!=z:R=R.meet(Edge(r,False))
    if positive and R.hi==0:raise ArithmeticError('actual finite right cell nonempty')
    return R,z

class NeutralCell:
    """One actual rounded shadow source pass. Profiles are genuine
    all-use source intervals ONLY inside simultaneous certified gate
    odds cells. Outside they are neutral-state proposal evidence.
    Also all-state safe native effect upper independent of gates.
    """
    def __init__(self,M,P,L,W,*,profile_records,profile_bits,positive_modes=()):
        if any(g.a for g in M.gates)or P.M!=M:raise ValueError('actual neutral structural PIM source')
        n=len(M.bank.dims);cap=profile_records//(2*n)
        if cap<1:raise Refused('actual gate profile retention')
        self.M=M;self.P=P;self.L=L;self.W=W;self.bits=L.log_bits;self.positive=frozenset(positive_modes)
        if any(type(t)is not int or not 0<=t<n for t in self.positive):raise ValueError('actual positive-side gate modes')
        self.A=[Profile(profile_bits,cap)for _ in range(n)];self.U=[Profile(profile_bits,cap)for _ in range(n)]
        self.edge=[Edge(None,True)for _ in range(n)];self.stats=Counter();self.effect={}
        B=M.bank
        for j in range(len(P.D)):
            x=M.initial
            for t,a,b,y in P.doc(j):
                if y is None:
                    # Any omitted raw byte has same default shadow,
                    # same type and zero native effect.
                    U=M.shadow_defaults[B.dims[t],B.dims[t]]
                    self.A[t].add(F(0),F(0),b-a);self.U[t].add(F(0),F(0),b-a)
                    x=shadow_repeat(U,x,M.grids[t],L,b-a,self.stats);continue
                d=B.dest(t,y);D=M.grids[d];U=M.shadow(t,y);A=B.modes[t];n0=A.n;k=B.dims[d]
                L.scratch(12*(n0*n0+k*k+n0*k+1));X=square(x,n0);S=num_map(U.mode,0,X,k,L)
                if y not in A.D:
                    self.A[t].add(F(0),F(0));self.U[t].add(F(0),F(0));x=grid_numerator(S,D,L);continue
                p=P.p(a);J=num_map(A,y,X,k,L);e=L.rat(itr(J,L),L.mul(A.scale,itr(X,L)))
                self.A[t].add(e/p[1],e/p[0])
                key=t,y
                if key not in self.effect:self.effect[key]=upper_effect(A,y,W)
                self.U[t].add(F(0),self.effect[key]/p[0])
                r,z=safe_k(scale(S,A.scale,L),scale(J,U.mode.scale,L),D,L,t in self.positive)
                if r.hi is not None:self.edge[t]=self.edge[t].meet(Edge(r.hi*p[0],r.closed))
                x=z;self.stats['informative']+=1
                W.charge(1,sum(len(q.D)for q in self.A+self.U)+P.records,'actual rounded neutral source cell')
        self.complete=True
    def value(self,gates,W=None):
        if len(gates)!=len(self.A)or any(not e.contains(F(g.a,g.b))for e,g in zip(self.edge,gates))or self.positive and any(bool(g.a)!=(t in self.positive)for t,g in enumerate(gates)):raise ValueError('actual simultaneous rounded trace cell')
        v=[q.value(g.rate,self.bits,W)for q,g in zip(self.A,gates)]
        return sum(x for x,y in v),sum(y for x,y in v)
    def upper(self,gates,W=None):
        # Safe for EVERY actual rounded trajectory under fixed bank,
        # not only the neutral state. Actual CP fee separate.
        v=[q.value(g.rate,self.bits,W)[1]for q,g in zip(self.U,gates)]
        return sum(v)
    def ceiling(self,W=None):return sum(q.ceiling(self.bits,W)for q in self.U)

def score_sparse(M,P,L):
    """Independent actual fixed-CP source score on same structural
    plan; informative steps use installed Filter exactly. Missing
    native runs retain actual shadow rounded law, exact reserve
    ratio. Unknown/resource state is never substituted by point.
    """
    if (M.old!=P.M.old or M.bank!=P.M.bank or M.grids!=P.M.grids or M.initial_type!=P.M.initial_type
        or M.initial!=P.M.initial or M.overrides!=P.M.overrides):raise ValueError('actual invariant sparse event plan')
    F0=Filter(M,L);lo=hi=0;stats=Counter();N=0
    for j in range(len(P.D)):
        F0.reset()
        for t,a,b,y in P.doc(j):
            if F0.t!=t:raise ArithmeticError('actual public type plan')
            G=M.gates[t];n=M.bank.dims[t];D=M.grids[t]
            if y is not None:
                # Even gate-zero/missing native informative event
                # executes actual shadow and type route; p can be
                # any positive exact dummy only if native absent
                # or gate zero (ratio/state independent).
                p=(F(1),F(1))if not G.a or y not in M.bank.modes[t].D else P.p(a)
                _,(x,z)=F0.step(y,p);lo+=L.log(x)[0];hi+=L.log(z)[1];N+=1;continue
            k=b-a;v=F(G.b,G.a+G.b);x,z=L.log(v);lo+=k*x;hi+=k*z;N+=k
            U=M.shadow_defaults[n,n];old=F0.states;new=None
            if old is not None:
                try:
                    A=set()
                    for x in old:
                        q=shadow_repeat(U,x,D,L,k,stats,(len(old)+len(A))*payload_bytes(n,D))
                        if q not in A:L.states(len(old)*payload_bytes(n,D),(len(A)+1)*payload_bytes(n,D));A.add(q)
                    new=tuple(sorted(A))
                except (Refused,MemoryError):new=None
            if new is None:
                # Exact known one-dimensional recovery. Other
                # arbitrary possible states retain unknown. Later
                # installed Filter common-ray recovery unchanged.
                if n==1:
                    try:L.states(0 if old is None else len(old)*payload_bytes(n,D),payload_bytes(n,D));new=((1,),)
                    except Refused:pass
            F0.states=new
            if new is None:stats['deferred_run_events']+=k
        stats['ambiguous_informative']+=F0.ambiguous;stats['deferred_informative']+=F0.deferred;stats['recovered_informative']+=F0.recovered
    if N!=len(P.raw):raise ArithmeticError('actual complete sparse source extent')
    return (lo,hi),dict(stats,events=N,plan_events=len(P.P),plan_bytes=P.bytes)
