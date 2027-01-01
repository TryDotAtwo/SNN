"""Exact all-use learning of asymmetric typed nonnegative operations.

A new positive product-term birth is an arbitrary-arity operation on
actual learned contextual role states, not a common equality mask.
At any current proper normalized compatibility law, denominator-aware
source derivative is multilinear in the new term's nonnegative axis
functions. Alternating exact all-use binary axis best-response proposes
linked terms; actual integer weights, shared proper term heads and full
portable CP decide. General positive factors/term sums remain exact.
No hidden internal labels, arbitrary prior, or fixed arity.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import floor,ceil,isfinite
from time import perf_counter
from functools import reduce
from math import gcd
from types import MappingProxyType
from latent_rule_provenance import Arena
from causal_join_emitter import mul,add
from context_compatibility import Axis,Term,Bank,Model,ONE,widths,exclusive,factor_rows,term_counts,detached_counts
from joint_key_head import Panel,Observation,ticket_vector,REFUSALS
from joint_key_em import em_upper,sparse_offers
from context_key_pilot import shared_mixture_upper
from context_key_acquire import score_direct
from raw_typed_answer import AnswerRow
from latent_relation_head import NEUTRAL
from latent_relation_head_fit import primitive
from weak_answer_witness import Replay,checked_interval
from predictive_state_operations import ticks,Refused as WorkRefused
from joint_latent_parse import Refused
from causal_native_package import u


def interval_product(a,b):
    V=tuple(x*y for x in a for y in b);return min(V),max(V)


def head_ratio(r,y,By):
    a=F(r.reserve,r.total);b=F(dict(r.extra).get(y,0),r.total);return a+b/By[1],a+b/By[0]


@dataclass(frozen=True)
class Row:
    n:int
    e:tuple # complete weighted h*old-relative head numerator
    ratio:tuple
    query:tuple


class Chart:
    """One immutable actual learned-state count chart. Cache exact
    unweighted per-term axis counts across all positively weighted
    banks/head/rate proposals. No source/provider replay per term edit.
    """
    def __init__(self,P,K,R,answers,Y,By):
        if not P.sealed or not hasattr(P,'chart')or P.chart.M.wire()!=K.program.wire()or any(tuple(P.chart.groups[g])!=(tuple(range(len(K.program.outputs)))if K.outputs(g)is None else K.outputs(g))for g in P.P.groups):raise ValueError('actual same immutable learned contextual state/provider')
        if R.base!=P.P.base or tuple((f.group,f.ref)for f in R.features)!=tuple((f.group,f.ref)for f in P.P.features)or tuple(K.schema.namespace(a.route,f.ref)if f.namespace is None else f.namespace for a,f in zip(R.base.atoms,R.features))!=P.P.namespaces:raise ValueError('actual same complete raw donor role/context feature scope')
        self.P=P;self.K=K;self.R=R;self.shape=widths(K,R);self.p=K.program.modulus;self.arity=len(R.base.atoms);self.answers=tuple(answers);I={y:i for i,y in enumerate(self.answers)};self.By=tuple(tuple(map(F,q))for q in By);Y=tuple(Y);self.Y=tuple(I[y]for y in Y);self.A=Arena(P.L);self.cache={};self.domains=[set()for _ in range(self.arity)];self.stats=Counter()
        if len(Y)!=len(P.frames)or len(self.By)!=len(Y)or any(len(q)!=2 or not 0<q[0]<=q[1]<=1 for q in self.By):raise ValueError('actual complete strongest old answer source')
        try:
            for f in P.frames:
                if len(f.roles)!=self.arity:raise ValueError('actual donor factor arity')
                for j,D in enumerate(f.roles):
                    for c in D:
                        w=c[1]
                        if w not in self.domains[j]:self.A.add(1+len(w));self.domains[j].add(w)
            self.domains=tuple(frozenset(D)for D in self.domains);self.N=sum(f.count for f in P.frames)
        except BaseException:self.close();raise
    def close(self):self.cache.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def get(self,axes):
        axes=tuple(axes);T=self.cache.get(axes)
        if T is not None:self.stats['term_cache_hits']+=1;return T
        P=self.P;L=P.L;A=Arena(L);R=[]
        try:
            for f in P.frames:
                P.W.charge(1+f.k*sum(map(len,f.roles)),kind='actual typed term sufficient counts');V=factor_rows(f.roles,axes,self.shape,self.p,f.k,L);n,h=term_counts(V,f.k,L)
                A.add(3+f.k*len(V));R.append((n,h,V))
            T=tuple(R);A.add(1+sum(len(a.wire())for a in axes));self.A.n+=A.n;A.n=0;self.cache[axes]=T;self.stats['term_charts']+=1;return T
        finally:A.close()
    def weighted(self,bank,i,V=None):
        V=tuple(self.get(t.axes)for t in bank.terms)if V is None else V;L=self.P.L
        return tuple((mul(t.ticket,R[i][0],L),mul(t.ticket,R[i][1],L),R[i][2])for t,R in zip(bank.terms,V))
    def rows(self,bank,rate):
        """Complete exact reference source law at actual fixed gate.
        No normalization subtraction of correlated probability boxes.
        """
        P=self.P;a=F(rate);V=tuple(self.get(t.axes)for t in bank.terms)
        if not 0<a<1:raise ValueError('actual positive old mixture reserve')
        for i,f in enumerate(P.frames):
            D=self.weighted(bank,i,V);n=sum(x for x,h,R in D);h=sum(h for x,h,R in D);l=u0=F(0)
            if not n:
                q=(1-a+a*f.old[0]/f.current[1],1-a+a*f.old[1]/f.current[0]);yield Row(0,(F(0),F(0)),q,q);continue
            for t,(_,z,R)in zip(bank.terms,D):
                p=head_ratio(t.head,self.Y[i],self.By[i]);l+=z*p[0];u0+=z*p[1]
            p=f.current;z=(1-a+a*l/(n*p[1]),1-a+a*u0/(n*p[0]));q=(1-a+a*F(h,n)/p[1],1-a+a*F(h,n)/p[0]);yield Row(n,(l,u0),z,q)
    def score(self,bank,rate):
        P=self.P;out=[[0,0]for _ in range(3)]
        for f,R in zip(P.frames,self.rows(bank,rate)):
            P.W.charge(1,kind='actual complete compatibility source score');z,q=R.ratio,R.query
            A=(z,q,(F(1),F(1))if not R.n else(z[0]/q[1],z[1]/q[0]))
            for j,(l,h)in enumerate(A):out[j][0]+=f.count*ticks(l,P.bits)[0];out[j][1]+=f.count*ticks(h,P.bits)[1]
        return dict(zip(('joint','query','answer'),map(tuple,out)))
    def detached(self,bank,rate):
        P=self.P;a=F(rate);V=tuple(self.get(t.axes)for t in bank.terms);l=h=0
        for i,f in enumerate(P.frames):
            n,q=detached_counts(bank,self.weighted(bank,i,V),f.k,P.L);R=(f.old[0]/f.current[1],f.old[1]/f.current[0])if not n else(q/f.current[1],q/f.current[0]);l+=f.count*ticks(1-a+a*R[0],P.bits)[0];h+=f.count*ticks(1-a+a*R[1],P.bits)[1]
        return l,h
    def upper(self,bank,*,fee_floor=0,required=0,seconds=None):
        """All term weights/heads and shared gate for this actual
        finite offered term library. Expert term posterior may vary
        arbitrarily per source event in this upper (proper relaxation).
        Future new product terms NOT excluded by this fixed library U.
        """
        P=self.P;V=tuple(self.get(t.axes)for t in bank.terms)
        def R():
            for i,f in enumerate(P.frames):
                q=max((F(A[i][1],A[i][0])for A in V if A[i][0]),default=F(0));u0=max(f.old[1]/f.current[0],q/(f.current[0]*self.By[i][0]));yield f.count,(F(1),u0)
        return shared_mixture_upper(R(),P.bits,P.W,P.L,fee_floor=fee_floor,required=required,seconds=seconds,expected_frames=len(P.frames),complete=True)
    def perspective(self,bank):
        """Fixed ACTUAL compatibility weights: proper head+outer rate
        become concave joint perspective (term is actual latent mode).
        EXACT same law, not EM expected-log authority.
        """
        P=self.P;V=tuple(self.get(t.axes)for t in bank.terms)
        def R():
            for i,f in enumerate(P.frames):
                T=self.weighted(bank,i,V);n=sum(n for n,h,R in T);H=tuple((u(j),h)for j,(n,h,R)in enumerate(T)if h)
                yield Observation(f.old,f.current,self.By[i],self.Y[i],n,H,f.count)
        return Panel(R(),self.answers,P.bits,P.L,P.W,P.source_token,P.old_token,expected_frames=len(P.frames))
    def with_heads(self,bank,point):
        if not 0<point.rate<1:raise Refused('actual strict deployed old reserve')
        T=[]
        for j,t in enumerate(bank.terms):
            q=tuple(v/point.rate for v in point.row(u(j),len(self.answers)));r=primitive(q);T.append(Term(t.ticket,t.axes,r))
        return Bank(bank.arity,T)


@dataclass(frozen=True)
class Direction:
    axes:tuple
    head:object
    value:tuple
    stats:dict


class Birth:
    """Actual denominator-aware derivative of adding positive term
    tau*product(axes) to current bank. Empty old expert support is an
    exact discontinuity: explicit demand births/replay, no derivative
    claim or omission-based family exclusion.
    """
    def __init__(self,C,bank,rate):
        self.C=C;self.bank=bank;self.a=F(rate);self.base=tuple(C.rows(bank,rate));self.P=C.P;self.A=Arena(self.P.L)
        try:self.A.add(6*len(self.base))
        except BaseException:self.close();raise
    def close(self):self.A.close();self.base=()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def pref(self,i):
        f=self.P.frames[i];B=self.base[i];a=self.a;l,h=B.e;n=B.n;p=f.current
        return a/((1-a)*p[1]*n+a*h),a/((1-a)*p[0]*n+a*l)
    def value(self,axes,head):
        C=self.C;P=self.P;L=P.L;S=P.S;R=[0,0];empty=0
        # Stream candidate term counts (do not retain every derivative
        # trial chart until selected actual physical offer).
        for i,(f,B)in enumerate(zip(P.frames,self.base)):
            P.W.charge(1+f.k*sum(map(len,f.roles)),kind='actual whole normalized term birth derivative');T=factor_rows(f.roles,axes,C.shape,C.p,f.k,L);n,h=term_counts(T,f.k,L)
            if not B.n:
                if n:empty+=f.count
                continue
            a,b=head_ratio(head,C.Y[i],C.By[i]);l,u0=B.e;z=interval_product(self.pref(i),(h*a-n*u0/B.n,h*b-n*l/B.n));R[0]+=floor(f.count*S*z[0]);R[1]+=ceil(f.count*S*z[1])
        return Direction(tuple(axes),head,tuple(R),dict(empty_support_birth=empty))
    def gradient(self,axes,head,role):
        C=self.C;P=self.P;L=P.L;S=P.S;G={};A=Arena(L)
        try:
            for w in C.domains[role]:A.add(3);G[w]=[0,0]
            for i,(f,B)in enumerate(zip(P.frames,self.base)):
                if not B.n:continue
                P.W.charge(1+f.k*sum(map(len,f.roles)),kind='actual arbitrary-arity normalized term adjoint');T=factor_rows(f.roles,axes,C.shape,C.p,f.k,L)
                Z=[]
                for j in range(f.k):Z.append(exclusive(tuple(V[j]for V in T),L)[1][role])
                a,b=head_ratio(head,C.Y[i],C.By[i]);l,u0=B.e;p=self.pref(i)
                for c,V in f.roles[role].items():
                    P.W.charge(f.k,kind='actual all-use typed axis derivative');n=mul(V[0],Z[0],L);h=0
                    for x,y in zip(V[1:],Z[1:]):h=add(h,mul(x,y,L),L)
                    v=interval_product(p,(h*a-n*u0/B.n,h*b-n*l/B.n));g=G[c[1]];g[0]+=floor(f.count*S*v[0]);g[1]+=ceil(f.count*S*v[1])
            return {w:tuple(v)for w,v in G.items()}
        finally:A.close()
    def axis(self,role,on):
        """Actual binary state predicate; choose shortest explicit
        default-gauge table (unseen values have that actual law).
        """
        D=self.C.domains[role];I=frozenset(on)
        if not I<=D:raise ValueError('actual complete offered state axis')
        R=(Axis.table(0,tuple((w,1)for w in sorted(I))),Axis.table(1,tuple((w,0)for w in sorted(D-I))))
        return min(R,key=lambda a:(len(a.wire()),a.wire()))
    def optimize(self,axes,head):
        """Finite exact all-use coordinate best-response direction;
        actual derivative boxes decide strict continuation. Negative
        intermediate rates/whole CP do not constrain linked term birth.
        This is proposal, NOT all compatibility optimization.
        """
        C=self.C;R=list(axes);seen=set();prev=None
        while True:
            k=tuple(R)
            if k in seen:return
            seen.add(k);z=self.value(k,head);yield z
            if prev is not None and z.value[0]<=prev.value[1]:return
            prev=z
            for j in range(C.arity):
                G=self.gradient(R,head,j);on=set()
                for w,(a,b)in G.items():
                    if a>0 or b>=0 and R[j].value(w,C.shape[j],C.p)>0:on.add(w)
                R[j]=self.axis(j,on)
            if any(not any(a.value(w,s,C.p)for w in D)for a,s,D in zip(R,C.shape,C.domains)):return
    def seeds(self):
        """Actual role-ordered compatible positive demand, not all
        Cartesian state tuples. Whole answer-specific and pooled source
        priority. Actual negative directions never prove family absent.
        """
        C=self.C;P=self.P;D={};A=Arena(P.L)
        try:
            for i,(f,B)in enumerate(zip(P.frames,self.base)):
                for j in range(1,f.k):
                    X=[];q=F(1)
                    for U in f.roles:
                        P.W.charge(len(U),kind='actual typed operation positive demand seed');T=[(F(v[j],v[0]),c[1])for c,v in U.items()if v[j]]
                        if not T:q=F(0);break
                        v,w=max(T,key=lambda t:(t[0],t[1]));q*=v;X.append(w)
                    if not q:continue
                    k=tuple(X);z=max(F(0),q-(B.e[1]/B.n if B.n else F(0)))*f.count
                    for y in (-1,C.Y[i]):
                        c=y,k
                        if c not in D:A.add(3+sum(map(len,k)));D[c]=[F(0),0]
                        D[c][0]+=z;D[c][1]+=f.count
            R={}
            for (y,k),(q,n)in D.items():
                h=R.get(y)
                if h is None or(q,n,k)>(h[0],h[1],h[2]):R[y]=(q,n,k)
            # Actual old head plus positive near-literal vertices; N+1
            # reserve scale gives <log2(e) reserve debt on N events.
            heads={-1:NEUTRAL,**{j:AnswerRow(1,((j,C.N),))for j in range(len(C.answers))}}
            for y,r in heads.items():
                yield (ONE,)*C.arity,r
                if y in R:yield tuple(self.axis(j,(w,))for j,w in enumerate(R[y][2])),r
        finally:A.close()
    def directions(self):
        seen=set()
        for axes,head in self.seeds():
            for z in self.optimize(axes,head):
                k=z.axes,z.head
                if k not in seen:seen.add(k);yield z


@dataclass(frozen=True)
class WeightOffer:
    bank:object
    rate:F
    value:tuple


def add_term(bank,axes,head,weight):
    """Actual rational relative term weight, canonical physical tickets."""
    w=F(weight)
    if w<=0:raise ValueError('actual positive new operation ticket')
    T=tuple(Term(t.ticket*w.denominator,t.axes,t.head)for t in bank.terms)+(Term(w.numerator,tuple(axes),head),)
    return Bank(bank.arity,T)


def weight_offers(C,bank,rate,direction,*,seconds=None):
    """Denominator-aware concave MM proposal along a positive term
    birth, reference current bank. Actual finite weights selected by
    robust positive numerator-log lower minus denominator tangent.
    This is NOT a global concavity claim for log numerator−log norm.
    """
    P=C.P;a=F(rate);A=C.get(direction.axes);B=tuple(C.rows(bank,rate));S=P.S;H=Counter();pen=F(0);scale=sum(t.ticket for t in bank.terms)or 1;active=0
    # β blends normalized old term weights with one new unit term.
    # Empty base events change discontinuously for β>0; their gain is
    # constant in β and irrelevant to this within-positive optimum.
    for i,(f,R)in enumerate(zip(P.frames,B)):
        n,h,_=A[i]
        if not R.n:continue
        p=f.current;x,y=head_ratio(direction.head,C.Y[i],C.By[i]);z0=(1-a)*R.n+a*R.e[1]/p[0];z1=(1-a)*n+a*h*x/p[1]
        H[F(scale)*z1/z0]+=f.count;pen+=f.count*(F(scale*n,R.n)-1);active+=f.count
    if not active:return (add_term(bank,direction.axes,direction.head,F(scale)),)
    # Exact monotone derivative of actual robust lower envelope.
    def derivative(t):
        v=-pen
        for x,n in H.items():
            P.W.charge(1,kind='actual denominator-aware term scalar derivative');d=1-t+t*x
            if not d:return -float('inf')
            v+=n*(x-1)/d
        return v
    if seconds is not None and (not isfinite(seconds)or seconds<=0):raise ValueError('actual local term-line proposal time')
    end=P.W.end if seconds is None else min(P.W.end,perf_counter()+seconds);lo=F(0);hi=F(1);t=F(0)
    if derivative(lo)>0:
        t=F(1,2)
        while perf_counter()<end:
            g=derivative(t)
            # Concavity certifies the implemented lower-surrogate
            # regret <= tangent gap, 1/ln2<3/2. One physical byte is
            # the actual proposal resolution, not true ratio optimum.
            gap=F(3,2)*max(F(0),g*(hi-t),-g*(t-lo))
            if gap<=8:break
            if g>0:lo=t
            else:hi=t
            t=(lo+hi)/2
    # The true smallest positive new term ticket relative to actual
    # current primitive bank is always offered, even if the cold MM
    # line prefers zero (finite/discontinuous births are possible).
    R={F(1,scale)}
    if 0<t<1:
        R.add(t/(1-t));D=t.denominator;r=t.numerator
        for j in (r-1,r+1):
            if 0<j<D:R.add(F(j,D-j))
        # Actual ULEB denominator width plateaus below the witnessed
        # one-byte lower-surrogate reference. Code and true score
        # reprice all rates; this is not a full physical optimum.
        w=127
        while w<D:
            for j in {floor(w*t),ceil(w*t)}:
                if 0<j<w:R.add(F(j,w-j))
            w=128*(w+1)-1
    return tuple(add_term(bank,direction.axes,direction.head,scale*w)for w in sorted(R))


def fit(C,bank,initial_rate,base,*,fee_floor,required=0,physical=None,verify=None,seconds=None,gradient_factory=None,materialize=None):
    """Fixed actual term weight bank: exact joint perspective EM and
    actual full JCT1 code/replay. Optional exact same-law axis compiler
    may change decoded key representation, never counts. Strongest
    same-input old-answer and detached marginal controls.
    """
    from contextlib import ExitStack
    P=C.P;Q=C.perspective(bank);out=[];reason=None;verified=None;controls={}
    def model(point):
        B=C.with_heads(bank,point);M=Model(base,C.K,C.R,B,point.rate)
        return M if materialize is None else materialize(M)
    def build(point):return model(point).wire()
    try:
        with ExitStack()as stack:
            grad=None
            if gradient_factory is not None:
                Z=gradient_factory(Q)
                if hasattr(Z,'__enter__')and hasattr(Z,'__exit__'):Z=stack.enter_context(Z)
                elif hasattr(Z,'close'):stack.callback(Z.close)
                grad=getattr(Z,'gradient',Z)
            E=em_upper(Q,initial_rate,fee_floor=fee_floor,required=required,seconds=seconds,gradient=grad);U=E.gradient.upper-fee_floor
            if U<=required:return dict(upper=U,offers=(),verified=None,stats=E.stats)
            for p in dict.fromkeys((Q.point(F(initial_rate)),*E.offers)):
                R,s=sparse_offers(Q,p,build,len(base),fee_floor=fee_floor,physical=physical,seconds=seconds);out.extend(R)
            out.sort(key=lambda t:(-t.paid[0],len(t.cp),t.cp))
            if out:
                A=out[0];M=model(A.point);B=C.with_heads(bank,A.point);c=M.without_head().wire();d=M.detached().wire();f=8*(len(c)-len(base))*P.S;g=8*(len(d)-len(base))*P.S;q=A.score['query'];z=C.detached(B,A.point.rate)
                controls=dict(same_input=(q[0]-f,q[1]-f),detached=(z[0]-g,z[1]-g),same_input_cp=c,detached_cp=d)
                if verify is not None and A.paid[0]>required:
                    R=verify(A.cp)
                    if not isinstance(R,Replay)or not R.complete or R.cp!=A.cp or R.source_token!=P.source_token or R.old_token!=P.old_token or R.bits!=P.bits or R.frames!=Q.N:raise Refused('actual independent decoded compatibility source replay')
                    l,h=checked_interval(R.raw);a,b=A.score['joint'];fee=8*(len(A.cp)-len(base))*P.S
                    if max(l,a)>min(h,b):raise ValueError('actual weighted role count vs decoded compatibility disagreement')
                    if l-fee>required:verified=dict(cp=A.cp,point=A.point,paid=(max(l,a)-fee,min(h,b)-fee))
    except REFUSALS as e:reason=str(e);U=locals().get('U',Q.raw_ceiling-fee_floor)
    finally:Q.close()
    return dict(upper=U,offers=tuple(out),verified=verified,controls=controls,stats=E.stats if 'E'in locals()else {},reason=reason)


def tensor_frame_upper(f,L,W):
    """Maximum hit fraction of ANY nonnegative typed cell-tuple
    compatibility weights, independently relaxed at this actual frame.
    Each block has complete raw witness product; its h/n is sum over
    actual disjoint inverse maps of products of role-wise fractions.
    Adaptive exact branch on actual finite cell support; unfinished
    boxes retain rigorous upper, no Cartesian product requirement.
    """
    from heapq import heappush,heappop
    if any(not D for D in f.roles)or f.k==1:return F(0),F(0),True
    R=tuple(tuple(tuple(F(v[j],v[0])for j in range(1,f.k))for v in D.values())for D in f.roles);m=len(R);k=f.k-1;A=Arena(L)
    # Full product-per-inverse maxima is exact for one inverse map.
    M=tuple(tuple(max(v[j]for v in D)for j in range(k))for D in R);Z=[(F(1),)*k]*(m+1)
    for r in range(m-1,-1,-1):Z[r]=tuple(x*y for x,y in zip(M[r],Z[r+1]))
    U=min(F(1),sum(Z[0],F(0)))
    if k==1:return U,U,True
    best=F(0);Q=[];seq=0
    try:
        # Actual complete one-coordinate maximizing tuple provides
        # a witness, not guessed per-event optimum.
        for j in range(k):
            V=tuple(max(D,key=lambda v:(v[j],v))for D in R);z=sum((reduce(lambda a,b:a*b,(v[t]for v in V),F(1))for t in range(k)),F(0));best=max(best,z)
        if best>=U:return best,U,True
        A.add(2+k);heappush(Q,(-U,seq,0,(F(1),)*k));seq+=1
        while Q and -Q[0][0]>best:
            h,_,r,X=Q[0];D=R[r];B=Arena(L);T=[]
            try:
                W.charge(len(D)*k,kind='actual arbitrary compatibility tensor ratio branch')
                for v in D:
                    Y=tuple(x*y for x,y in zip(X,v));u0=min(F(1),sum((x*y for x,y in zip(Y,Z[r+1])),F(0)))
                    if r+1==m:best=max(best,u0)
                    elif u0>best:B.add(2+k);T.append((u0,Y))
                # Parent remains if child named/resource construction
                # refuses; complete children admitted before replacing.
                A.n+=B.n;B.n=0
            finally:B.close()
            heappop(Q);A.drop(2+k)
            for u0,Y in T:heappush(Q,(-u0,seq,r+1,Y));seq+=1
        return best,max(best,-Q[0][0]if Q else best),True
    except (Refused,WorkRefused,MemoryError):return best,U,False
    finally:A.close()


def arbitrary_tensor_upper(C,*,fee_floor=0,required=0,seconds=None):
    """ALL nonnegative weights/term heads over this actual fixed
    learned state and donor scope, not merely common-key equality.
    Perfect answer, per-event compatibility allocation relaxation,
    one shared outer rate. If negative, no W can pay under certified
    actual mandatory fee. Future state/port representation changes
    are not excluded.
    """
    P=C.P;stats=Counter()
    def rows():
        for i,f in enumerate(P.frames):
            lo,h,complete=tensor_frame_upper(f,P.L,P.W);stats['exact_frames']+=int(complete);stats['resource_relaxed']+=int(not complete)
            u0=max(f.old[1]/f.current[0],h/(f.current[0]*C.By[i][0]));yield f.count,(F(1),u0)
    B=shared_mixture_upper(rows(),P.bits,P.W,P.L,fee_floor=fee_floor,required=required,seconds=seconds,expected_frames=len(P.frames),complete=True)
    return B,dict(stats)


def compile_axes(M,Builder,L=None):
    """Exact ALL-context operation representation replacement. Convert
    actual finite axis tables into shared CKP scalar readouts, then
    retain only coordinates used by actual term modes. Old packed key
    byte layout may change, so EVERY nonconstant finite table must
    be compiled; arbitrary large weights retain original exact table
    fallback. Compare actual full CP, not a guessed axis tariff.
    """
    from contextual_join_recipe import Keys
    from linear_key_operation import _bytes,_width
    P=M.K.program;q=P.modulus;B=Builder(P.schema,q,L=L);I={}
    for i,s in enumerate(P.steps):z=s.remap(I);I[i]=B.emit(z.tag,z.args)
    O=tuple(I[r]for r in P.outputs);groups={f.group for f in M.R.features};R={g:tuple(O[j]for j in(tuple(range(len(O)))if M.K.outputs(g)is None else M.K.outputs(g)))for g in groups};out={g:[]for g in groups};cache={}
    def unpack(w,n):
        if len(w)!=_bytes(n,q):return None
        b=_width(q);z=int.from_bytes(w,'little');V=tuple((z>>(j*b))&((1<<b)-1)for j in range(n))
        return V if z>>(n*b)==0 and all(v<q for v in V)else None
    def scalar(g,a):
        k=g,a
        if k in cache:return cache[k]
        V=R[g];n=len(V)
        if a.tag:r=V[a.coordinate]
        elif not a.overrides:
            return a # exact arbitrary constant axis, no state read
        else:
            if max((a.default,*(v for w,v in a.overrides)))>=q:raise Refused('actual nonnegative axis ticket exceeds scalar modulus; exact table fallback')
            A=[]
            for w,v in a.overrides:
                T=unpack(w,n)
                if T is None:continue # impossible decoded state bytes
                e=B.product(tuple(B.equal(r,z)for r,z in zip(V,T)));A.append((e,v-a.default))
            r=B.affine(tuple(A),bias=a.default)
        if r not in out[g]:out[g].append(r)
        z=Axis.readout(out[g].index(r));cache[k]=z;return z
    try:
        T=[]
        for t in M.B.terms:T.append(Term(t.ticket,tuple(scalar(f.group,a)for f,a in zip(M.R.features,t.axes)),t.head))
        V=[];I0={};G=[]
        for g,R0 in sorted(out.items()):
            J=[]
            for r in R0:
                if r not in I0:I0[r]=len(V);V.append(r)
                J.append(I0[r])
            G.append((g,tuple(J)))
        K=Keys(B.finish(tuple(V)),tuple(G));N=Model(M.base,K,M.R,Bank(M.B.arity,T),M.a,M.mode)
        return min((M,N),key=lambda x:(len(x.wire()),x.wire()))
    except Refused:return M
