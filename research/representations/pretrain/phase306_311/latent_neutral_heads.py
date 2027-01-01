"""Actual neutral typed-state source head birth, no hidden labels.

Architecture supplies complete neutral_events(M,A,source): proper
top-state posterior w before actual observed byte/STOP, strongest
old B(y), actual causal type/program. At neutral old head, all-use
first derivative for literal y is Σw(1[y_i=y]/B_i−1). A source
proper state-head candidate has exact complete-data Jensen LOWER
on the full attached observed log likelihood:
  log E_neutral Π_i r_i(S_i) >= Σ_i Σ_s w_is log r_i(s).
The same lower also bounds from below the matched detached public
neutral-marginal mixture. Actual full and detached score/code needed
to claim a latent advantage. Their scopes must not be conflated.

A one-pass directed occupation/inverse/variance/max panel supports
proper zero-support literal births and arbitrary multi-atom head
proposals, without retaining every latent source occurrence.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from math import ceil,floor
from types import MappingProxyType
from predictive_state_operations import ticks,ln2_ticks
from pst_exposure_upper import Stats,mixture_upper
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from typed_positive_learning import primitive,tickets_for,REFUSALS


def _floorlog2(x):
    n,d=x.numerator,x.denominator;k=n.bit_length()-d.bit_length()
    if (n<d<<k if k>=0 else n<<(-k)<d):k-=1
    return k


class Bin:
    def __init__(self):self.nl=self.nh=self.jl=self.jh=0;self.a=None;self.b=0
    def add(self,w,p,S):
        l,h=w;a,b=1/p[1],1/p[0]
        self.nl+=floor(S*l);self.nh+=ceil(S*h);self.jl+=floor(S*l*a);self.jh+=ceil(S*h*b)
        z=floor(S*a);self.a=z if self.a is None else min(self.a,z);self.b=max(self.b,ceil(S*b))


class Hit:
    def __init__(self,bins=False):self.nl=self.nh=self.jl=self.jh=self.vh=self.hm=0;self.bins={}if bins else None
    def add(self,w,p,S,A):
        a,b=w;l,h=p;self.nl+=floor(S*a);self.nh+=ceil(S*b);self.jl+=floor(S*a/h);self.jh+=ceil(S*b/l);x=1/l-1
        self.vh+=ceil(S*b*x*x);self.hm=max(self.hm,ceil(S*x))
        if self.bins is not None:
            k=_floorlog2(1/h);B=self.bins.get(k)
            if B is None:
                r=False
                try:A.add(7);r=True;B=Bin();self.bins[k]=B
                except REFUSALS:
                    # Optional dyadic refinement only. Every event
                    # already contributes to the complete global hit.
                    A.drop(7*(len(self.bins)+int(r and k not in self.bins)));self.bins=None;return
            B.add(w,p,S)
    def chart(self,S):
        if self.bins is not None:return tuple((q.nl,q.nh,q.jl,q.jh,q.a,q.b)for q in self.bins.values())
        return ((self.nl,self.nh,self.jl,self.jh,S,S+self.hm),)


class RowStats:
    def __init__(self,S,bins=False):self.S=S;self.nl=self.nh=0;self.Y={};self.bins=bins
    def add(self,y,w,p,A):
        a,b=w;S=self.S;self.nl+=floor(S*a);self.nh+=ceil(S*b)
        H=self.Y.get(y)
        if H is None:A.add(7);H=Hit(self.bins);self.Y[y]=H
        H.add(w,p,S,A)
    def derivative(self,y):
        H=self.Y.get(y);return (-self.nh,-self.nl)if H is None else (H.jl-self.nh,H.jh-self.nl)
    def tangent_upper(self,bits):
        # Global concavity upper on DETACHED neutral public marginal
        # mixture (and Jensen objective), NOT arbitrary attached HMM.
        z=max(0,*(self.derivative(y)[1]for y in self.Y));q=ln2_ticks(bits)[0]
        return ceil(F(z*(1<<bits),q))
    def literal_proposal(self,y):
        H=self.Y[y];S=self.S;D=self.derivative(y)[0]
        if D<=0:return ()
        V=H.vh+max(0,self.nh-H.nl);h=F(max(S,H.hm),S)
        A=min(F(1,2)/h,F(D,2*V))if V else F(1,2)/h
        # Stronger concave Jensen secant lower at actual max hit
        # inverse excess (unnormalized occupancy ticks).
        d=max(0,H.jl-H.nh);b=max(0,self.nh-H.nl);z=F(H.hm,S)
        B=F(0)if z==0 else F(d,z)
        R=[A]
        if d>b:
            x=F(d-b,z*(B+b))if z and B+b else F(1)
            R.append(min(F(1),x))
        return tuple(x for x in R if x>0)
    def chord(self,weights,bits):
        """Exact directed source complete-data lower/upper *chord*
        objective, not source likelihood upper. weights proper old+
        actual literal extras. For each y, h=1/B∈[1,1+Hmax],
        log(p0+p_y h) lies above its endpoint chord. Actual
        weighted endpoint occupation boxes from same J/n moments.
        """
        w=tuple(map(F,weights[0:1]));p=F(weights[0]);D=dict(weights[1]);S=self.S
        if p<=0 or any(a<0 for a in D.values())or p+sum(D.values(),F(0))!=1:raise ValueError('actual proper old-relative categorical row')
        l=h=F(0)
        def term(q,A):
            a,b=ticks(q,bits);v=tuple(x*y for x in A for y in(a,b));return min(v),max(v)
        for y,H in self.Y.items():
            q=D.get(y,F(0))
            for nl,nh,jl,jh,a,b in H.chart(S):
                x=p+q*F(a,S)
                if a==b:
                    t,v=term(x,(F(nl,S),F(nh,S)));l+=t;h+=v;continue
                # Actual inverse h∈[a/S,b/S], endpoint occupation
                # A=(J−h0 n)/(h1−h0), B=n−A.
                z=F(b-a,S);h0=F(a,S)
                al=max(F(0),(F(jl,S)-h0*F(nh,S))/z);ah=min(F(nh,S),max(F(0),(F(jh,S)-h0*F(nl,S))/z))
                if al>ah:raise AssertionError('actual occupied endpoint interval')
                bl=max(F(0),F(nl,S)-ah);bh=max(F(0),F(nh,S)-al)
                t,v=term(x,(bl,bh));l+=t;h+=v
                t,v=term(x+q*z,(al,ah));l+=t;h+=v
        return floor(l),ceil(h)
    def proposals(self,bits):
        """Actual proper finite head offers: each certified literal cold
        direction plus shared multi-atom midpoint Jensen KKT proposal.
        Every proposal gets exact robust chord lower and full physical
        code. No all-rate optimum/exclusion for attached model.
        """
        from latent_stack_language import Emission
        P={Emission(1)};S=self.S
        for y,H in self.Y.items():
            for a in self.literal_proposal(y):
                D=1+floor(F(3*self.nh,8*S));V=[D];z=127
                while z<D:V.append(z);z=128*(z+1)-1
                for d in set(V):
                    x=ceil(d*a);r=max(1,ceil(d*(1-a)));P.add(Emission(r,((y,x),))if x else Emission(1))
        # Midpoint inverse-moment KKT raw upper optimizer proposes a
        # proper multi-atom row, no midpoint used as evidence.
        H=Stats(1)
        for y,X in self.Y.items():
            n=(X.nl+X.nh)//2;j=max(n,(X.jl+X.jh)//2)
            if n:H.add(y,n,j)
        if H.n:
            _,a,Z=mixture_upper(H,bits);Y=tuple(y for y,x in Z);w=(a,)+tuple(x for y,x in Z);N=F(self.nh,S);D=1+floor(3*N*len(w)/16);V=[D];z=127
            while z<D:V.append(z);z=128*(z+1)-1
            for d in set(V):
                T=[ceil(d*x)for x in w];T[0]=max(1,T[0]);P.add(Emission(T[0],tuple((y,n)for y,n in zip(Y,T[1:])if n)))
        A=[]
        for r in P:
            z=r.total;w=(F(r.reserve,z),tuple((y,F(n,z))for y,n in r.extra));A.append((r,self.chord(w,bits)[0]))
        return tuple(sorted(A,key=lambda q:(-q[1],len(q[0].wire()),q[0].wire())))


@dataclass(frozen=True)
class HeadOffer:
    model:object
    cp:bytes
    lower:int # actual full attached and detached sufficient raw lower
    paid_lower:int
    control:object
    scope:str


class Panel:
    """Complete actual neutral state occupation source, source owner
    supplied tokens. Rows by physical top (type,value), matched type-
    only control with exact occupancy1. No current observed symbol
    used to construct the pre-event marginal itself.
    """
    def __init__(self,M,bits,L,W,source_token,old_token,expected,*,bins=True):
        if source_token is None or old_token is None or type(expected)is not int or expected<1 or any(h.default.extra or any(r.extra for i,r in h.rows)for h in M.heads):raise ValueError('actual neutral old head, complete source identity and extent')
        self.M=M;self.bits=bits;self.S=1<<bits;self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.expected=expected;self.bins=bool(bins);self.A=Arena(L);self.rows={};self.types={};self.n=0;self.sealed=False;self.valid=True;self.raw_ceiling=0;self.occurrences=0
    def close(self):self.rows.clear();self.types.clear();self.A.close();self.sealed=False;self.valid=False
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def add(self,e,*,owner_certified=False):
        try:self._add(e,owner_certified=owner_certified)
        except BaseException:self.close();raise
    def _add(self,e,*,owner_certified=False):
        if not self.valid or self.sealed or self.n>=self.expected or owner_certified is not True or not 0<=e.type<len(self.M.types)or type(e.y)is not int or not 0<=e.y<=256:raise ValueError('actual complete neutral causal event')
        p=tuple(map(F,e.old));Q=tuple((i,(F(w[0]),min(F(1),F(w[1]))))for i,w in e.marginal)
        if not 0<p[0]<=p[1]<=1 or len({i for i,w in Q})!=len(Q)or any(not 0<=i<self.M.types[e.type].dim or not 0<=w[0]<=w[1]<=1 for i,w in Q)or sum(w[0]for i,w in Q)>1 or sum(w[1]for i,w in Q)<1:raise ValueError('actual normalized directed neutral top state')
        R=self.types.get(e.type)
        if R is None:self.A.add(3);R=RowStats(self.S,self.bins);self.types[e.type]=R
        R.add(e.y,(F(1),F(1)),p,self.A)
        for i,w in Q:
            if not w[1]:continue
            k=e.type,i;R=self.rows.get(k)
            if R is None:self.A.add(4);R=RowStats(self.S,self.bins);self.rows[k]=R
            self.W.charge(1,kind='actual all-use neutral typed head moment');R.add(e.y,w,p,self.A);self.occurrences+=1
        self.raw_ceiling+=ticks(1/p[0],self.bits)[1];self.n+=1
    def seal(self):
        if not self.valid or self.sealed or self.n!=self.expected:raise ValueError('actual complete all-use neutral source event extent')
        self.sealed=True;return self
    def summary(self):
        if not self.valid or not self.sealed:raise ValueError('actual complete neutral source required')
        U=sum(r.tangent_upper(self.bits)for r in self.rows.values());T=sum(r.tangent_upper(self.bits)for r in self.types.values())
        return dict(events=self.n,actual_state_rows=len(self.rows),actual_types=len(self.types),state_occurrences=self.occurrences,dyadic_bins=sum(len(h.bins)for r in (*self.rows.values(),*self.types.values())for h in r.Y.values()if h.bins is not None),unbinned_hits=sum(h.bins is None for r in (*self.rows.values(),*self.types.values())for h in r.Y.values()),detached_all_rate_upper=min(U,self.raw_ceiling),type_only_upper=min(T,self.raw_ceiling),raw_ceiling=self.raw_ceiling,scope='actual fixed neutral source; detached/all Jensen upper only, attached unrestricted')
    def _build(self,rows,type_only,mode):
        from latent_stack_language import Model,Emission,Head
        M=self.M;H=[]
        for t,d in enumerate(M.types):
            if type_only:H.append(Head(rows.get(t,Emission(1))));continue
            Q={i:r for (j,i),r in rows.items()if j==t};A={Emission(1),*Q.values()}
            # Off-source unknown state fallback neutral always, unless
            # ALL actual finite states have supplied law. Only then
            # an actual learned default is equivalent to full table.
            if len(Q)<d.dim:A={Emission(1)}
            h=min((Head(r,tuple(sorted(Q.items())))for r in A),key=lambda x:(len(x.wire()),x.wire()));H.append(h)
        Z=Model(M.old,M.bank,M.features,M.reset,M.segment_limit,M.types,M.initial,M.prior,tuple(H),M.ops,M.programs,M.rules,mode)
        from latent_model_wrappers import replace_inner
        return replace_inner(M,Z)
    def offers(self,*,type_only=False,physical=None):
        if not self.valid or not self.sealed:raise ValueError('actual complete all-use neutral source')
        D=self.types if type_only else self.rows;best={};out=[];base=len(self.M.old);S=self.S
        for k,r in D.items():
            for q,l in r.proposals(self.bits):
                self.W.charge(1,kind='actual neutral typed literal/multi-row birth CP')
                if not q.extra:continue
                m=self._build({k:q},type_only,0);cp=m.wire();d=8*S*(len(cp)-base)
                if physical is not None and len(cp)>physical:continue
                c=self._build({k:q},type_only,1);z=HeadOffer(m,cp,l,l-d,c,'one actual state/type head birth')
                out.append(z)
                if l>0 and(k not in best or l>best[k][1]):best[k]=(q,l)
        if best:
            A={k:q for k,(q,l)in best.items()};l=sum(x for q,x in best.values());m=self._build(A,type_only,0);cp=m.wire();c=self._build(A,type_only,1)
            if physical is None or len(cp)<=physical:out.append(HeadOffer(m,cp,l,l-8*S*(len(cp)-base),c,'linked proper actual neutral head birth'))
        # Robust lower priority only; negative lower is NOT exclusion.
        return tuple(sorted({x.cp:x for x in out}.values(),key=lambda x:(-x.paid_lower,len(x.cp),x.cp)))
