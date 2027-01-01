"""Actual causal operation learning over the same JML1 role+PPM experts.

No raw source loader; caller supplies owner-bound complete RLI1 ledger
and actual field extents, used ONLY to identify observed STOP events.
Current symbol/ratio never enters its own causal context. Finite
context operation is a portable shared deterministic transducer of
PAST expert evidence comparisons, distinct from any gold label.

Each context has persistent independent latent expert identity over a
shared finite rational rate bank. Proper prequential Bayes law.
Context-free adaptive mixture of SAME rate bank/prior is mandatory
matched control. All static structure/rates/priors encoded; strongest
old fixed JML rate is exact neutral expert0. Actual trained posterior
state bytes and wall cost are a separate deployment receipt.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from array import array
from math import ceil,floor,gcd
from struct import unpack_from
from causal_native_package import u,blob,Reader as Code,finish
from phase194_joint_local import read_jml
from predictive_state_operations import map_wire,map_read,ln2_ticks,ticks
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from prequential_group_evidence import Source,Epoch,prior,REFUSALS


def _pair(w,i,L):
    m,e,n,f=unpack_from('<QqQq',w,12+32*i)
    if not 1<<63<=m<1<<64 or not 1<<63<=n<1<<64:raise ValueError('actual normalized RLI1 dyadic endpoint')
    if L.bits is not None and 64+max(abs(e),abs(f))>L.bits:raise Refused('actual directed RLI endpoint limb cap')
    a=F(m<<e)if e>=0 else F(m,1<<(-e));b=F(n<<f)if f>=0 else F(n,1<<(-f))
    if not 0<a<=b:raise ValueError('actual ordered positive role/base ratio')
    return a,b


def _invalid(A,B,K):
    """Indices k in 0..K with A<=2^-k<B, one contiguous interval.
    Exact binary searches; no floating threshold or source model fit.
    """
    if B<=0 or A>1 or A>=B:return 0
    l,r=0,K+1
    while l<r:
        m=(l+r)//2
        if F(1,1<<m)<B:r=m
        else:l=m+1
    i=l;l,r=0,K+1
    while l<r:
        m=(l+r)//2
        if F(1,1<<m)<A:r=m
        else:l=m+1
    j=l
    return ((1<<j)-1)^((1<<i)-1)if j>i else 0


def threshold(k):
    """k=None means exact comparison to 1; else dead band [1/t,t]
    with t=1+2^-k. True exact probability defines deployed tag.
    """
    if k is None:return F(1),F(1)
    if type(k)is not int or k<0:raise ValueError('actual dyadic evidence threshold exponent')
    t=1+F(1,1<<k);return 1/t,t


def tag(a,b,k):
    l,h=threshold(k)
    if b<l:return 0
    if a>h:return 2
    if a>=l and b<=h:return 1
    return None


def choose_threshold(w,n,L,W,*,max_exponent=64):
    """Closest to evidence-neutral among actual finite dyadic dead
    bands whose ALL source classifications are certified. 64 default
    derives from RLI1 normalized mantissa precision, not search magic.
    Exact comparator preferred when every observed interval permits it.
    No trial across answer labels or likelihoods.
    """
    if type(max_exponent)is not int or max_exponent<0:raise ValueError('actual evidence observer precision bound')
    valid=(1<<(max_exponent+1))-1;exact=True
    for i in range(n):
        W.charge(1,kind='actual input-only evidence comparison certification');a,b=_pair(w,i,L)
        exact&=tag(a,b,None)is not None
        if valid:
            valid&=~(_invalid(a-1,b-1,max_exponent)|_invalid(1/b-1,1/a-1,max_exponent))
    return (None,True)if exact else (valid.bit_length()-1,True)if valid else (None,False)


def contrast(a,b,g):
    # f(R) strictly increasing; role/PPM normalized against actual
    # strongest old JML1 gate g, not pure PPM.
    d=(a-1)/(1-g+g*a);e=(b-1)/(1-g+g*b)
    z=max(F(0),d,-e);M=max(1+(1-g)*e,1-g*d)
    return d,e,(z/M)**2


@dataclass(frozen=True)
class Machine:
    k:object
    group:tuple
    maps:tuple # six fixed event op maps; tag + 3*observed_STOP
    initial:int=0
    reset:bool=False # state reset only, NOT posterior reset
    phase:bool=False
    def __post_init__(self):
        K=len(self.group)
        if not K or self.k is not None and(type(self.k)is not int or self.k<0)or type(self.initial)is not int or not 0<=self.initial<K or type(self.reset)is not bool or type(self.phase)is not bool or len(self.maps)!=6 or any(len(a)!=K or any(type(v)is not int or not 0<=v<K for v in a)for a in self.maps)or any(type(v)is not int or v<0 for v in self.group):raise ValueError('actual finite causal evidence operation')
        D={};G=tuple(D.setdefault(v,len(D))for v in self.group)
        object.__setattr__(self,'group',G);object.__setattr__(self,'maps',tuple(tuple(a)for a in self.maps))
    @classmethod
    def constant(cls,phase=False):return cls(None,(0,),((0,),)*6,0,False,phase)
    @classmethod
    def boundary(cls):return cls(None,(0,1),((0,0),)*3+((1,1),)*3,1,False,False)
    @classmethod
    def previous(cls,k,reset=False,phase=False):return cls(k,(0,1,2),tuple((j%3,)*3 for j in range(6)),1,reset,phase)
    @property
    def groups(self):return 1+max(self.group)
    @property
    def uses_tag(self):return any(self.maps[i]!=self.maps[i+1]for i in(0,1,3,4))
    def context(self,s,phase):return self.group[s]+(self.groups*phase if self.phase else 0)
    def advance(self,s,t,stop):return self.initial if stop and self.reset else self.maps[t+3*int(stop)][s]
    def clone(self,state):
        K=len(self.group)
        if not 0<=state<K:raise ValueError('actual neutral state lift')
        return Machine(self.k,self.group+(self.group[state],),tuple(a+(K if a[state]==state else a[state],)for a in self.maps),self.initial,self.reset,self.phase)
    def bind(self,event,state,dest):
        A=[list(a)for a in self.maps];A[event][state]=dest
        return Machine(self.k,self.group,tuple(tuple(a)for a in A),self.initial,self.reset,self.phase)
    def split_group(self,state):
        A=list(self.group);A[state]=self.groups;return Machine(self.k,tuple(A),self.maps,self.initial,self.reset,self.phase)
    def wire(self):
        K=len(self.group);A=[]
        for a in self.maps:A.append(blob(map_wire(a,())))
        return u(0 if self.k is None else self.k+1)+u(K)+u(self.initial)+bytes((int(self.reset)+2*int(self.phase),))+b''.join(map(u,self.group))+b''.join(A)
    @classmethod
    def read(cls,w):
        R=Code(w);k=R.uint();K=R.uint();s=R.uint();t=R.raw(1)[0]
        if t>3:raise ValueError('actual causal evidence state flags')
        G=tuple(R.uint()for _ in range(K));A=tuple(map_read(R.blob(),K,())for _ in range(6));M=cls(k-1 if k else None,G,A,s,bool(t&1),bool(t&2));finish(R,M.wire());return M


class Moments:
    def __init__(self):self.n=self.dl=self.dh=self.c=0
    def add(self,l,h,c):
        self.n+=1;self.dl+=l;self.dh+=h;self.c+=c
    def upper(self,g,bits):
        """Strong concavity over COMPLETE continuum alpha∈[0,1].
        log natural<=x*D_sign - x²*C/2 where x=alpha-g, C
        sums per-event min -second derivative over full simplex.
        """
        S=1<<bits;A=[(F(0),g)]
        for d,r,sign in ((self.dh,1-g,1),(-self.dl,g,-1)):
            if d<=0 or not r:continue
            x=min(r,F(d,self.c))if self.c else r
            A.append((x*d-F(self.c,2)*x*x,g+sign*x))
        q,a=max(A);z=ln2_ticks(bits)[0]
        if z<=0:raise Refused('positive directed ln2')
        return ceil(q*S/z),a


class RoleSource:
    """Root owner supplies only complete RLI1 and actual observed
    byte+STOP extents bound to SAME initial JML/source. No old-law replay.
    Compact additive contrast/curvature moments reusable across causal
    grouping operations. Raw bytes never needed by this adapter.
    """
    def __init__(self,base,rli,field_lengths,bits,L,W,source_token,old_token,*,trusted=False):
        if trusted is not True or source_token is None or old_token is None:raise ValueError('actual source/old/ledger identity receipt')
        self.base=bytes(base);_,r,_=read_jml(self.base);self.g=F(*r);self.rli=memoryview(rli);self.lengths=tuple(field_lengths);self.bits=bits;self.S=1<<bits;self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.N=sum(n+1 for n in self.lengths);self.A=Arena(L)
        if any(type(n)is not int or n<0 for n in self.lengths)or not 0<self.g<1 or bytes(self.rli[:4])!=b'RLI1'or len(self.rli)!=12+32*self.N or unpack_from('<Q',self.rli,4)[0]!=self.N:raise ValueError('actual complete chronological RLI1 byte+STOP extent')
        self.k,self.tag_certified=choose_threshold(self.rli,self.N,L,W);self.tags=bytearray();self.stop=bytearray();self.D=array('q')
        try:
            self.A.add(5*self.N);i=0
            for n in self.lengths:
                for j in range(n+1):
                    a,b=_pair(self.rli,i,L);self.W.charge(1,kind='actual additive role contrast and curvature');l,h,c=contrast(a,b,self.g);z=(floor(l*self.S),ceil(h*self.S),floor(c*self.S))
                    if isinstance(self.D,array)and any(not -(1<<63)<=x<1<<63 for x in z):self.A.add(len(self.D));self.D=list(self.D);self.A.drop(len(self.D))
                    self.D.extend(z);t=tag(a,b,self.k)if self.tag_certified else None
                    if self.tag_certified and t is None:raise AssertionError('actual complete comparator certificate')
                    self.tags.append(1 if t is None else t);self.stop.append(int(j==n));i+=1
        except BaseException:self.close();raise
    def close(self):self.D=[];self.tags.clear();self.stop.clear();self.A.close();self.rli=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def groups(self,M):
        if M.uses_tag and(not self.tag_certified or M.k!=self.k):raise ValueError('actual same source-certified causal evidence observation')
        s=M.initial;p=0
        for t,z in zip(self.tags,self.stop):
            yield M.context(s,p);s=M.advance(s,t,z)
            if z:p=1-p
    def moments(self,M):
        D={}
        for i,k in enumerate(self.groups(M)):
            self.W.charge(1,kind='actual causal group operation moment');r=D.setdefault(k,Moments());r.add(*self.D[3*i:3*i+3])
        return D
    def screen(self,M):
        D=self.moments(M);U={k:(r.n,*r.upper(self.g,self.bits))for k,r in D.items()}
        return dict(machine=M,events=self.N,groups=len(D),upper=sum(h for n,h,a in U.values()),rows=U,tag_certified=self.tag_certified,threshold=self.k)
    def initial_machines(self):
        A=[Machine.constant(),Machine.constant(True)]
        if self.tag_certified:
            A.extend(Machine.previous(self.k,r,p)for r in(False,True)for p in(False,True))
        return tuple(A)
    def expert_source(self,rates):
        R=tuple(map(F,rates))
        if not R or R[0]!=self.g or len(set(R))!=len(R)or any(not 0<=a<1 for a in R):raise ValueError('actual strict positive PPM reserve expert rate bank')
        S=Source(len(R),self.bits,self.L,self.W,self.source_token,self.old_token,self.N)
        try:
            for i in range(self.N):
                a,b=_pair(self.rli,i,self.L)
                Q=[(F(1),F(1))]
                for x in R[1:]:
                    z=[(1-x+x*t)/(1-self.g+self.g*t)for t in(a,b)];Q.append((min(z),max(z)))
                S.add(Q,owner_certified=True)
            return S.seal()
        except BaseException:S.close();raise


def quantized_rates(g,results):
    """Exact finite physical proposals from continuous moment argmax
    only, not all-rate optimizer. For target alpha, ceil(D alpha),
    ceil(D(1-alpha)) with strict reserve≥1 loses ≤3N/D bits;
    D>3N/8 achieves <one physical byte on that group's occurrences.
    Include actual ULEB plateau resolutions before maximum D.
    """
    A={F(g)}
    for r in results:
        for n,U,a in r['rows'].values():
            if U<=0 or a==g:continue
            D=1+3*n//8;V={D};z=127
            while z<D:V.add(z);z=128*(z+1)-1
            for d in V:
                x=ceil(d*a);y=max(1,ceil(d*(1-a)));A.add(F(x,x+y))
    return (F(g),*sorted(A-{F(g)}))


@dataclass(frozen=True)
class Model:
    """ECP1 actual initial portable proper context/expert model.
    Persistent per-group latent expert integrated online; evaluated
    strongest JML1 component unchanged. Actual all rates <1 preserve
    the old geometric STOP floor independently of group posterior.
    """
    base:bytes
    machine:Machine
    rates:tuple
    tickets:tuple
    def __post_init__(self):
        from jmr_online import PPMConfig
        if type(self.base)is not bytes:raise ValueError('actual immutable strongest old checkpoint')
        p,r,_=read_jml(self.base);g=F(*r);A=tuple(map(F,self.rates));T=prior(self.tickets)
        if any(not b for a,b in PPMConfig.read(p).length):raise ValueError('actual positive PPM byte and STOP support')
        if not isinstance(self.machine,Machine)or not A or A[0]!=g or len(A)!=len(T)or len(set(A))!=len(A)or any(not 0<=a<1 for a in A):raise ValueError('actual strongest JML old plus strict-reserve experts')
        J=[0]+sorted((i for i in range(1,len(A))if T[i]),key=lambda i:A[i])
        object.__setattr__(self,'rates',tuple(A[i]for i in J));object.__setattr__(self,'tickets',prior(T[i]for i in J))
        if len(J)==1:object.__setattr__(self,'machine',Machine.constant())
    def wire(self):
        if len(self.rates)==1:return self.base
        z=b'ECP1'+blob(self.base)+blob(self.machine.wire())+u(len(self.rates)-1)+b''.join(u(a.numerator)+u(a.denominator)for a in self.rates[1:])
        t=bytes((0,))if all(x==1 for x in self.tickets)else b'\1'+b''.join(map(u,self.tickets))
        return z+t
    @classmethod
    def read(cls,w):
        if w.startswith(b'JML1'):
            _,r,_=read_jml(w);return cls(bytes(w),Machine.constant(),(F(*r),),(1,))
        R=Code(w)
        if R.raw(4)!=b'ECP1':raise ValueError('actual causal persistent evidence checkpoint')
        base=R.blob();_,r,_=read_jml(base);m=Machine.read(R.blob());A=(F(*r),)+tuple(F(R.uint(),R.uint())for _ in range(R.uint()));k=R.raw(1)[0]
        if k not in(0,1):raise ValueError('actual shared expert prior ticket layout')
        T=(1,)*len(A)if not k else tuple(R.uint()for _ in A);M=cls(base,m,A,T);finish(R,M.wire());return M
    def reader(self,L,**kwargs):return EvidenceReader(self,L,**kwargs)
    def control(self,*,phase=False):return Model(self.base,Machine.constant(phase),self.rates,self.tickets)


class EvidenceReader:
    """Exact rational reference; may honestly refuse on posterior
    limb/packet limits. Scaled directed aggregate source evaluation
    does not require materializing these enormous exact rationals.
    A finite rounded posterior is a DIFFERENT explicit continuation
    model; use the pointwise continuation certificate below.
    """
    def __init__(self,M,L,*,committed=None,ppm=None,fields=0,state=None,posteriors=None,external=0):
        from role_capture_local import LocalReader
        self.M=M;self.L=L;self.state=M.machine.initial if state is None else state;self.valid=True;self.external=external
        if type(self.state)is not int or not 0<=self.state<len(M.machine.group)or type(external)is not int or external<0:raise ValueError('actual finite causal state')
        self.prior=tuple(F(t,sum(M.tickets))for t in M.tickets);self.P={}
        for k,p in (()if posteriors is None else posteriors):
            p=tuple(map(F,p))
            if type(k)is not int or not 0<=k<M.machine.groups*(2 if M.machine.phase else 1)or k in self.P or len(p)!=len(M.rates)or min(p)<0 or sum(p)!=1 or p[0]<=0:raise ValueError('actual normalized causal group posterior')
            self.P[k]=p
        self.base_external=len(M.wire())+external;self.R=LocalReader(M.base,L,committed=committed,ppm=ppm,fields=fields,external=self.base_external+self.named())
    def named(self):
        from jmr_online import qbytes
        return 16+sum(16+sum(16+qbytes(q)for q in p)for p in self.P.values())
    def current(self):
        if not self.valid:raise Refused('actual causal evidence fail-stop')
        k=self.M.machine.context(self.state,self.R.phase);p=self.P.get(k,self.prior);return k,p
    def _rate(self,p):
        L=self.L;a=F(0)
        for x,y in zip(p,self.M.rates):a=L.add(a,L.mul(x,y))
        if not 0<=a<1:raise AssertionError('actual strict positive base reserve for STOP')
        return a
    def probability(self,y):
        _,p=self.current();old=self.R.rate
        try:self.R.rate=self._rate(p);return self.R.probability(y)
        finally:self.R.rate=old
    def law(self):
        _,p=self.current();old=self.R.rate
        try:self.R.rate=self._rate(p);return self.R.law()
        finally:self.R.rate=old
    def observe(self,y):
        from jmr_online import STOP,qbytes
        k,p=self.current();L=self.L;R=self.R;old=R.rate;h=R.hazard();g=self.M.machine
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte/STOP')
        if not h<1 and y!=STOP:raise Refused('actual old positive byte reserve unresolved')
        try:
            # Both old expert component laws queried on SAME actual
            # prefix, then advance owner chronology exactly once.
            b=h if y==STOP else L.mul(1-h,R.R.old(y));q=R.R.probability(y)
            if not b>0:raise Refused('actual positive PPM base target')
            r=L.div(q,b);t=tag(r,r,g.k)if g.uses_tag else 1
            if t is None:raise AssertionError('exact causal comparison')
            A=[]
            for x,a in zip(p,self.M.rates):A.append(L.mul(x,L.add(1-a,L.mul(a,r))))
            z=F(0)
            for x in A:z=L.add(z,x)
            Q=tuple(L.div(x,z)for x in A);L.check(len(Q),sum(16+qbytes(x)for x in Q),'actual new causal expert posterior')
            a=self._rate(p);R.rate=a;w=R.observe(y)
            if w!=L.mul(b,z):raise ArithmeticError('actual proper context expert target law mismatch')
            self.P[k]=Q;self.state=g.advance(self.state,t,y==STOP)
            R.R.external=self.base_external+len(R.cp)+self.named();R.R.ready()
            return w
        except BaseException:self.valid=False;raise
        finally:R.rate=old
    def snapshot(self):
        if not self.valid or self.R.R.prefix:raise ValueError('actual complete observed field boundary only')
        return self.state,tuple(sorted(self.P.items()))
    def receipt(self):
        z=self.R.receipt();z.update(context_state=self.state,posterior_groups=len(self.P),posterior_named_bytes=self.named(),actual_initial_bytes=len(self.M.wire()),posterior_law='exact rational persistent expert group');return z


@dataclass(frozen=True)
class Candidate:
    M:Model
    cp:bytes
    raw:tuple
    paid:tuple
    upper:int
    groups:int
    tickets:tuple


def prior_offers(E):
    """Declared finite actual shared prior ticket proposals. Uniform
    is explicit deployed law, not a research uncertainty prior. One
    source-born hard winner count proposal and each single-expert
    death, all physical priors fully encoded. No all-prior optimum.
    """
    n=E.S.E;A={(1,)*n};C=[0]*n
    for r in E.D.values():
        v=r.logs();j=max(range(n),key=lambda i:(v[i][1]is not None,v[i][1]or 0,v[i][0]is not None,v[i][0]or 0,-i));C[j]+=1
    C[0]=max(1,C[0]);A.add(prior(C))
    for i in range(1,n):
        v=[1]*n;v[i]=0;A.add(prior(v))
    return tuple(sorted(A))


def fit_bank(P,M,rates,S,*,tickets=None,physical=None,required=0):
    """Fixed real context operation and independently evolved finite
    rate bank. All-prior concave tangent upper before actual finite
    ticket bank; every candidate decodes its FULL CP. Compare same
    rates/prior context-free control separately. No independent raw
    runtime verification implied by grouped source score.
    """
    if not S.sealed or S.source_token!=P.source_token or S.old_token!=P.old_token or S.n!=P.N or S.E!=len(rates):raise ValueError('actual same complete role and expert source')
    T=(1,)*len(rates)if tickets is None else prior(tickets);out=[];U=None
    with Epoch(S,P.groups(M),T,source_token=P.source_token,causal_certified=True)as E:
        U=E.prior_upper()[0]
        for t in (prior_offers(E)if tickets is None else (T,)):
            A=E.trial((),t,causal_certified=True);m=Model(P.base,M,tuple(rates),t);cp=m.wire();d=8*S.S*(len(cp)-len(P.base))
            if physical is not None and len(cp)>physical:continue
            if Model.read(cp)!=m:raise AssertionError('actual independent canonical CP decode')
            raw=A.raw;paid=tuple(x-d for x in raw);out.append(Candidate(m,cp,raw,paid,U,len(E.D),t))
    return tuple(sorted(out,key=lambda r:(-r.paid[0],len(r.cp),r.cp))),U


def decoded_score(P,S,rates,cp):
    """Fresh decoded operation/physical prior source contraction on
    actual complete bound expert tape. Strongest old ratio ledger
    reused; separate full runtime law replay remains owner authority.
    """
    M=Model.read(cp);J={a:i for i,a in enumerate(rates)}
    if M.base!=P.base or any(a not in J for a in M.rates):raise ValueError('actual same source expert bank')
    t=[0]*len(rates)
    for a,n in zip(M.rates,M.tickets):t[J[a]]=n
    with Epoch(S,P.groups(M.machine),t,source_token=P.source_token,causal_certified=True)as E:return E.raw


def posterior_compression(E,ticket_scale):
    """Directed ALL-FUTURE per-group continuation domination.
    From actual posterior box p_e<=h_e, t_e=ceil(D h_e), old
    reserve≥1. q_e=t_e/sum t>=D/sum t*p_e. Every future observed
    continuation under SAME causal grouping/expert providers has
    log loss increase at most Σ_g log2(sum(t_g)/D). New rounded
    prior at cutoff is explicit law, not equal Bayesian posterior.
    """
    if type(ticket_scale)is not int or ticket_scale<1:raise ValueError('actual positive finite posterior ticket scale')
    from prequential_group_evidence import Exp2
    D=ticket_scale;T=E.T;X=Exp2(E.S.bits,T,E.L);A=[];regret=0
    for k,r in E.D.items():
        Z=X.scaled(r.logs());lo=sum(t*a for t,(a,b)in zip(T,Z));hi=sum(t*b for t,(a,b)in zip(T,Z))
        # If common upper exponent destroys lower normalization,
        # p_e<=1 universal fallback (safe but possibly wide).
        p=[min(F(1),F(t*b,lo))if lo else F(1)if t else F(0)for t,(a,b)in zip(T,Z)]
        t=[ceil(D*x)for x in p];t[0]=max(1,t[0]);z=sum(t);A.append((k,prior(t)));regret+=ticks(F(z,D),E.S.bits)[1]
    return tuple(sorted(A)),regret


@dataclass(frozen=True)
class FixedModel:
    """Matched direct group-rate law, same actual causal state and
    proper rate bank, no posterior updates. Physical fixed group
    assignment is paid; all-history old-only exact collapse.
    """
    base:bytes
    machine:Machine
    rates:tuple
    assignment:tuple
    def __post_init__(self):
        from jmr_online import PPMConfig
        if type(self.base)is not bytes:raise ValueError('actual immutable strongest old checkpoint')
        p,r,_=read_jml(self.base);g=F(*r);A=tuple(map(F,self.rates));V=tuple(self.assignment)
        if any(not b for a,b in PPMConfig.read(p).length):raise ValueError('actual positive PPM byte and STOP support')
        G=self.machine.groups*(2 if self.machine.phase else 1)
        if not A or A[0]!=g or len(set(A))!=len(A)or any(not 0<=a<1 for a in A)or len(V)!=G or any(type(j)is not int or not 0<=j<len(A)for j in V):raise ValueError('actual proper fixed group rate operation')
        J=[0]+sorted(set(V)-{0},key=A.__getitem__);I={j:i for i,j in enumerate(J)}
        object.__setattr__(self,'rates',tuple(A[j]for j in J));object.__setattr__(self,'assignment',tuple(I[j]for j in V))
        if len(J)==1:object.__setattr__(self,'machine',Machine.constant());object.__setattr__(self,'assignment',(0,))
    def wire(self):
        if len(self.rates)==1:return self.base
        A=self.assignment;z=b'ECF1'+blob(self.base)+blob(self.machine.wire())+u(len(self.rates)-1)+b''.join(u(a.numerator)+u(a.denominator)for a in self.rates[1:])
        V=[b'\0'+b''.join(map(u,A))]
        for d in set(A)|{0}:
            B=tuple((i,j)for i,j in enumerate(A)if j!=d)
            V.append(b'\1'+u(d)+u(len(B))+b''.join(u(i)+u(j)for i,j in B))
        V=[z+min(V,key=lambda w:(len(w),w))]
        if self.machine==Machine.boundary():
            g=self.rates[0];a,b=(self.rates[j]for j in self.assignment);w=b'ECB1'+blob(self.base)
            r=lambda x:u(x.numerator)+u(x.denominator)
            V.append(w+(b'\0'+r(b)if a==g else b'\1'+r(a)+r(b)))
        return min(V,key=lambda w:(len(w),w))
    @classmethod
    def read(cls,w):
        if w.startswith(b'JML1'):
            _,r,_=read_jml(w);return cls(bytes(w),Machine.constant(),(F(*r),),(0,))
        if w.startswith(b'ECB1'):
            R=Code(w);R.raw(4);base=R.blob();_,z,_=read_jml(base);g=F(*z);k=R.raw(1)[0]
            if k not in(0,1):raise ValueError('actual fixed boundary gate layout')
            a=F(R.uint(),R.uint())if k else g;b=F(R.uint(),R.uint());A=(g,*sorted({a,b}-{g}));M=cls(base,Machine.boundary(),A,(A.index(a),A.index(b)));finish(R,M.wire());return M
        R=Code(w)
        if R.raw(4)!=b'ECF1':raise ValueError('actual fixed evidence context checkpoint')
        b=R.blob();_,r,_=read_jml(b);m=Machine.read(R.blob());A=(F(*r),)+tuple(F(R.uint(),R.uint())for _ in range(R.uint()));k=R.raw(1)[0];G=m.groups*(2 if m.phase else 1)
        if k==0:V=tuple(R.uint()for _ in range(G))
        elif k==1:
            d=R.uint();V=[d]*G;B=tuple((R.uint(),R.uint())for _ in range(R.uint()))
            if len({i for i,j in B})!=len(B)or any(i>=G for i,j in B):raise ValueError('actual unique fixed group override')
            for i,j in B:V[i]=j
        else:raise ValueError('actual fixed group assignment layout')
        M=cls(b,m,A,tuple(V));finish(R,M.wire());return M
    def reader(self,L,**kwargs):return FixedReader(self,L,**kwargs)


class FixedReader:
    """Independent same context readout proper fixed rate control."""
    def __init__(self,M,L,*,committed=None,ppm=None,fields=0,state=None,external=0):
        from role_capture_local import LocalReader
        self.M=M;self.L=L;self.state=M.machine.initial if state is None else state;self.valid=True
        if type(self.state)is not int or not 0<=self.state<len(M.machine.group):raise ValueError('actual fixed evidence state')
        self.R=LocalReader(M.base,L,committed=committed,ppm=ppm,fields=fields,external=external+len(M.wire())+16)
    def rate(self):
        if not self.valid:raise Refused('actual fixed causal evidence fail-stop')
        return self.M.rates[self.M.assignment[self.M.machine.context(self.state,self.R.phase)]]
    def law(self):
        a=self.rate();b=self.R.rate
        try:self.R.rate=a;return self.R.law()
        finally:self.R.rate=b
    def probability(self,y):
        a=self.rate();b=self.R.rate
        try:self.R.rate=a;return self.R.probability(y)
        finally:self.R.rate=b
    def observe(self,y):
        from jmr_online import STOP
        a=self.rate();R=self.R;L=self.L;g=self.M.machine;b=R.rate
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual byte/STOP')
        try:
            t=1
            if g.uses_tag:
                h=R.hazard();p=h if y==STOP else L.mul(1-h,R.R.old(y));q=R.R.probability(y)
                if p<=0:raise Refused('actual positive reference target for causal evidence')
                x=L.div(q,p);t=tag(x,x,g.k)
            R.rate=a;w=R.observe(y);self.state=g.advance(self.state,t,y==STOP);return w
        except BaseException:self.valid=False;raise
        finally:R.rate=b
    def snapshot(self):
        if not self.valid or self.R.R.prefix:raise ValueError('actual complete field boundary')
        return self.state
    def receipt(self):
        q=self.R.receipt();q.update(actual_initial_bytes=len(self.M.wire()),context_state=self.state,posterior_law='none; fixed paid group rate');return q


def fixed_from_epoch(P,M,rates,E,*,physical=None,records=None):
    """Actual finite shared rate assignment and physical code. Safe
    all-rate upper is RoleSource.screen (continuous), not this finite
    rate bank. Exact branch paid upper skips only branches unable to
    beat witnessed lower; resource refusal keeps earlier offers.
    """
    G=M.groups*(2 if M.phase else 1);A=[(g,E.D[g].logs())for g in sorted(E.D)];N=len(rates);Q=[max(h for l,h in z if h is not None)for g,z in A];U=[0]*(len(A)+1)
    for i in reversed(range(len(A))):U[i]=Q[i]+U[i+1]
    best=None;visits=0;reason=None;D=[0]*G;S=E.S.S;out=[]
    def go(i,l,h):
        nonlocal best,visits
        visits+=1;P.W.charge(1,kind='actual fixed group-rate assignment and full CP')
        if records is not None and visits>records:raise Refused('actual finite fixed group rate assignments')
        if best is not None and h+U[i]<=best.paid[0]:return # fee>=0 for ECF1
        if i==len(A):
            c=FixedModel(P.base,M,tuple(rates),tuple(D));cp=c.wire();fee=8*S*(len(cp)-len(P.base))
            if physical is not None and len(cp)>physical:return
            if FixedModel.read(cp)!=c:raise AssertionError('actual independent fixed-rate CP decode')
            r=Candidate(c,cp,(l,h),(l-fee,h-fee),sum(Q),len(A),())
            out.append(r)
            if best is None or r.paid[0]>best.paid[0]:best=r
            return
        g,z=A[i]
        for j,(a,b)in sorted(enumerate(z),key=lambda x:-(x[1][0]if x[1][0]is not None else -(1<<200))):
            if a is None:continue # no finite lower witness; no global exclusion
            D[g]=j;go(i+1,l+a,h+b)
        D[g]=0
    try:go(0,0,0)
    except REFUSALS as e:reason=str(e)
    return tuple(sorted(out,key=lambda r:(-r.paid[0],len(r.cp),r.cp))),dict(visits=visits,reason=reason,finite_bank_upper=sum(Q))


def decoded_fixed_score(P,S,rates,cp):
    M=FixedModel.read(cp);J={a:i for i,a in enumerate(rates)}
    if M.base!=P.base or any(a not in J for a in M.rates):raise ValueError('actual same fixed rate source bank')
    T=(1,)*len(rates)
    with Epoch(S,P.groups(M.machine),T,source_token=P.source_token,causal_certified=True)as E:
        q=[r.logs()[J[M.rates[M.assignment[g]]]]for g,r in E.D.items()]
        if any(a is None or b is None for a,b in q):raise Refused('actual positive fixed group source evidence')
        return tuple(sum(a[j]for a in q)for j in (0,1))
