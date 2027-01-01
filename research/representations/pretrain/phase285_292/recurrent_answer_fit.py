"""Exact source-only recurrent answer operation/readout learning.

Fixed accepted JQG2 input law. Actual complete ordered PGM trace
produces anonymous observer counts (no gold facts/answers in provider).
All-readout proper head upper on full exact signature vector, then
source-born linked readout refinement under actual physical code.
Actual positive reserve row learning, shared dictionary/default and
sparse source row death; independent decoded full answer replay sole
authority. No individual recurrent operation or readout menu absence
is a general exclusion.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import ceil
from types import MappingProxyType
from causal_native_package import u
from recurrent_answer_model import Model,Readout,sig_wire
from recurrent_answer_trace import TraceResult
from pst_exposure_upper import Stats,mixture_upper
from joint_key_head import Panel,Observation,REFUSALS
from joint_key_em import em_upper,sparse_offers
from latent_relation_head import NEUTRAL
from latent_relation_head_fit import primitive
from raw_typed_answer import AnswerRow
from weak_answer_witness import Replay,checked_interval
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused,ticks


@dataclass(frozen=True)
class Profile:
    reads:tuple
    sigs:tuple
    keys:tuple
    upper:int
    seeds:object # actual Jensen upper optimizer weights (proposal)


class AnswerChart:
    """Actual complete terminal observer count matrix and aligned
    strongest old raw answer interval. Full signature includes all
    actually observed exact count features, so its free proper head
    upper bounds ANY coarsening/readout over this declared matrix.
    """
    def __init__(self,R,answers,Y,By,bits,L,W,source_token,old_token,*,wire_model=None,fee_model=None,partition_pool=None):
        if not isinstance(R,TraceResult)or source_token is None or old_token is None or R.owner.T.source_token!=source_token or len(R.rows)!=len(R.owner.T.frames)or any(r.kind for r in R.reads):raise ValueError('actual complete same exact-count recurrent source')
        self.wire_model=(lambda M:M.wire())if wire_model is None else wire_model;self.fee_model=fee_model
        self.R=R;self.K=R.K;self.answers=tuple(answers);I={y:i for i,y in enumerate(self.answers)};self.Y=tuple(I[y]for y in Y);self.By=tuple(tuple(map(F,q))for q in By);self.bits=bits;self.S=1<<bits;self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.A=Arena(L);self.index={(r.pattern,r.bindings):i for i,r in enumerate(R.reads)};self.N=len(self.Y);self.cache={}
        if self.N!=len(R.rows)or len(self.By)!=self.N or len(self.index)!=len(R.reads)or any(len(q)!=2 or not 0<q[0]<=q[1]<=1 for q in self.By)or any(len(s)!=len(R.reads)for s in R.rows):raise ValueError('actual complete raw answer/count alignment')
        self.inv=tuple(ceil(F(self.S,p[0]))for p in self.By);self.A.add(self.N+len(self.index));self.raw_ceiling=sum(ticks(1/p[0],bits)[1]for p in self.By);self.partition_pool=partition_pool
        if partition_pool is not None:partition_pool.bind_chart(self)
    def close(self):self.cache.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def sigs(self,reads):
        R=tuple(reads)
        if any((r.pattern,r.bindings)not in self.index for r in R):raise ValueError('actual observed exact source count coordinate')
        return tuple(tuple(r.apply(s[self.index[r.pattern,r.bindings]])for r in R)for s in self.R.rows)
    def profile(self,reads,*,retain=False):
        R=tuple(reads);C=self.cache.get(R)
        if C is not None:return C
        A=Arena(self.L);D={};S=self.sigs(R);J=tuple(None if any(v is None for v in s)else sig_wire(s,R)for s in S);U=0;V={}
        try:
            A.add(self.N*(1+len(R)))
            if self.partition_pool is not None:
                U,V=self.partition_pool.selected(self,R,S,J)
                C=Profile(R,S,J,U,V)
                if retain:self.A.add(1+self.N*(1+len(R))+sum(2+len(k)+len(v)for k,v in V.items()));self.cache[R]=C
                return C
            for k,y,q in zip(J,self.Y,self.inv):
                if k is None:continue
                self.W.charge(1,kind='actual recurrent answer source moment')
                if k not in D:A.add(2+len(k));D[k]=Stats(self.S)
                if y not in D[k].D:A.add(2)
                D[k].add(y,1,q)
            for k,H in D.items():
                a,r,z=mixture_upper(H,self.bits);U+=a;v=[F(0)]*(len(self.answers)+1);v[0]=r
                for y,x in z:v[y+1]=x
                V[k]=tuple(v)
            C=Profile(R,S,J,min(U,self.raw_ceiling),MappingProxyType(V))
            if retain:self.A.add(1+self.N*(1+len(R))+sum(2+len(k)+len(v)for k,v in V.items()));self.cache[R]=C
            return C
        finally:A.close()
    def full_upper(self):
        # Grant free proper head EVEN on full-vector missing signatures;
        # any selected subset can omit a missing readout and activate.
        # This is a safe coarsening upper, not deployed missing law.
        if self.partition_pool is not None:return self.partition_pool.full(self.R).upper
        D={};H=Arena(self.L)
        try:
            for s,y,q in zip(self.R.rows,self.Y,self.inv):
                k=tuple(s);self.W.charge(1+len(k),kind='actual full observer-vector coarsening bound')
                if k not in D:H.add(2+len(k));D[k]=Stats(self.S)
                D[k].add(y,1,q)
            return min(self.raw_ceiling,sum(mixture_upper(A,self.bits)[0]for A in D.values()))
        finally:H.close()
    def perspective(self,P):
        one=(F(1),F(1));O=(Observation(one,one,b,y,0 if k is None else 1,()if k is None else ((k,1),),1)for k,y,b in zip(P.keys,self.Y,self.By))
        return Panel(O,self.answers,self.bits,self.L,self.W,self.source_token,self.old_token,expected_frames=self.N)
    def point_seeds(self,P,Q):
        # Actual Jensen upper optimizer proposes row; add positive
        # reserve and round all rows on one actual N-based scale, finer
        # than one total physical byte debt vs that proposal.
        D=1+3*self.N*(len(self.answers)+2)//16;N={D};n=127
        while n<D:N.add(n);n=128*(n+1)-1
        for n in sorted(N):
            R={}
            for k,w in P.seeds.items():
                T=[ceil(n*x)for x in w];T[0]=max(1,T[0]);s=sum(T);R[k]=tuple(F(x,s)for x in T)
            a=max((1-r[0]for r in R.values()),default=F(0))
            if a:yield Q.point(a,tuple((k,(a+r[0]-1,)+r[1:])for k,r in R.items()))
    def build(self,base,P,Q,point):
        a=point.rate;D={};I={k:s for k,s in zip(P.keys,P.sigs)if k is not None}
        for k in I:
            w=point.row(k,len(self.answers));v=(1-a+w[0],)+w[1:];D[I[k]]=primitive(v)
        # Actual full source row assignment unchanged; choose shortest
        # proper observed/global default and shared bank wire. Unknown
        # off-source fallback is that actual learned proper row.
        B={NEUTRAL,*D.values()};return min((self.wire_model(Model(base,self.K,P.reads,d,tuple(D.items()),self.R.prior_only))for d in B),key=lambda w:(len(w),w))
    def floor(self,base,reads):
        M=Model(base,self.K,reads,NEUTRAL,(),self.R.prior_only);n=len(self.wire_model(M))if self.fee_model is None else self.fee_model(M)
        if type(n)is not int or n<0:raise ValueError('actual certified mandatory full-code byte lower')
        return 8*(n-len(base))*self.S


@dataclass(frozen=True)
class FitResult:
    profile:object
    upper:int
    offers:tuple
    verified:object
    stats:dict
    reason:object=None


def fit_profile(C,P,base,*,required=0,physical=None,verify=None,seconds=None,refine=True):
    fee=C.floor(base,P.reads);U=P.upper-fee
    if U<=required:return FitResult(P,U,(),None,dict(route='exact grouped proper head Jensen upper'))
    Q=C.perspective(P);offers=[];stats={};reason=None;verified=None
    def build(p):return C.build(base,P,Q,p)
    try:
        initial=tuple(C.point_seeds(P,Q));D=list(initial)
        if refine:
            rates=[p.rate for p in initial if p.rate]
            if rates:
                E=em_upper(Q,max(rates),fee_floor=fee,required=required,seconds=seconds);U=min(U,E.gradient.upper-fee);stats=E.stats;D.extend(E.offers)
        if U>required:
            for p in dict.fromkeys(D):
                if not 0<p.rate<1:continue
                R,s=sparse_offers(Q,p,build,len(base),fee_floor=fee,physical=physical,seconds=seconds);offers.extend(R)
        offers.sort(key=lambda r:(-r.paid[0],len(r.cp),r.cp))
        if offers and verify is not None and offers[0].paid[0]>required:
            A=offers[0];R=verify(A.cp);S=C.S
            if not isinstance(R,Replay)or not R.complete or R.cp!=A.cp or R.source_token!=C.source_token or R.old_token!=C.old_token or R.bits!=C.bits or R.frames!=C.N:raise Refused('actual independent decoded recurrent answer source replay')
            a,b=checked_interval(R.raw);l,h=A.score['joint'];d=8*(len(A.cp)-len(base))*S
            if max(a,l)>min(b,h):raise ValueError('actual recurrent observer count vs decoded prediction mismatch')
            if a-d>required:verified=dict(cp=A.cp,paid=(max(a,l)-d,min(b,h)-d),score=(max(a,l),min(b,h)))
    except REFUSALS as e:reason=str(e)
    finally:Q.close()
    return FitResult(P,U,tuple(offers),verified,stats,reason)


def readout_chain(C,base,*,physical=None,required=0,include_boolean=True):
    """Actual linked readout proposal path; a single selected set per
    strict source partition refinement, not isolated head fits on all
    scalar thresholds. Exact full-vector upper retains synergy. Every
    selected feature is evaluated by complete observed count signature
    and actual mandatory full code. No all-subset optimum claim.
    """
    R=();P=C.profile(R);full=C.profile(C.R.reads);all_reads=[]
    for r in C.R.reads:
        X={s[C.index[r.pattern,r.bindings]]for s in C.R.rows}
        if len(X)<2:continue
        all_reads.append(r)
        if include_boolean and 0 in X and len(X)>2:all_reads.append(Readout(r.pattern,1,0,r.bindings))
    yield P
    while len(set(P.sigs))<len(set(full.sigs)):
        best=None;Q0=None
        for r in all_reads:
            if r in R:continue
            Q=C.profile(R+(r,));n=len(set(Q.sigs))
            if n<=len(set(P.sigs)):continue
            fee=C.floor(base,Q.reads)
            if physical is not None and len(base)+fee//(8*C.S)>physical:continue
            # Actual paid free-head priority; source coarsening U
            # can increase even when current paid witness negative.
            key=(Q.upper-fee,Q.upper-P.upper,-fee,n)
            if best is None or key>best:best=key;Q0=Q
        if Q0 is None:return
        P=Q0;R=P.reads;yield P


def fit_structure(trace,base,K,answers,Y,By,bits,source_token,old_token,*,required=0,physical=None,verify=None,seconds=None,refine=True,wire_model=None,fee_model=None,stop_verified=False,reads=None,partition_pool=None,result=None):
    """One actual recurrent operation bank; exact all-use count matrix,
    full-vector free proper head upper before linked output search.
    Strong append-only/prior-only controls use same routine on their
    actual declared state/observer law. No input changes.
    """
    reads=tuple(Readout(i)for i in range(len(K.program.patterns)))if reads is None else tuple(reads);R=trace.run(K,reads)if result is None else result
    if not isinstance(R,TraceResult)or R.owner is not trace or R.K!=K or R.reads!=reads:raise ValueError('actual complete existing exact count result identity')
    L=trace.L;W=trace.W;best=None;stats=Counter();reason=None;fullU=None
    with AnswerChart(R,answers,Y,By,bits,L,W,source_token,old_token,wire_model=wire_model,fee_model=fee_model,partition_pool=partition_pool)as C:
        # Any readout coarsening can be represented by a proper head on
        # full exact vector; only mandatory operation/code lower.
        fullU=C.full_upper()-C.floor(base,())
        if fullU<=required:return dict(upper=fullU,excluded=True,best=None,trace=R.stats,stats=dict(route='full exact observer-vector proper head upper'))
        try:
            for P in readout_chain(C,base,physical=physical,required=required):
                stats['linked_readouts']+=1
                A=fit_profile(C,P,base,required=required,physical=physical,verify=verify,seconds=seconds,refine=refine)
                stats['priced']+=len(A.offers)
                if A.offers and(best is None or A.offers[0].paid[0]>best.offers[0].paid[0]):best=A
                if stop_verified and A.verified is not None:break
        except REFUSALS as e:reason=str(e)
        return dict(upper=fullU,excluded=False,best=best,trace=R.stats,stats=dict(stats),reason=reason)


def trace_congruence_upper(T,answers,Y,By,bits,*,fee_floor=0,required=0,prior_only=False):
    """Universal complete ordered typed-alias trace congruence.
    Equal canonical event sequences (route, first-seen typed raw value
    IDs) imply every deterministic equivariant PGM operation bank over
    this SAME raw schema has identical graph and handle evolution up
    to opaque raw address renaming. All unbound or correspondingly
    bound observer/readout programs therefore give same proper head.
    Free row per trace class bounds ALL such PGM programs, before any
    actual operation or pattern menu. No raw lexical/value-dependent
    guard/extra observer or old-context input beyond declared schema.
    """
    if not T.sealed:raise ValueError('actual complete chronological source trace')
    A=tuple(answers);I={w:i for i,w in enumerate(A)};Y=tuple(Y);By=tuple(tuple(map(F,p))for p in By);S=1<<bits;D={};H=Arena(T.L);U=0;ceiling=0
    if len(Y)!=len(T.frames)or len(By)!=len(Y)or any(y not in I for y in Y)or any(len(p)!=2 or not 0<p[0]<=p[1]<=1 for p in By):raise ValueError('actual complete raw conditional answer source')
    try:
        for f,y,p in zip(T.frames,Y,By):
            E=f.events[:f.prior_n]if prior_only else f.events;J={};R=[u(len(E))]
            for e in E:
                T.W.charge(1+len(e.values),kind='actual ordered typed raw alias congruence');r=T.S.routes[e.route];R.append(u(e.route))
                for q,w in zip(r.ports,e.values):R.append(u(J.setdefault((q.namespace,w),len(J))))
            k=b''.join(R);H0=D.get(k)
            if H0 is None:H.add(2+len(k));H0=Stats(S);D[k]=H0
            a=I[y]
            if a not in H0.D:H.add(2)
            H0.add(a,1,ceil(F(S,p[0])));ceiling+=ticks(1/p[0],bits)[1]
        for H0 in D.values():u0,r,z=mixture_upper(H0,bits);U+=u0
        U=min(U,ceiling)
        return dict(upper=U,paid_upper=U-fee_floor,excluded=U-fee_floor<=required,frames=len(Y),trace_classes=len(D),mixed_classes=sum(len(H0.D)>1 for H0 in D.values()),largest_class=max((H0.n for H0 in D.values()),default=0),prior_only=prior_only,scope='all equivariant deterministic PGM/readout over fixed actual ordered typed raw event schema')
    finally:H.close()
