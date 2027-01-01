"""Actual CoverEngine typed effect replay + certified gate separation.

Structured writer/read/effect changes may alter future keys, values,
availability, control, and readout. All such dependencies must pass
actual ParameterAccess + StateAccess. Source EventPST projection
fixed (neutral cover); not valid if changing old projected trajectory.
Underlying complete proper state/observer is deterministic; hidden
marginal state must already be exact, never sampled.

Gate-free line profile only if actual entire dormant readout +
effect trace never reads ANY changed gate cells. If touched, use
generic PatchKernel full replay of actual decoded candidate CP.
No competing transaction grammar or model parser.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from itertools import chain
from dynamic_edit_compiler import ABSENT,Menu
from causal_transition_delta import Monoid
from causal_state_patch import State,StateAccess,PatchKernel,Bank,Run
from causal_segment_compiler import Grammar
from pst_causal_adapter import Bridge
from predictive_state_operations import ticks,Refused
from morphology_raw_prequential import ceil
from event_cursor_gate_v2 import Root,fit_gate

ENGINE=('cover','engine')
INIT=('cover','initial')
GATE=('bridge','gate')
LOG=Monoid((0,0),lambda a,b:(a[0]+b[0],a[1]+b[1]),lambda a:type(a)is tuple and len(a)==2 and all(type(x)is int for x in a)and a[0]<=a[1])

@dataclass(frozen=True)
class Start:pass
@dataclass(frozen=True)
class Use:
    prefix:object # actual causal Prefix before observed byte
    event:object # actual Event resolved AFTER observed byte
    base:object # actual immutable semantic proper Law (lazy cache allowed)
    old_target:F
    def __post_init__(self):
        p=F(self.old_target);object.__setattr__(self,'old_target',p)
        if not 0<p<=1:raise ValueError('actual old positive raw target')
        if self.event.byte<0 or self.event.byte>=256:raise ValueError('continuous observed byte')
        if self.base.prob(self.event.byte)!=p:raise ValueError('same actual projected law target')

def initial(A,param):
    """Candidate-dependent typed initialization is an actual START
    operation at external reset; no hidden fixed-state assumption."""
    Z=param(INIT)
    if Z is not ABSENT:
        for k,v in Z:
            if v is ABSENT:A.delete(k)
            else:A.set(k,v)

def kernel(bits):
    def step(use,A,param):
        if isinstance(use,Start):initial(A,param);return (0,0)
        E=param(ENGINE)
        if E is ABSENT:raise ValueError('actual decoded cover engine')
        q=E.prediction(A,param,use.prefix,use.base).prob(use.event.byte)
        if not 0<q<=1:raise ValueError('positive proper selected law')
        E.advance(A,param,use.event)
        return ticks(q/use.old_target,bits)
    return PatchKernel(step,LOG)

@dataclass(frozen=True)
class MixtureProfile:
    """General proper fixed optional native law q, base p. Group exact
    q/p (not only point cursor match/mismatch). Unavailable ratio1
    omitted from active factors: exact raw score independent of gate."""
    rows:tuple
    def __post_init__(self):
        D=Counter()
        for r,n in self.rows:
            r=F(r)
            if r<0 or type(n)is not int or n<1:raise ValueError('actual proper ratio/count')
            if r!=1:D[r]+=n
        object.__setattr__(self,'rows',tuple(sorted(D.items())))
    @property
    def key(self):return self.rows
    @property
    def active(self):return sum(n for r,n in self.rows)
    def value(self,alpha,bits,work=None):
        t=F(alpha)
        if not 0<=t<1:raise ValueError('positive reserve')
        lo=hi=0
        for r,n in self.rows:
            if work is not None:work.charge(1,kind='cover_general_mixture_score')
            a,b=ticks(1+t*(r-1),bits);lo+=n*a;hi+=n*b
        return lo,hi
    def ceiling(self,bits,work=None):
        u=0
        for r,n in self.rows:
            if r<=1:continue
            if work is not None:work.charge(1,kind='cover_general_mixture_ceiling')
            u+=n*ticks(r,bits)[1]
        return u
    def derivative(self,alpha,bits,work):
        t=F(alpha);S=1<<bits;lo=hi=0;A=[]
        if not 0<=t<=1:raise ValueError('actual simplex derivative')
        for r,n in self.rows:
            work.charge(1,kind='cover_general_mixture_derivative');z=1+t*(r-1)
            if not z:return -1 # zero native target at alpha1
            x=n*(r-1)/z;v=x*S;lo+=v.numerator//v.denominator;hi+=ceil(v.numerator,v.denominator);A.append(x)
        if lo>0:return 1
        if hi<0:return -1
        if lo==hi==0:return 0
        work.charge(len(A),kind='cover_general_exact_sign');x=sum(A,F(0));return(x>0)-(x<0)
    def box_upper(self,l,h,bits,work=None):
        z=0
        for r,n in self.rows:
            if work is not None:work.charge(1,kind='cover_general_continuous_upper')
            a=h if r>=1 else l;q=1+a*(r-1)
            if not q:raise ValueError('zero ratio in upper bracket')
            z+=n*ticks(q,bits)[1]
        return z

class GeneralRoot(Root):
    def __init__(self,P,bits,work):
        self.P=P;self.bits=bits;self.W=work
        if P.derivative(F(0),bits,work)<=0:self.lo=self.hi=F(0);return
        if P.derivative(F(1),bits,work)>=0:self.lo=self.hi=F(1);return
        z=sum(n for r,n in P.rows if not r);n=sum(n for r,n in P.rows if r>1)
        self.lo=F(0);self.hi=F(n,n+z)if z else F(1)
        if P.derivative(self.hi,bits,work)==0:self.lo=self.hi;return
        # Strict negative derivative at1 and no zero implies actual
        # finite root <1; ensure finite odds bracket before inherited
        # nearest rational search.
        while self.hi==1:self.step()

class Touched(RuntimeError):pass
@dataclass(frozen=True)
class Structure:
    profile:MixtureProfile|None
    reads:tuple|None
    status:str
    work:int
    def holds(self,new):
        return self.reads is not None and all(new.get(k,ABSENT)==v for k,v in self.reads)

def line_profile(docs,params,work,gate_cells=(GATE,),read_records=None):
    """Exact structural cylinder on complete neutral deterministic
    trajectory. Guard every actual gate cell access, including lazy
    Law.prob and nested operation reads. Any touch => no factorization;
    actual full replay. Unread structural fields can be repriced only
    among valid actual decoded programs, not assert all completions valid.
    """
    C=frozenset(gate_cells);R={};H=Counter();start=work.n
    def read(k):
        nonlocal R
        work.charge(1,kind='cover_dormant_actual_read')
        if k in C:raise Touched(k)
        v=params.get(k,ABSENT)
        if R is not None:
            hash(k);hash(v)
            if k in R and R[k]!=v:raise ValueError('immutable parameter view')
            if k not in R and read_records is not None and len(R)>=read_records:R=None
            else:R[k]=v
        return v
    try:
        for D in docs:
            s=State();A=StateAccess(s,work,False);initial(A,read);s=A.finish()
            for use in D:
                work.charge(1,kind='cover_dormant_actual_event')
                E=read(ENGINE);A=StateAccess(s,work,False)
                Q=E.native_offer(A,read,use.prefix,use.base)
                if Q is not None:
                    q=F(Q.prob(use.event.byte))
                    if not 0<=q<=1:raise ValueError('actual proper native target')
                    r=q/use.old_target
                    if r!=1:H[r]+=1
                E.advance(A,read,use.event);s=A.finish()
    except Touched:return Structure(None,None,'gate-dependent actual trace; full replay required',work.n-start)
    return Structure(MixtureProfile(tuple(H.items())),None if R is None else tuple(R.items()),'exact gate-independent all-use structure',work.n-start)

def fit_general_gate(S,old_cp,fixed_bytes,encode_gate,bits,work,incumbent=0,cp_cap=None):
    if S.profile is None:raise ValueError('actual gate-neutral structure certificate required')
    return fit_gate(S.profile,old_cp,fixed_bytes,encode_gate,bits,work,incumbent,cp_cap,root_factory=GeneralRoot)

@dataclass(frozen=True)
class CandidateScore:
    cp:bytes
    raw:tuple
    fee:int
    paid:tuple
    route:str
    steps:int
    skipped:int

def score_menu(docs,actual_cps,decode_params,old_cp,bits,work,route='direct',cache_records=0,external_records=0,quoted_costs=None,quoted_memory=None):
    """Actual finite typed candidate CPs, arbitrary coupled writer/
    reader/effect edits. decode_params MUST validate actual canonical
    proper portable code and same old EventPST projection. Returns
    exact directed all-use source score per decoded candidate;
    final portable replay authority separate. No competing parser.
    """
    docs=tuple(docs) # reusable per-doc lazy sequences, not raw events
    K=kernel(bits)
    if route=='direct':
        # Strong streamed full replay: no explicit candidate bank,
        # source grammar, complete event tuple or optional cache.
        for cp in actual_cps:
            if type(cp)is not bytes:raise ValueError('physical candidate bytes')
            A=dict(decode_params(cp));B=Bridge(work,external_records+len(A)+len(cp));l=h=0;n=0
            for D in docs:
                s=State()
                for use in chain((Start(),),D):
                    z=K.run(s,use,lambda k:A.get(k,ABSENT),B,False);s=z.end;l+=z.weight[0];h+=z.weight[1];n+=1
            fee=8*(1<<bits)*(len(cp)-len(old_cp))
            yield CandidateScore(cp,(l,h),fee,(l-fee,h-fee),'streamed actual full replay',n,0)
        return
    C=tuple(actual_cps)
    if not C:return
    if any(type(cp)is not bytes for cp in C):raise ValueError('physical candidate bytes')
    P=tuple(dict(decode_params(cp))for cp in C);base=P[0]
    E=[]
    for A in P:
        z={k:A.get(k,ABSENT)for k in set(base)|set(A)if base.get(k,ABSENT)!=A.get(k,ABSENT)};E.append(z)
    M=Menu(base,E);B=Bridge(work,external_records+sum(len(A)for A in P)+sum(len(cp)for cp in C))
    G=Grammar.from_docs((chain((Start(),),D)for D in docs),B,external_records=M.records)
    R=Run(Bank(G,K,cache_records),M,(State(),)*len(G.roots),B)
    for i,cp in enumerate(C):
        z=R.score(i,route,quoted_costs,quoted_memory);l,h=z.weight;fee=8*(1<<bits)*(len(cp)-len(old_cp))
        yield CandidateScore(cp,(l,h),fee,(l-fee,h-fee),z.route,z.steps,z.skipped)

