"""Exact all-use incremental causal transition/likelihood scoring.

A pure step(s,event,accessor)->(s',weight) may change *arbitrary* state
shape, addresses, branch, availability and normalization under tied
parameter edits. All semantic parameter reads (including absent cells
and structural versions) go through accessor(cell); actual named body
work can be charged with accessor.charge(n). State/event equality must
be semantic equality; optional canonical() is a caller-proved common
congruence over the whole offered domain, not an approximate embedding.

Source events are immutable actual public inputs. Include start/terminal
censor effects as explicit events if parameter dependent. Independent
external documents have fixed initial state. Actual observed conditional
or complete-law factor enters an exact associative weight monoid. No
gold latent path score or Markov-state independence claim.

Old source replay captures actual guard sets, coarsens contiguous
blocks on optional record-cap pressure, or retains no accelerator at
all. At exact coalescence, skip consecutive blocks whose old guards
contain no changed cell. Divergence is replayed, including new support.
No per-position state table demanded if it does not fit. Sparse
inversion and range products optional; named work/retention separate
from Python/native state payload/limbs/wall/RSS.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType
from collections import defaultdict
from bisect import bisect_left
from dynamic_edit_compiler import ABSENT, Menu
from reward_transducer_search import Meter, Refuse

@dataclass(frozen=True)
class Monoid:
    unit:object=F(1)
    combine:object=lambda a,b:F(a)*F(b)
    check:object=lambda x:(type(x)is int or isinstance(x,F)) and F(x)>=0
    # For exact probability factors use check=lambda x:0<=F(x)<=1.
    # Caller-supplied exact noncommutative associative monoid allowed.
    def mul(self,a,b,meter):
        meter.charge();x=self.combine(a,b);hash(x);return x

class Access:
    def __init__(self,get,meter,capture=True,read_cap=None):
        self.get=get;self.meter=meter;self.reads={} if capture else None;self.cap=read_cap
    def __call__(self,k):
        self.meter.charge();v=self.get(k)
        if self.reads is not None:
            hash(k);hash(v)
            if k in self.reads and self.reads[k]!=v:raise ValueError('immutable parameter read')
            if k not in self.reads and self.cap is not None and len(self.reads)>=self.cap:
                self.reads=None # exact execution still, no partial guard certificate
            else:self.reads[k]=v
        return v
    def charge(self,n=1):self.meter.charge(n)

class Kernel:
    """One shared synchronous causal ABI for direct, coalescent, segment.
    get(cell) may return ABSENT; it is observable identity in the model.
    Canonicalization must preserve step weights, actual state transition
    behavior at all future uses/parameters and reported state semantics.
    """
    def __init__(self,step,monoid=Monoid(),canonical=None,source_token=None):
        self.step=step;self.M=monoid;self.canon=canonical or (lambda x:x);self.source_token=source_token
    def initial(self,s):v=self.canon(s);hash(v);return v
    def run(self,s,event,get,meter,capture=False,read_cap=None):
        start=meter.work;meter.charge();a=Access(get,meter,capture,read_cap)
        z,w=self.step(s,event,a);z=self.canon(z);hash(z);hash(w)
        if not self.M.check(w):raise ValueError('actual nonnegative law factor')
        return z,w,None if a.reads is None else tuple(a.reads.items()),meter.work-start

@dataclass(frozen=True)
class Block:
    a:int
    b:int
    start:object
    end:object
    weight:object
    reads:frozenset
    work:int # actual old named step+per-event product charges
    @property
    def records(self):return 6+len(self.reads)

def join(A,B,M,meter):
    if A.b!=B.a or A.end!=B.start:raise ValueError('adjacent actual old blocks')
    meter.charge(len(A.reads)+len(B.reads));R=A.reads|B.reads
    w=M.mul(A.weight,B.weight,meter)
    return Block(A.a,B.b,A.start,B.end,w,R,A.work+B.work)

class ProductTree:
    """Static ordered old block products, exact range, no inverse needed."""
    def __init__(self,V,M,meter,records=0):
        self.M=M;self.n=len(V);self.s=1<<(max(1,self.n)-1).bit_length()
        meter.charge(0,records+2*self.s);self.T=[M.unit]*(2*self.s)
        self.T[self.s:self.s+self.n]=V
        for i in range(self.s-1,0,-1):self.T[i]=M.mul(self.T[2*i],self.T[2*i+1],meter)
    def range(self,a,b,meter):
        if not 0<=a<=b<=self.n:raise ValueError('product range')
        a+=self.s;b+=self.s;L=R=self.M.unit
        while a<b:
            meter.charge()
            if a&1:L=self.M.mul(L,self.T[a],meter);a+=1
            if b&1:b-=1;R=self.M.mul(self.T[b],R,meter)
            a//=2;b//=2
        return self.M.mul(L,R,meter)

@dataclass(frozen=True)
class Score:
    weight:object
    finals:tuple
    steps:int
    skipped:int
    saved_old_work:int
    route:str
    work:int
    details:dict

class Ledger:
    """Build during required incumbent score, not a second source pass.
    docs immutable tuple of tuples (public event IDs/values). Caller
    owns actual source binding and full state/code dependency contract.
    cap counts optional named blocks/guard refs (not whole process).
    """
    def __init__(self,K,docs,initial,old,meter,cache_records=None):
        self.K=K;self.docs=tuple(tuple(d) for d in docs);self.initial=tuple(K.initial(s)for s in initial)
        if len(self.docs)!=len(self.initial):raise ValueError('external source resets')
        self.old=MappingProxyType(dict(old));self.blocks=[[]for d in self.docs];self.index=None
        self.cap=min(meter.records,cache_records if cache_records is not None else meter.records)
        if self.cap<0:raise ValueError('named optional retention')
        self.records=0;self.retaining=bool(self.cap);self.coarsens=0;self.dropped=False;self.index_records=0
        self.old_work=0;self.n=sum(map(len,self.docs));self.setup_start=meter.work;M=K.M;total=M.unit;final=[]
        get=lambda k:self.old.get(k,ABSENT)
        # Coarsen whenever actual retained names exceed cap; later blocks
        # need not have equal width. All boundaries still causal.
        def pressure():
            while self.records>self.cap:
                changed=False
                for j,V in enumerate(self.blocks):
                    if len(V)<=1:continue
                    changed=True;R=[]
                    for i in range(0,len(V)-1,2):R.append(join(V[i],V[i+1],M,meter))
                    if len(V)&1:R.append(V[-1])
                    self.blocks[j]=R
                self.records=sum(B.records for V in self.blocks for B in V)
                if changed:self.coarsens+=1
                else:self.retaining=False;self.dropped=True;self.blocks=[[]for d in self.docs];self.records=0;break
        for d,events in enumerate(self.docs):
            s=self.initial[d]
            for i,e in enumerate(events):
                z,w,R,c=K.run(s,e,get,meter,self.retaining,self.cap if self.retaining else None)
                total=M.mul(total,w,meter);self.old_work+=c+1
                if self.retaining:
                    if R is None:
                        self.retaining=False;self.dropped=True;self.blocks=[[]for d0 in self.docs];self.records=0
                    else:
                        B=Block(i,i+1,s,z,w,frozenset(k for k,v in R),c+1)
                        self.blocks[d].append(B);self.records+=B.records;pressure()
                        meter.charge(0,self.records)
                s=z
            final.append(s)
        self.old_score=total;self.old_finals=tuple(final);self.setup_work=meter.work-self.setup_start
        self.blocks=tuple(tuple(V)for V in self.blocks)
        self.block_count=sum(map(len,self.blocks));self.incidence=sum(len(B.reads)for V in self.blocks for B in V)
    def drop_index(self):
        self.index=None;self.index_records=0
    def drop_accelerator(self):
        self.drop_index();self.blocks=tuple(()for _ in self.docs);self.records=0;self.retaining=False;self.block_count=self.incidence=0;self.dropped=True
    def changed(self,edits):
        return frozenset(k for k,v in edits.items()if v!=self.old.get(k,ABSENT))
    def build_index(self,meter,cache_records=None):
        """All optional prep charged. Before allocation require actual
        block guard incidence+tree named envelope; refusal keeps scan.
        Ordinary caller chooses after source shape/remaining trials.
        """
        if not self.retaining:return False
        if self.index is not None:return True
        cap=min(self.cap,meter.records,cache_records if cache_records is not None else meter.records)
        # Postings distinct key count <= incidence; work prefix B+1.
        hi=sum(2*sum(len(B.reads)for B in V)+2*(1<<(max(1,len(V))-1).bit_length())+len(V)+1 for V in self.blocks)
        if self.records+hi>cap:return False
        I=[];used=0;start=meter.work
        for V in self.blocks:
            D=defaultdict(list);W=[0]
            for j,B in enumerate(V):
                meter.charge(len(B.reads)+1)
                for k in B.reads:D[k].append(j)
                W.append(W[-1]+B.work)
            D={k:tuple(v)for k,v in D.items()};r=len(D)+sum(map(len,D.values()))+len(W)
            T=ProductTree([B.weight for B in V],self.K.M,meter,self.records+used+r)
            used+=r+2*T.s;I.append((D,tuple(W),T));meter.charge(0,self.records+used)
        self.index=tuple(I);self.index_records=used;self.index_work=meter.work-start;return True
    def plan(self,edits,meter):
        """Conservative **named-work** comparison, not wall-time model.
        Indexed potential skips depend on exact first changed guard;
        divergent step cost cancels from comparison. Bound considers
        all later coalescences unfavorable. If index absent, no costly
        full scan just to guess benefit; optional caller use scan.
        """
        begin=meter.work;C=self.changed(edits);meter.charge(len(edits));n=self.n
        m=len(C)
        if m==0:return {'route':'unchanged','reason':'no actual cell changes','guaranteed_saved':self.old_work}
        if not self.retaining:return {'route':'direct','reason':'no retained exact guards'}
        B=self.block_count;scanover=3*B+min(m*B,self.incidence)
        if self.index is None:
            # A certified clean first block per doc gives guaranteed
            # savings; scan worst additional named checks per block.
            save=0;over=scanover
            for V in self.blocks:
                if V:
                    r=min(m,len(V[0].reads));meter.charge(r+1)
                    if C.isdisjoint(V[0].reads):save+=V[0].work
            planning=meter.work-begin
            return {'route':'scan'if save>=over+planning else'direct','guaranteed_saved':save,'extra_upper_named':over,'planning_named':planning,'blocks':B}
        save=0;over=0;allclean=True
        for V,(D,W,T) in zip(self.blocks,self.index):
            meter.charge(m);A=tuple(D[k] for k in C if k in D)
            first=min((x[0]for x in A),default=len(V));allclean&=first==len(V);save+=W[first]
            # At most B+1 seek/check/range invocations. bisect bound
            # len.bit_length(), range loop+products <=3 log2(s)+2.
            seek=sum(1+len(x).bit_length()for x in A)
            over+=(len(V)+1)*(4+seek+3*T.s.bit_length()+2)+m
        if allclean:return {'route':'unchanged','reason':'no old actual guard changed','guaranteed_saved':self.old_work}
        o=min(over,scanover);planning=meter.work-begin
        return {'route':('indexed'if over<=scanover else'scan')if save>=o+planning else'direct','guaranteed_saved':save,'extra_upper_named':o,'indexed_upper_named':over,'scan_upper_named':scanover,'planning_named':planning,'blocks':B}
    def score(self,edits,meter,route='auto',block_eval=None):
        begin=meter.work;E=MappingProxyType(dict(edits));C=self.changed(E);meter.charge(len(E));M=self.K.M
        plan=self.plan(E,meter)if route=='auto'else{};route=plan.get('route',route)
        if route not in ('direct','scan','indexed','unchanged'):raise ValueError('route')
        if route=='unchanged':
            # Never allow unverifiable explicit unchanged assertion.
            if not plan and C:
                if not self.retaining:raise ValueError('not certified unchanged')
                if self.index is not None:
                    for D,_,_ in self.index:
                        meter.charge(len(C))
                        if any(k in D for k in C):raise ValueError('not certified unchanged')
                else:
                    for V in self.blocks:
                        for B in V:
                            meter.charge(1+min(len(C),len(B.reads)))
                            if not C.isdisjoint(B.reads):raise ValueError('not certified unchanged')
            return Score(self.old_score,self.old_finals,0,self.n,self.old_work,route,meter.work-begin,plan)
        if not self.retaining:route='direct'
        if route=='indexed' and self.index is None:route='scan'
        w=M.unit;F0=[];steps=skip=saved=0;checks=seeks=ranges=0;segment_saved=segment_skipped=0
        get=lambda k:E.get(k,self.old.get(k,ABSENT))
        def replay(s,events,a,b,w):
            nonlocal steps
            for i in range(a,b):
                s,x,_,_=self.K.run(s,events[i],get,meter);w=M.mul(w,x,meter);steps+=1
            return s,w
        for d,events in enumerate(self.docs):
            s=self.initial[d]
            if route=='direct':s,w=replay(s,events,0,len(events),w)
            else:
                V=self.blocks[d];j=0
                if route=='indexed':
                    D,W,T=self.index[d];meter.charge(len(C));A=tuple(D[k]for k in C if k in D)
                while j<len(V):
                    B=V[j];checks+=1;meter.charge()
                    if s==B.start:
                        if route=='indexed':
                            seeks+=1;k=len(V)
                            for L in A:
                                meter.charge(1+len(L).bit_length());t=bisect_left(L,j)
                                if t<len(L):k=min(k,L[t])
                            if k>j:
                                x=T.range(j,k,meter);ranges+=1;w=M.mul(w,x,meter);s=V[k-1].end
                                skip+=V[k-1].b-B.a;saved+=W[k]-W[j];j=k;continue
                        else:
                            meter.charge(min(len(C),len(B.reads)))
                            if C.isdisjoint(B.reads):
                                w=M.mul(w,B.weight,meter);s=B.end;skip+=B.b-B.a;saved+=B.work;j+=1;continue
                    if block_eval is None:s,w=replay(s,events,B.a,B.b,w)
                    else:
                        # Certified same-kernel block evaluator supplied
                        # by actual caller. Weight monoid order unchanged.
                        z=block_eval(d,j,s,E,meter)
                        if len(z.finals)!=1 or z.steps+z.skipped!=B.b-B.a:raise ValueError('complete actual block transfer coverage')
                        s=z.finals[0];w=M.mul(w,z.weight,meter);steps+=z.steps;skip+=z.skipped
                        segment_skipped+=z.skipped;segment_saved+=z.saved_old_work
                    j+=1
            F0.append(s)
        if steps+skip!=self.n:raise AssertionError('all-use source coverage')
        return Score(w,tuple(F0),steps,skip,saved,route,meter.work-begin,dict(plan,checks=checks,seeks=seeks,range_products=ranges,segment_skipped=segment_skipped,segment_saved_named=segment_saved))
    def stats(self):
        return dict(events=self.n,documents=len(self.docs),old_named_work=self.old_work,setup_named_work=self.setup_work,blocks=sum(map(len,self.blocks)),retained_named=self.records,index_named=self.index_records,index_setup_work=getattr(self,'index_work',0),coarsens=self.coarsens,dropped=self.dropped)

