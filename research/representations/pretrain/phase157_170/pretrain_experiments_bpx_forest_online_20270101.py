"""Deployable exact BPX one-parent forest observer.

Actual old ROP provider shared and advanced once. Exact local portable
program compilation, integer-gauge posterior, live retirement, exact
greedy/sample. Genuine multi-parent operation can convert current
compressed posterior to existing general exact BPX without raw replay.
No approximate midpoint, no throughput claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from bisect import bisect_right
from time import perf_counter
from math import isfinite
from secrets import randbits as default_entropy
from broad_provider_overlay import Model,SharedProvider,Handles,Online as GeneralOnline,LATEST,PREVIOUS
from broad_categorical_roles import Posterior,Component
from bpx_forest_native import invocation
from causal_forest_exact import Arena,Forest,Factor,limbs,component_named,posterior_named
from predictive_state_operations import Refused
from causal_native_package import index

HALF=(F(1,2),F(1,2))
def checktime(end):
    if perf_counter()>=end:raise Refused("actual BPX online deadline")

@dataclass(frozen=True)
class Local:
    port:int
    row:tuple
    factor:object
    named:int

@dataclass
class Prepared:
    frame:object
    old:tuple
    parent:object
    local:object
    prior:tuple
    q:F
    w:tuple  # outside,inside; actual relative unary on sign roles
    ratio:tuple
    best:tuple
    sampler:object=None

class Controls:
    """Exact independent neutral or hard stored prior per actual live
    timestamp. Forced one-point rows store exact finite code, otherwise
    primitive integer row. No hidden joint posterior in these controls."""
    def __init__(self,A,cap):self.A=A;self.cap=cap;self.D={};self.named=0;self.peak=0
    def cost(self,x):return 24+(0 if type(x)is int else x.named)
    def marginal(self,i):
        x=self.D[i]
        if type(x)is int:return (F(int(x==0)),F(int(x==1)))
        return self.A.normalize(x)
    def commit(self,i,keep,dead,evidence,hard):
        if i in self.D:raise ValueError("actual fresh control role")
        for j in dead:
            x=self.D.pop(j);self.named-=self.cost(x)
        if keep:
            x=hard if hard is not None else next(evidence.items())[0]if evidence.nnz==1 else evidence
            n=self.cost(x)
            if self.named+n>self.cap:raise Refused("actual retained independent control state cap")
            self.D[i]=x;self.named+=n;self.peak=max(self.peak,self.named)
    def posterior(self,headroom):
        Q=Posterior(self.A.L);named=0
        for i in sorted(self.D):
            C=Component((i,),(2,),self.marginal(i));named+=component_named(C)
            if named>headroom:raise Refused("actual generic control coexistence cap")
            Q.install(C)
        return Q

@dataclass(frozen=True)
class Ticket:
    ids:tuple
    cumulative:tuple
    total:int
    named:int
@dataclass(frozen=True)
class Split:
    p:F
    left:object
    right:object
    named:int
@dataclass(frozen=True)
class Leaf:
    byte:int
    named:int=16

def sampler(weights,A,cap):
    """Prepare exact conditional sampler BEFORE entropy. If actual
    denominators divide their maximum, common integer tickets avoid
    repeated rational draws. Otherwise balanced exact rational tree
    without global LCM. Resource refusal cannot select a biased draw."""
    W=tuple((y,p)for y,p in weights if p)
    if not W or any(p<0 for y,p in W):raise ValueError("actual positive finite sampling support")
    if len(W)==1:
        if cap<16:raise Refused("actual singleton sampling leaf cap")
        return Leaf(W[0][0])
    d=max(p.denominator for y,p in W)
    if all(d%p.denominator==0 for y,p in W):
        try:
            ids=[];P=[];z=0;n=32
            for y,p in W:
                z=A.add(z,A.mul(p.numerator,d//p.denominator));n+=16+limbs(z)
                if n>cap:raise Refused("actual integer sampling ticket cap")
                ids.append(y);P.append(z)
            A.work(len(W),"actual exact common-denominator sampling tickets")
            return Ticket(tuple(ids),tuple(P),z,n)
        except Refused:pass  # deterministic prep ONLY, no entropy drawn
    L=A.L
    def go(a,b):
        if b-a==1:return W[a][1],Leaf(W[a][0])
        m=(a+b)//2;x,P=go(a,m);y,Q=go(m,b);z=L.add(x,y);p=L.div(x,z)
        A.integer(p.numerator);A.integer(p.denominator)
        n=32+limbs(p.numerator)+limbs(p.denominator)+P.named+Q.named
        if n>cap:raise Refused("actual rational sampling tree cap")
        A.work(1,"actual exact rational sampling split")
        return z,Split(p,P,Q,n)
    return go(0,len(W))[1]

def below(n,entropy,A,end):
    if type(n)is not int or n<1:raise ValueError("actual positive uniform ticket extent")
    A.integer(n);k=(n-1).bit_length()
    if not k:return 0
    while True:
        checktime(end);A.work(1,"actual unbiased random-bit rejection")
        x=entropy(k)
        if type(x)is not int or not 0<=x<1<<k:raise ValueError("actual entropy callback must provide uniform k-bit integer")
        if x<n:return x

def bernoulli(p,entropy,A,end):
    if p==0:return False
    if p==1:return True
    return below(p.denominator,entropy,A,end)<p.numerator

def draw(P,entropy,A,end):
    while True:
        checktime(end)
        if isinstance(P,Leaf):return P.byte
        if isinstance(P,Ticket):return P.ids[bisect_right(P.cumulative,below(P.total,entropy,A,end))]
        P=P.left if bernoulli(P.p,entropy,A,end)else P.right

class Online:
    """Exact same portable BPX checkpoint, source/lifetime-independent
    algorithm choice. Direct positive forest, one-orientation memo
    optional; conditional generic fallback if actual program requires
    multiple independent parents or complete retained list. A refusal
    after old observation poisons state; no hidden restart/replay.
    """
    def __init__(self,cp,resources,L,*,state_bytes,scratch_bytes,cache_bytes,plan_bytes,sample_bytes,
                 gate_cap,ref_cap,seconds,allow_generic=True,bit_cap=None):
        if type(cp)is not bytes or any(type(x)is not int or x<0 for x in(state_bytes,scratch_bytes,cache_bytes,plan_bytes,sample_bytes))or min(state_bytes,scratch_bytes,sample_bytes)<1 or type(gate_cap)is not int or gate_cap<1 or type(ref_cap)is not int or ref_cap<1 or not isfinite(seconds)or seconds<=0:
            raise ValueError("actual complete online BPX resources")
        self.start=perf_counter();self.end=self.start+seconds;self.cp=cp;self.M=Model.read(cp)
        if self.M.wire()!=cp or len(self.M.channels)!=1 or not self.M.channels[0].binary_set or self.M.channels[0].groups[0]!=self.M.provider.mask:
            raise ValueError("actual canonical BPX fair binary checkpoint")
        self.L=L;self.A=Arena(L,scratch_bytes,bit_cap);self.state_bytes=state_bytes;self.cache_bytes=cache_bytes
        self.plan_bytes=plan_bytes;self.sample_bytes=sample_bytes;self.gate_cap=gate_cap;self.ref_cap=ref_cap;self.allow_generic=bool(allow_generic)
        self.old=self.M.base.reader(resources)
        if not self.old.exact:self.old.close();raise Refused("actual exact BPX needs exact old probability reader")
        try:self.P=SharedProvider(self.M,self.old.control,L)
        except BaseException:self.old.close();raise
        self.mask=self.M.provider.mask;self.groups=(tuple(y for y in range(256)if not(self.mask>>y&1)),tuple(y for y in range(256)if self.mask>>y&1))
        self.plans={};self.plan_named=0;self.stats=defaultdict(int);self.prepared=None;self.generic=None
        try:self.reset()
        except BaseException:self.old.close();raise
    def reset(self):
        checktime(self.end);self.old.reset();self.P.reset();self.generic=None;self.prepared=None
        self.F=Forest(self.A,self.state_bytes,self.cache_bytes)if self.M.mode==0 else None
        self.C=Controls(self.A,self.state_bytes)if self.M.mode else None
        self.failed=False;self.stats["resets"]+=1
    def check(self):
        checktime(self.end)
        if self.failed:raise Refused("actual online BPX commit failed; reset or exact replay")
    def _local(self,k,pat):
        key=(k,pat);v=self.plans.get(key)
        if v is not None:self.stats["local_cache_hits"]+=1;return v
        port,row=invocation(self.M,k,pat,self.L,self.gate_cap,self.ref_cap,self.end)
        f=None if port==3 else self.A.rational((2,)if port==0 else(2,2),row[:2]if port==0 else row)
        n=32+sum(16+limbs(abs(x.numerator))+limbs(x.denominator)for x in row)+(0 if f is None else f.named)
        v=Local(port,row,f,n);self.stats["local_compiles"]+=1
        if self.plan_named+n<=self.plan_bytes:self.plans[key]=v;self.plan_named+=n
        return v
    def _switch(self):
        if not self.allow_generic:raise Refused("actual next BPX operation needs general exact posterior")
        # Build complete generic posterior before publishing switch;
        # current old observer and provider remain untouched.
        if self.M.mode==0:
            expected=self.F.handles();Q=self.F.generic_posterior(max_named=self.state_bytes-self.F.named)
        else:expected=set(self.C.D);Q=self.C.posterior(self.state_bytes-self.C.named)
        if expected!=set(self.P.refs)or set(Q.owner)!=expected:raise AssertionError("actual provider/latent live identity for exact fallback")
        H=Handles(self.L);H.H={i:i for i in expected}
        G=GeneralOnline.__new__(GeneralOnline);G.M=self.M;G.L=self.L;G.gate_cap=self.gate_cap;G.ref_cap=self.ref_cap
        G.old=self.old;G.P=self.P;G.H=H;G.Q=Q;G.next_id=max(self.old.control.depth,max(expected,default=-1)+1);G.failed=False
        self.generic=G;self.F=None;self.C=None;self.prepared=None;self.stats["generic_switches"]+=1
    def _oldlaw(self):
        B=tuple(tuple(map(self.L.checked,p))for p in self.old.weights())
        if len(B)!=256 or any(a!=b or a<=0 for a,b in B):raise Refused("actual strictly positive exact nested old law")
        B=tuple(a for a,b in B);z=F(0)
        for p in B:z=self.L.add(z,p)
        if z!=1:raise ValueError("actual normalized old byte law")
        self.stats["old_law_queries"]+=1;return B
    def _group(self,B,p):
        L=self.L;q=F(0)
        for y in self.groups[1]:q=L.add(q,B[y])
        r=L.add(1,-q)
        if not 0<q<1 or r<=0:raise ValueError("actual strictly proper binary group")
        d=min(q,r);m=(L.div(-d,r),L.div(d,q));w=tuple((L.add(1,x),L.add(1,-x))for x in m)
        ratio=tuple(L.add(L.mul(p[0],a),L.mul(p[1],b))for a,b in w)
        if min(ratio)<=0 or L.add(L.mul(r,ratio[0]),L.mul(q,ratio[1]))!=1:raise ValueError("actual proper BPX group-relative law")
        best=tuple(min(A,key=lambda y:(-B[y],y))for A in self.groups)
        return q,w,ratio,best
    def prepare(self):
        self.check()
        if self.generic is not None:return None
        if self.prepared is not None:self.stats["prepared_hits"]+=1;return self.prepared
        f=self.P.frame();parent=None;v=None;p=HALF
        if f.born:
            a=f.ports[LATEST][-1]if f.ports[LATEST]else None
            b=f.ports[PREVIOUS][-1]if f.ports[PREVIOUS]else None
            pat=4 if a is not None and a==b else int(a is not None)+2*int(b is not None)
            v=self._local(self.M.choose(f.recipe,f.prev),pat)
            if v.port==3:
                self._switch();return None
            parent=a if v.port==1 else b if v.port==2 else None
            if v.port:
                if parent is None:raise AssertionError("actual available effective parent")
                z=self.F.marginal(parent)if self.M.mode==0 else self.C.marginal(parent)
                p=tuple(self.L.add(self.L.mul(z[0],v.row[j]),self.L.mul(z[1],v.row[2+j]))for j in range(2))
            else:p=v.row[:2]
            if min(p)<=0 or self.L.add(*p)!=1:raise ValueError("actual strict normalized predictive role prior")
        B=self._oldlaw();q,w,r,best=self._group(B,p)
        # Nonbirth relative law identically1. Fair root also computes
        # exact one by normalization.
        checktime(self.end);self.prepared=Prepared(f,B,parent,v,p,q,w,r,best);return self.prepared
    def law(self):
        v=self.prepare()
        z=self.generic.law()if v is None else tuple(self.L.mul(p,v.ratio[(self.mask>>y)&1])for y,p in enumerate(v.old))
        checktime(self.end);return z
    def p(self,y):
        index(y,256);v=self.prepare()
        z=self.generic.law()[y]if v is None else self.L.mul(v.old[y],v.ratio[(self.mask>>y)&1])
        checktime(self.end);return z
    def greedy(self):
        v=self.prepare()
        if v is None:z=self.generic.greedy()
        else:
            A=tuple(self.L.mul(v.old[y],v.ratio[g])for g,y in enumerate(v.best))
            z=v.best[0]if A[0]>A[1]or A[0]==A[1]and v.best[0]<v.best[1]else v.best[1]
        checktime(self.end);return z
    def sample(self,entropy=default_entropy):
        """Exact factored group then old within-group sample; all
        arithmetic/sampler resources prepared before entropy. A random
        refusal is explicit, never conditionally redraw another byte."""
        if not callable(entropy):raise ValueError("actual entropy callback")
        v=self.prepare()
        if v is None:
            P=sampler(tuple(enumerate(self.generic.law())),self.A,self.sample_bytes)
            return draw(P,entropy,self.A,self.end)
        if v.sampler is None:
            P=sampler(tuple((y,v.old[y])for y in self.groups[0]),self.A,self.sample_bytes)
            Q=sampler(tuple((y,v.old[y])for y in self.groups[1]),self.A,self.sample_bytes-P.named)
            p=self.L.mul(v.q,v.ratio[1]);self.A.integer(p.numerator);self.A.integer(p.denominator)
            n=P.named+Q.named+24+limbs(p.numerator)+limbs(p.denominator)
            if n>self.sample_bytes:raise Refused("actual simultaneous group sampler preparation")
            v.sampler=(p,P,Q);self.stats["sampler_prepares"]+=1
        p,P,Q=v.sampler
        return draw(Q if bernoulli(p,entropy,self.A,self.end)else P,entropy,self.A,self.end)
    def observe(self,y):
        index(y,256);v=self.prepare();self.check()
        if v is None:
            try:
                z=self.generic.observe(y)
                if posterior_named(self.generic.Q)>self.state_bytes:raise Refused("actual generic posterior retained named cap")
                self.stats["committed_bytes"]+=1
                if perf_counter()>=self.end:self.stats["commit_deadline_overruns"]+=1
                return z
            except BaseException:self.failed=True;raise
        g=(self.mask>>y)&1;z=self.L.mul(v.old[y],v.ratio[g]);e=None
        if v.frame.born and self.M.mode!=2:e=self.A.rational((2,),v.w[g])
        if not 0<z<=1:raise ValueError("actual positive normalized observed byte")
        # Everything above is read-only/prepared. Once old.observe
        # starts, any failure is fail-stop; no stale observer reuse.
        snap=self.P.before();checktime(self.end)
        try:
            a,b=self.old.observe(y)
            if a!=b or a!=v.old[y]:raise ArithmeticError("actual single old byte probability/commit")
            keep,dead=self.P.after(snap)
            if not v.frame.born:
                if keep or dead:raise AssertionError("actual prebirth provider retention")
            elif self.M.mode==0:self.F.commit_observed(v.frame.t,v.parent,v.local.factor,e,keep,dead)
            else:self.C.commit(v.frame.t,keep,dead,e,(0 if g else 1)if self.M.mode==2 else None)
            self.prepared=None;self.stats["committed_bytes"]+=1
            if perf_counter()>=self.end:self.stats["commit_deadline_overruns"]+=1
            return z
        except BaseException:self.failed=True;self.prepared=None;raise
    def generate(self,n,*,mode="greedy",entropy=default_entropy,output_bytes):
        """Free continuation; no target bytes, repairs, or hidden
        redraw. Preallocate result before any committed output."""
        if type(n)is not int or n<0 or type(output_bytes)is not int or 2*n>output_bytes or mode not in("greedy","sample"):raise ValueError("actual free generation contract")
        self.check();B=bytearray(n);done=0;failure=None;start=perf_counter()
        try:
            for j in range(n):
                self.check();y=self.greedy()if mode=="greedy"else self.sample(entropy);self.observe(y);B[j]=y;done+=1
        except (Refused,MemoryError,TimeoutError)as e:failure=str(e)or type(e).__name__
        if perf_counter()>=self.end:failure=failure or "actual cooperative commit deadline overrun"
        return dict(complete=done==n and failure is None,output=memoryview(B)[:done].toreadonly(),committed=done,
            failure=failure,seconds=perf_counter()-start,mode=mode,observer_valid=not self.failed)
    def receipt(self):
        return dict(cp_bytes=len(self.cp),mode=self.M.mode,seconds=perf_counter()-self.start,failed=self.failed,
            plan_named=self.plan_named,stats=dict(self.stats),arithmetic=dict(self.A.stats),
            forest=None if self.F is None else self.F.receipt(),controls=None if self.C is None else dict(named=self.C.named,peak=self.C.peak,handles=len(self.C.D)),
            generic_named=None if self.generic is None else posterior_named(self.generic.Q),
            scope="exact rational BPX causal observer; named payload not hard RSS or measured throughput")
    def close(self):self.old.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

