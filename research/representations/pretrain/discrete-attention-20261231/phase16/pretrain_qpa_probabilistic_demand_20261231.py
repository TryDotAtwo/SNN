"""Exact demand marginalization for finite learned native action programs.
Root gsm_action_planner ABI: control and ref logits depend on question and
operation history, not computed values or earlier ref choices. Full Q-only
probabilistic law (not greedy). Domain failures/cap explicit. No fit.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from heapq import heappush,heappop
import math,time
import gsm_action_planner as R

STOP=R.STOP
FAIL=None
TOTAL={'add','sub','rsub','mul','min','max','copy0','copy1'}
GUARD={'div':1,'rdiv':0}

class Exhausted(Exception):pass
class Budget:
    """Declared scalar operation caps, NOT wall/physical memory caps.
    Charge every actual reveal, native apply, control alternative.
    """
    def __init__(self,limits=None,deadline=None):
        self.limits={} if limits is None else dict(limits);self.used=Counter();self.deadline=deadline
    def take(self,k,n=1):
        assert n>=0
        if self.deadline is not None and time.perf_counter()>=self.deadline:raise Exhausted('wall')
        if k in self.limits and self.used[k]+n>self.limits[k]:raise Exhausted(k)
        self.used[k]+=n

@dataclass(frozen=True)
class Schedule:
    ops:tuple
    refs:tuple # [(left,right)] each tuple ((tag,value/index),exact mass)
    stop_refs:tuple

def categorical(policy,head,I,prev,op,role,A):
    """Exact normalized learned dyadic score, no labels."""
    if not A:return ()
    W=policy.heads[head]
    e=[sum(W.get(k,0) for k in set(R.feats(head,I,prev,op,role,a))) for a in A]
    m=min(e);scores=[1<<(x-m) for x in e];Z=sum(scores)
    return tuple((a,F(w,Z)) for a,w in zip(A,scores))

class Law:
    def __init__(self,policy,q):
        self.P=policy;self.I=R.Info(q,policy.phrases);self.opcache={};self.refcache={}
        assert STOP in policy.opset and all(R.OPS[o] in TOTAL or R.OPS[o] in GUARD for o in policy.opset if o!=STOP)
        self.ref_compile_calls=0;self.op_compile_calls=0;self.feature_action_evals=0;self.B=None
    def compile_charge(self,n):
        if self.B is not None:self.B.take('feature_action',n)
        self.feature_action_evals+=n
    def op(self,prev):
        # Full prev key safe, although actual op feature function observes
        # only length and last plus fixed question. No unsafe cache quotient.
        p=tuple(prev)
        if p not in self.opcache:
            self.compile_charge(len(self.P.opset))
            self.opcache[p]=categorical(self.P,'op',self.I,p,0,0,self.P.opset)
            self.op_compile_calls+=1
        return self.opcache[p]
    def refs(self,prev,op,role):
        p=tuple(prev);key=(p,op,role)
        if key not in self.refcache:
            I=self.I;A=tuple(('q',i) for i in range(I.n))+tuple(('r',i) for i in range(len(p)))+((('C',0),) if self.P.lit else ())
            self.compile_charge(len(A));d=defaultdict(F);refd=categorical(self.P,'ref',I,p,op,role,A)
            self.ref_compile_calls+=1
            for (tt,i),w in refd:
                if tt=='q':d[('v',F(I.qs[i]))]+=w
                elif tt=='r':d[('r',i)]+=w
                elif tt=='C':
                    self.compile_charge(len(self.P.lit))
                    ls=categorical(self.P,'literal',I,p,op,role,self.P.lit)
                    assert ls
                    for v,P in ls:d[('v',F(v))]+=w*P
                else:raise ValueError(tt)
            assert not refd or sum(d.values())==1
            self.refcache[key]=tuple(sorted(d.items()))
        return self.refcache[key]
    def schedule(self,ops):
        ops=tuple(ops)
        assert len(ops)<=self.P.maxsteps and STOP not in ops
        rr=tuple((self.refs(ops[:i],o,0),self.refs(ops[:i],o,1)) for i,o in enumerate(ops))
        return Schedule(ops,rr,self.refs(ops,STOP,0))
    def greedy_control(self):
        prev=[]
        for t in range(self.P.maxsteps+1):
            p=self.op(prev);a=max(range(len(p)),key=lambda i:(p[i][1],-i));o=p[a][0]
            if o==STOP:return tuple(prev),True
            if t==self.P.maxsteps:return tuple(prev),False
            prev.append(o)

def setval(c,k,v):
    d=dict(c);d[k]=v;return d

def value(ref,S,C,B):
    t,x=ref
    if t=='v':
        yield x,C,F(1);return
    assert t=='r' and 0<=x<len(S.ops)
    k=('v',x)
    if k in C:yield C[k],C,F(1);return
    for a,c,p in operand(x,0,S,C,B):
        if a is FAIL:yield FAIL,c,p;continue
        for b,d,q in operand(x,1,S,c,B):
            if b is FAIL:yield FAIL,d,p*q;continue
            B.take('native_apply');v=R.apply(R.OPS[S.ops[x]],a,b)
            if v is FAIL:yield FAIL,d,p*q
            else:yield v,setval(d,k,F(v)),p*q

def ref_pool(D,C,B):
    # Merge known equal numeric value refs, retain unknown distinct prior
    # result IDs (their shared draws must not be confused).
    out=defaultdict(F)
    for (t,x),p in D:
        B.take('reference_reveal')
        k=('v',C[('v',x)]) if t=='r' and ('v',x) in C else (t,x)
        out[k]+=p
    return tuple(out.items())

def operand(i,role,S,C,B):
    key=('a',i,role)
    if key in C:yield C[key],C,F(1);return
    D=S.refs[i][role]
    if not D:yield FAIL,C,F(1);return
    for ref,p in ref_pool(D,C,B):
        # Any generated reference at this stage is to an earlier result,
        # or a known literal/question value. Enforce causal dependency.
        assert ref[0]!='r' or ref[1]<i
        for v,d,q in value(ref,S,C,B):
            if v is FAIL:yield FAIL,d,p*q
            else:yield v,setval(d,key,v),p*q

def guard_sequence(j,guards,S,C,B):
    if j==len(guards):
        yield True,C,F(1);return
    i,role=guards[j]
    for v,d,p in operand(i,role,S,C,B):
        if v is FAIL or v==0:yield False,d,p;continue
        for ok,e,q in guard_sequence(j+1,guards,S,d,B):yield ok,e,p*q

def demand_terms(S,B):
    # If no references available at any actual operation/STOP, entire path
    # FAIL irrespective of unobserved draws. Actual QPA no-number corner.
    if not S.stop_refs or any(not a or not b for a,b in S.refs):
        yield FAIL,F(1);return
    gs=tuple((i,GUARD[R.OPS[o]]) for i,o in enumerate(S.ops) if R.OPS[o] in GUARD)
    # Validate all executed non-total operations, even if result unused.
    # Unused total operations' ref choices integrate to one.
    for ok,c,p in guard_sequence(0,gs,S,{},B):
        if not ok:
            yield FAIL,p;continue
        for ref,q in ref_pool(S.stop_refs,c,B):
            for v,d,r in value(ref,S,c,B):yield v,p*q*r

def demand(S,B):
    d=defaultdict(F);complete=True;terms=0;why=None
    try:
        for v,p in demand_terms(S,B):
            assert p>0;d[v]+=p;terms+=1
    except Exhausted as e:complete=False;why=str(e)
    z=sum(d.values());assert 0<=z<=1
    if complete:assert z==1
    return dict(d),1-z,{'complete':complete,'terminal_terms':terms,'exhausted':why}

def values(D,v,B):
    # Exact reference ancestry pooling in forward comparator.
    out=defaultdict(F)
    for (t,x),p in D:
        B.take('reference_reveal')
        out[x if t=='v' else v[x]]+=p
    return out

def forward(S,B):
    # Strong full chronological value-state DP, identical probability law.
    if not S.stop_refs or any(not a or not b for a,b in S.refs):return {FAIL:F(1)},F(0),{'complete':True,'peak_states':0}
    states={():F(1)};out=defaultdict(F);peak=1;terms=0;complete=True;why=None
    try:
        for i,(a,b) in enumerate(S.refs):
            nexts=defaultdict(F)
            for v,p in states.items():
                A=values(a,v,B);C=values(b,v,B)
                # Pool duplicate value pairs and equal resulting values.
                for x,q in A.items():
                    for y,r in C.items():
                        B.take('native_apply');z=R.apply(R.OPS[S.ops[i]],x,y);m=p*q*r
                        if z is None:out[FAIL]+=m
                        else:nexts[v+(F(z),)]+=m
            states=dict(nexts);peak=max(peak,len(states))
        # Strong STOP contraction: known static refs need no per-state scan.
        # Sum all survivor masses once; dynamic r_i refs marginalize each
        # required coordinate of the exact chronological state distribution.
        mass=sum(states.values())
        for (t,x),q in S.stop_refs:
            if t=='v':
                B.take('reference_reveal');out[x]+=mass*q;terms+=1
            else:
                for v,p in states.items():
                    B.take('reference_reveal');out[v[x]]+=p*q;terms+=1
    except Exhausted as e:complete=False;why=str(e)
    mass=sum(out.values());assert 0<=mass<=1
    if complete:assert mass==1
    return dict(out),1-mass,{'complete':complete,'peak_states':peak,'terminal_terms':terms,'exhausted':why}

def channel(L,B,backend='demand',depth=None):
    """Resolve available STOP schedule before expanding more prefixes;
    among prefixes highest control mass first, no optimality claim.
    Pre-sample control STOP schedules independent of actual ref values.
    If optional depth<model cap, beyond-depth mass remains unresolved, not FAIL.
    """
    assert backend in ('demand','forward','subset')
    evaluate={'demand':demand,'forward':forward,'subset':subset_demand}[backend]
    if depth is None:depth=L.P.maxsteps
    assert 0<=depth<=L.P.maxsteps
    L.B=B
    if L.I.n==0 and not L.P.lit:return {FAIL:F(1)},F(0),{'complete':True,'work':dict(B.used),'full_schedules':0,'partial_schedules':0,'prefixes':0,'depth':depth}
    Q=[(1,-F(1),0,False,())];serial=1;out=defaultdict(F);full_schedules=0;partial_schedules=0;prefixes=0;why=None
    tested=[];complete_queue=True
    while Q:
        _,neg,_,terminal,prev=heappop(Q);w=-neg
        if terminal:
            try:S=L.schedule(prev)
            except Exhausted as e:why=str(e);complete_queue=False;break
            v,u,diag=evaluate(S,B)
            for x,p in v.items():out[x]+=w*p
            tested.append((prev,w,u,diag,v))
            if u:partial_schedules+=1;why=diag.get('exhausted');complete_queue=False;break
            full_schedules+=1;continue
        try:
            D=L.op(prev);B.take('control_action',len(D));prefixes+=1
        except Exhausted as e:why=str(e);complete_queue=False;break
        for a,p in D:
            m=w*p
            if a==STOP:
                heappush(Q,(0,-m,serial,True,prev));serial+=1
            elif len(prev)>=L.P.maxsteps:out[FAIL]+=m
            elif len(prev)>=depth:
                # Deliberate depth restriction; unresolved future valid/fail.
                continue
            else:
                heappush(Q,(1,-m,serial,False,prev+(a,)));serial+=1
    mass=sum(out.values());assert 0<=mass<=1
    if complete_queue and depth==L.P.maxsteps:assert mass==1
    return dict(out),1-mass,{'full_schedules':full_schedules,'partial_schedules':partial_schedules,
            'prefixes':prefixes,'work':dict(B.used),'depth':depth,
            'complete':mass==1,'exhausted':why,'schedule_diagnostics':tested,
            'op_compiles':L.op_compile_calls,'ref_compiles':L.ref_compile_calls,'feature_action_evals':L.feature_action_evals}

def rank_bound(out,U,include_fail=False):
    # MAP for valid answer values by default. Unknown mass can all favor any
    # rival; no rounding. FAIL optional class for actual whole-channel MAP.
    vals=[x for x in out if include_fail or x is not None]
    if not vals:return dict(winner=None,certified=False,lower=F(0),upper=U)
    # Deterministic tie order; None failure after values.
    order=lambda z:(z is None,F(0) if z is None else z)
    w=min(vals,key=lambda x:(-out[x],order(x)))
    rival=max((out[x] for x in vals if x!=w),default=F(0))
    return dict(winner=w,certified=U==0 or out[w]>rival+U,lower=out[w],upper=min(F(1),out[w]+U))

def simple_controls():
    # Exact proof oracle with reused result and unused non-total guard.
    # Real diagnostic is primary; only a minimal semantic safety check.
    from itertools import product
    v=lambda x:('v',F(x));r=lambda i:('r',i)
    a=((v(1),F(1,2)),(v(0),F(1,2)))
    b=((v(2),F(1)),)
    c=((r(0),F(1,2)),(v(1),F(1,2)))
    add=R.OPS.index('add');div=R.OPS.index('div')
    S=Schedule((add,div,add),((a,b),(c,a),(c,c)),((r(0),F(1,3)),(r(2),F(1,3)),(v(7),F(1,3))))
    A,U,_=demand(S,Budget());C,V,_=forward(S,Budget());assert A==C and U==V==0
    for n in range(1,20):
        for f in (demand,forward):
            a,u,_=f(S,Budget({'native_apply':n,'reference_reveal':n}))
            assert all(p<=A[x] for x,p in a.items()) and sum(a.values())+u==1
    return {'full_probability_atoms':len(A),'bounded_controls':38}


class SubsetDemand:
    """Exact joint marginal of requested results + mandatory guard-only ops.
    Memo by demand sets, eliminate undemanded latent reference draws.
    Entry cap is live cached table records (not scratch/physical bytes).
    """
    def __init__(self,S,B,max_cache_records=None):
        self.S=S;self.B=B;self.cache={};self.records=0;self.max_cache_records=max_cache_records
        self.calls=0;self.cache_hits=0
    def store(self,key,out):
        if self.max_cache_records is None or self.records+len(out)<=self.max_cache_records:
            self.cache[key]=out;self.records+=len(out)
    def joint(self,V,G):
        # V,G sets of previous operation IDs; value demands imply guard.
        V=tuple(sorted(set(V)));G=tuple(sorted(set(G)-set(V)));key=(V,G);self.calls+=1
        if key in self.cache:self.cache_hits+=1;return self.cache[key]
        if not V and not G:return {():F(1)}
        i=max(V+G);need_value=i in V
        V0=tuple(j for j in V if j!=i);G0=tuple(j for j in G if j!=i)
        S=self.S;B=self.B;op=R.OPS[S.ops[i]]
        A,C=S.refs[i]
        if not A or not C:return {FAIL:F(1)}
        roles=(0,1) if need_value else (GUARD[op],)
        # All choices of demanded local refs; undemanded total slots/guard
        # complement integrated1. Group actual reference effect first.
        D=[S.refs[i][r] for r in roles];out=defaultdict(F)
        def choices(k,rr,m):
            if k==len(D):yield rr,m;return
            for ref,w in D[k]:
                B.take('reference_reveal')
                assert ref[0]!='r' or ref[1]<i
                yield from choices(k+1,rr+(ref,),m*w)
        for rr,p in choices(0,(),F(1)):
            J=tuple(sorted(set(V0)|{j for t,j in rr if t=='r'}))
            P=self.joint(J,G0)
            pos={j:k for k,j in enumerate(J)}
            for vals,q in P.items():
                B.take('joint_record');z=p*q
                if vals is FAIL:out[FAIL]+=z;continue
                args=tuple(x if t=='v' else vals[pos[x]] for t,x in rr)
                if need_value:
                    B.take('native_apply');v=R.apply(op,*args)
                    if v is FAIL:out[FAIL]+=z;continue
                    o=tuple(vals[pos[j]] for j in V0)+(F(v),)
                else:
                    # guard-only non-total op (domain depends on one role)
                    if args[0]==0:out[FAIL]+=z;continue
                    o=tuple(vals[pos[j]] for j in V0)
                out[o]+=z
        assert sum(out.values())==1
        out=dict(out);self.store(key,out);return out
    def distribution(self):
        S=self.S;B=self.B;out=defaultdict(F);complete=True;why=None
        if not S.stop_refs or any(not a or not b for a,b in S.refs):
            return {FAIL:F(1)},F(0),{'complete':True,'joint_calls':0,'cache_records':0}
        G=tuple(i for i,o in enumerate(S.ops) if R.OPS[o] in GUARD)
        try:
            for (t,x),p in S.stop_refs:
                B.take('reference_reveal')
                if t=='v':
                    P=self.joint((),G)
                    for v,q in P.items():out[FAIL if v is FAIL else x]+=p*q
                else:
                    P=self.joint((x,),G)
                    for v,q in P.items():out[FAIL if v is FAIL else v[0]]+=p*q
        except Exhausted as e:complete=False;why=str(e)
        m=sum(out.values());assert 0<=m<=1
        if complete:assert m==1
        return dict(out),1-m,dict(complete=complete,joint_calls=self.calls,cache_hits=self.cache_hits,
                       cache_records=self.records,exhausted=why)
def subset_demand(S,B):return SubsetDemand(S,B,B.limits.get('cache_records')).distribution()
