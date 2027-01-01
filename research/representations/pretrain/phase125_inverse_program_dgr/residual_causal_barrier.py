"""Exact causal coalescence-gated structural synthesis from residuals.

Optional general deployment semantics: maintain a shadow OLD state.
When candidate and shadow states are equal, the actual shared edited
local program may act. While unequal, use OLD semantics on candidate
until true equality. Proper next-byte / external finite-length laws, no observed-future end marker. Unbounded STOP termination requires a separate common proof.
On actual source, single-use residual + true coalescence end exactly
specifies a jump; tied hole choices give complete source likelihood
without repeating candidate causal state replay. Unbarriered models
need separate exact all-use replay; restriction and shadow cost paid.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from heapq import heappush,heappop
from bisect import bisect_left
from array import array
from reward_transducer_search import blob
from predictive_state_operations import Refused
from residual_inverse_join import Domain,Fibers,Factor,Row,bits,Result
from causal_residual_potential import probability

class Barrier:
    """Actual pure causal kernel wrapper. `old` and `edited` are proper
    local steps (state,actual use)->(next,positive observed target p),
    already enforce pre/post-byte causality. Edited returns old step
    where its actual causal guard is off. Same state interface/OLD
    fallback defined on all edited reachable states, or explicit
    validated neutral lift. No hidden observation lookahead.
    """
    def __init__(self,old,edited,canonical):self.old=old;self.edited=edited;self.canon=canonical
    def initial(self,s):z=self.canon(s);return z,z
    def step(self,state,use):
        a,b=state;x,p0=self.old(a,use);z,p=self.edited(b,use)if a==b else self.old(b,use)
        q=probability(p);return (self.canon(x),self.canon(z)),q.lo if q.lo==q.hi and q.identity is None else q
    def law(self,state,public,old_law,edit_law):
        a,b=state;return edit_law(b,public)if a==b else old_law(b,public)


class BlockBarrier:
    """Actual causal multi-step edited fragment, started only at equal
    idle states, continues until its own causal done, then old fallback
    until true equality. Start is pure on PRE-byte public input; a
    post-byte effect must preserve already assigned current-byte law.
    None start = actual old step, no fragment. Private control is part
    of actual state and must have canonical immutable semantics."""
    def __init__(self,old,start,fragment_step,public,canonical):self.old=old;self.start=start;self.fragment=fragment_step;self.public=public;self.canon=canonical
    def initial(self,s):z=self.canon(s);return z,z,False,None
    def prepared(self,state,public):
        a,b,on,c=state
        if on:return True,c
        if a!=b:return False,None
        c=self.start(b,public);return c is not None,c
    def step(self,state,use):
        a,b,on,c=state;x,p0=self.old(a,use);on,c=self.prepared(state,self.public(use))
        if on:
            c,z,p,done=self.fragment(c,b,use)
            if type(done)is not bool:raise ValueError('actual causal fragment stop')
            on=not done
        else:z,p=self.old(b,use);c=None
        q=probability(p);return (self.canon(x),self.canon(z),on,c if on else None),q.lo if q.lo==q.hi and q.identity is None else q
    def law(self,state,public,old_law,fragment_law):
        on,c=self.prepared(state,public);return fragment_law(c,state[1],public)if on else old_law(state[1],public)


def pack_barrier(old_cp,edit_cp):
    """Conservative physical wrapper (both complete actual codes).
    Actual installed decoder must establish compatible proper state
    semantics. A shared-base specialized codec can replace this only
    with real bytes/decoder; no imagined compression discount."""
    if type(old_cp)is not bytes or type(edit_cp)is not bytes:raise ValueError('actual portable kernel codes')
    return b'CBR1'+blob(old_cp)+blob(edit_cp)

def read_barrier(cp,load,compatible):
    from causal_native_package import Reader as Code,finish
    R=Code(cp)
    if R.raw(4)!=b'CBR1':raise ValueError('actual barrier codec')
    a,b=R.blob(),R.blob();finish(R,pack_barrier(a,b));A=load(a);B=load(b)
    if not compatible(A,B):raise ValueError('actual shared old fallback state interface')
    return A,B

@dataclass(frozen=True)
class Jump:
    masks:tuple;lo:int;hi:int;end:int
    def __post_init__(self):
        object.__setattr__(self,'masks',tuple(self.masks))
        if type(self.end)is not int or self.end<0:raise ValueError('actual causal coalescence end')
        Row(self.masks,self.lo,self.hi)

class JumpFactor:
    """Disjoint value-fiber rectangles with actual source jump and
    residual interval. Exact default complement optional; invalid
    local choice can still be skipped by an earlier jump on source.
    Source CP encoder must enforce actual proper generative semantics.
    """
    def __init__(self,scope,rows,default=None):
        self.rows=tuple(rows);self.default=None if default is None else tuple(default)
        if self.default is not None and (len(self.default)!=3 or type(self.default[2])is not int or self.default[2]<0):raise ValueError('actual jump default')
        self.F=Factor(scope,tuple(Row(x.masks,x.lo,x.hi)for x in self.rows),None if default is None else self.default[:2]);self.scope=self.F.scope;self.full=self.F.full;self.records=self.F.records+len(self.rows)+3
    def ends(self):return tuple(dict.fromkeys(tuple(x.end for x in self.rows)+(()if self.default is None else(self.default[2],))))
    def upper(self,Z,box,V,W,external):
        h=None
        for j in bits(Z):
            W.charge(1,external,'residual_jump_optimal_suffix');r=self.rows[j];u=V[r.end]
            if u is not None:h=r.hi+u if h is None else max(h,r.hi+u)
        if self.F.default_present(Z,box,W,external):
            l,v,e=self.default;u=V[e]
            if u is not None:h=v+u if h is None else max(h,v+u)
        return h
    def exact(self,Z):
        if Z:
            if Z&(Z-1):raise AssertionError('actual full choice not unique local value fiber')
            r=self.rows[Z.bit_length()-1];return r.lo,r.hi,r.end
        return self.default

def compile_jump(D,fibers,scope,context,outcome,reward,W,offset,*,inverse=None,default=None,external=0):
    S=tuple(scope)
    if len(set(S))!=len(S)or any(not 0<=j<D.n for j in S):raise ValueError('actual jump hole scope')
    B=tuple(fibers.get(j,context)for j in S);M=tuple(dict(a)for a in B);V=tuple(tuple(a)for a in M);seen=set();A=[]
    if inverse is not None and default is None:raise ValueError('complete sparse inverse/exact jump default')
    for z in product(*V)if inverse is None else inverse(V):
        v=tuple(z)
        if len(v)!=len(S)or any(x not in a for x,a in zip(v,M)):raise ValueError('actual inverse value tuple')
        if inverse is not None:
            if v in seen:continue
            seen.add(v)
        W.charge(1,external+fibers.ret+sum(map(len,B))+len(seen)+len(A)*(len(S)+4),'residual_jump_factor_compile')
        q=reward(outcome(v))
        if q is None:
            if default is not None:raise ValueError('exact default cannot hide invalid local candidate')
            continue
        r=(q.lower,q.upper,offset+q.end)
        if default is not None and r==tuple(default):continue
        A.append(Jump(tuple(a[x]for x,a in zip(v,M)),*r))
    return JumpFactor(S,A,default)

@dataclass(frozen=True)
class JumpPanel:
    factors:tuple
    offsets:tuple
    complete:bool
    records:int
    status:str
    starts:tuple=() # actual absolute eligible sites; factors end in this ordinal space


def compile_panel(panel,sites,skeleton,D,terms,primitives,provider,W,*,cache_records=0,record_cap=None,external=0,inactive=None):
    """Compile complete actual source event schedule. Unlisted site is
    old no-op ONLY if caller supplies actual deployed guard certificate
    inactive(doc,i), not an arbitrary residual selection mask. All
    source dynamic effects use the causal barrier (or independently
    proven existing identical nonoverlap semantics) for exact source.
    """
    if len(skeleton.holes)!=D.n or any(any(t.sort!=skeleton.holes[i]for t in A)for i,A in enumerate(D.D)):raise ValueError('actual typed joint skeleton')
    O=[0]
    for doc in panel.O.docs:O.append(O[-1]+len(doc))
    O=tuple(O);F0=Fibers(D,lambda j,t,c:terms.value(t,c),W,cache_records,external);A={};n=0
    try:
        for site in sites:
            g=O[site.doc]+site.index
            if g in A:raise ValueError('one complete joint effect at each actual source use')
            f=compile_jump(D,F0,range(D.n),site.context,lambda v:skeleton.run(v,primitives,provider,site.context),lambda v:panel.reward(site,v),W,O[site.doc],external=external+n)
            if any(not g<e<=O[site.doc+1]for e in f.ends()):raise ValueError('actual within-document causal jump')
            n+=f.records+1
            if record_cap is not None and n>record_cap:raise Refused('actual jump factor retention')
            W.charge(0,external+n,'residual_jump_panel');A[g]=f
        starts=tuple(sorted(A));out=[]
        # No O(raw length) inactive factor objects. Verify actual omitted
        # sites have deployed inactive guard, then jump by rank of next
        # eligible source site (including following externally reset doc).
        if len(A)!=O[-1]:
            for d,(a,b)in enumerate(zip(O,O[1:])):
                j=bisect_left(starts,a);p=a
                while p<b:
                    if j<len(starts)and starts[j]==p:j+=1;p+=1;continue
                    W.charge(1,external+n+len(starts),'residual_jump_inactive_certificate')
                    if inactive is None or not inactive(d,p-a):return JumpPanel((),O,False,n,'unlisted actual source use not certified inactive')
                    p+=1
        for j,i in enumerate(starts):
            f=A[i];d=None
            R=tuple(Jump(r.masks,r.lo,r.hi,bisect_left(starts,r.end))for r in f.rows)
            q=None if f.default is None else(f.default[0],f.default[1],bisect_left(starts,f.default[2]))
            z=JumpFactor(f.scope,R,q)
            if any(not j<e<=len(starts)for e in z.ends()):raise AssertionError('positive actual eligible-site jump')
            W.charge(1,external+n+len(starts)+len(out),'residual_jump_rank_compact');out.append(z)
            A.pop(i) # release old endpoint representation incrementally
        return JumpPanel(tuple(out),O,True,n+len(starts),'complete actual barrier eligible-site jump panel',starts)
    except(Refused,MemoryError,RecursionError)as e:return JumpPanel((),O,False,n,'resource partial jump panel: '+(str(e)or type(e).__name__))


def solve(D,P,old_cp,encode,fee_lower,bits0,W,incumbent=0,cp_cap=None,external=0):
    """Exact finite shared structural hole choices for actual encoded
    BARRIER semantics. Source local transition rectangles are complete;
    backward max jump DP upper relaxes tied choices independently at
    each possible launch. Incremental reverse-DAG propagation when a
    semantic variable domain shrinks; no candidate state replay per
    assignment. Actual whole physical encoder includes barrier policy,
    shadow resource and compatible old fallback separately measured.
    Selected decoded full all-use replay still required for acceptance.
    """
    if not P.complete:raise ValueError('complete actual barrier source jump panel')
    if type(old_cp)is not bytes or type(incumbent)is not int or type(bits0)is not int or bits0<0 or cp_cap is not None and cp_cap<len(old_cp):raise ValueError('actual CP/cap/ticks')
    A=P.factors;N=len(A);S=1<<bits0;fixed=external+P.records+5*N+sum(len(x)for x in D.D);best=incumbent;win=None;assignment=None;rawbest=None;up=incumbent;nodes=evals=0;globalU=None;complete=True;status='complete finite actual barrier source enclosure; decoded replay authority'
    try:W.charge(0,fixed,'residual_jump_index_preflight')
    except Refused:return Result(None,None,best,None,None,False,0,0,'resource partial before jump index')
    B=list(D.full);Z=[f.full for f in A];V=[None]*(N+1);V[N]=0;pred=defaultdict(lambda:array('Q'));by=[array('Q')for _ in range(D.n)]
    def fee():
        W.charge(sum(m.bit_count()for m in B),fixed,'residual_barrier_actual_price');n=fee_lower(D.decoded(tuple(B)))
        if type(n)is not int or n<0:raise ValueError('actual absolute physical lower bytes')
        return n,8*S*(n-len(old_cp))
    def test():
        nonlocal best,win,assignment,rawbest,up,evals
        x=D.assignment(B);cp=encode(x);evals+=1
        if cp is None:return
        if type(cp)is not bytes:raise ValueError('actual canonical barrier code')
        if cp_cap is not None and len(cp)>cp_cap:return
        n,_=fee()
        if n>len(cp):raise AssertionError('actual fee lower invalid')
        i=0;l=h=0
        while i<N:
            W.charge(1,fixed,'residual_actual_jump_path');q=A[i].exact(Z[i])
            if q is None:return
            a,b,i=q;l+=a;h+=b
        f=8*S*(len(cp)-len(old_cp));up=max(up,h-f)
        if l-f>best:best=l-f;win=cp;assignment=x;rawbest=(l,h)
    def split():
        J=[j for j,m in enumerate(B)if m&(m-1)]
        if not J:return None,None
        # Actual potential factor incidence, then domain cardinality.
        j=max(J,key=lambda j:(len(by[j]),B[j].bit_count(),-j));m=B[j]
        for i in sorted(by[j],key=lambda i:i):
            f=A[i];k=f.scope.index(j)
            for h in bits(Z[i]):
                W.charge(1,fixed,'residual_jump_semantic_split');a=f.rows[h].masks[k]&m
                if a and a!=m:return j,a
        a=0
        for k in list(bits(m))[:m.bit_count()//2]:a|=1<<k
        return j,a
    def propagate(j,m,depth):
        """Rooted monotone DAG change after domain shrink: recompute
        affected rows, then only predecessors of changed suffix upper.
        Actual reverse edges cover every offered jump destination.
        """
        R=[];Q=[];dirty=set();L=[]
        def add(i):
            if i not in dirty:dirty.add(i);heappush(Q,-i)
        for i in by[j]:
            f=A[i];z=f.F.restrict(Z[i],j,m,W,fixed+depth+len(R));
            # Sparse exact default complement depends on box counts,
            # even when explicit feasible row bitmask remains same.
            if z!=Z[i]:R.append((i,Z[i],z));Z[i]=z;add(i)
            elif f.default is not None:add(i)
        while Q:
            W.charge(1,fixed+depth+len(R)*3+len(L)*3+len(dirty),'residual_jump_dirty_suffix');i=-heappop(Q);dirty.remove(i);v=A[i].upper(Z[i],B,V,W,fixed+depth+len(R)*3+len(L)*3+len(dirty))
            if v==V[i]:continue
            L.append((i,V[i],v));V[i]=v
            for k in pred.get(i,()):W.charge(1,fixed+depth+len(R)*3+len(L)*3+len(dirty),'residual_jump_reverse_edge');add(k)
        return R,L
    def visit(depth=0):
        nonlocal nodes
        nodes+=1;W.charge(1,fixed+depth,'residual_barrier_search_node')
        if V[0] is None:return
        n,f=fee();v=V[0]-f
        if cp_cap is not None and n>cp_cap or v<=best:return
        j,m=split()
        if j is None:test();return
        old=B[j];C=[]
        for a in (m,old^m):
            B[j]=a;R,L=propagate(j,a,depth);u=None
            if V[0]is not None:
                n,f=fee()
                if cp_cap is None or n<=cp_cap:u=V[0]-f
            for i,x,y in reversed(L):V[i]=x
            for i,x,y in R:Z[i]=x
            if u is not None and u>best:C.append((u,a,R,L))
        B[j]=old;extra=sum(3*(len(R)+len(L))+3 for u,a,R,L in C);W.charge(0,fixed+depth+extra,'residual_jump_branch_patches')
        for u,a,R,L in sorted(C,key=lambda q:-q[0]):
            if u<=best:continue
            B[j]=a
            for i,x,y in R:Z[i]=y
            for i,x,y in L:V[i]=y
            try:visit(depth+extra)
            finally:
                for i,x,y in reversed(L):V[i]=x
                for i,x,y in R:Z[i]=x
                B[j]=old
    try:
        refs=0
        for i,f in enumerate(A):
            for e in f.ends():
                if not i<e<=N:raise ValueError('actual positive causal jump')
                pred[e].append(i);refs+=1
            for j in f.scope:
                if not 0<=j<D.n:raise ValueError('actual jump hole')
                by[j].append(i);refs+=1
            W.charge(1,fixed+refs,'residual_jump_reverse_index')
        fixed+=refs
        for i in range(N-1,-1,-1):V[i]=A[i].upper(Z[i],B,V,W,fixed)
        if V[0] is None:return Result(None,None,best,best,None,True,0,0,'no feasible actual barrier source path')
        _,f=fee();globalU=max(best,V[0]-f);visit()
    except(Refused,MemoryError,RecursionError)as e:complete=False;status='resource partial actual barrier search: '+(str(e)or type(e).__name__)
    return Result(win,assignment,best,max(up,best)if complete else None if globalU is None else max(up,best,globalU),rawbest,complete,nodes,evals,status)
