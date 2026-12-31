"""Exact content-addressed weighted segment transfers on causal Kernel.

Source SLP is independent of parameter candidates. Repeated equal
immutable event blocks and equal incoming full semantic states share
an actual transfer (out-state, ordered exact score). Guard DAG records
actual parameter reads of leaves and conjunction of traversed child
transfers. A guarded transfer is reusable under ANY later tied edit/menu
whose actual read responses agree, including newly changed topology.
No finite-state size requirement; learned variable-width states allowed.

Finite state/domain gives a named local-memo envelope, not a universal
speed guarantee. Optional guards/memo admitted by retained-name cap;
direct expansion exact if absent. Root external source resets explicit.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from types import MappingProxyType
from dynamic_edit_compiler import Menu,choose_route,ABSENT
from causal_transition_delta import Kernel,Score
from reward_transducer_search import Meter,Refuse

@dataclass(frozen=True)
class Leaf:
    event:object
@dataclass(frozen=True)
class Pair:
    left:int
    right:int
class Grammar:
    """Actual finite binary straight-line event program, no model edits.
    from_docs performs exact streaming dyadic interning; callers may
    offer another verified SLP (actual same-source event expansion).
    """
    def __init__(self,nodes,roots):
        self.nodes=tuple(nodes);self.roots=tuple(roots);L=[];H=[]
        for i,x in enumerate(self.nodes):
            if isinstance(x,Leaf):hash(x.event);l,h=1,0
            elif isinstance(x,Pair) and 0<=x.left<i and 0<=x.right<i:
                l=L[x.left]+L[x.right];h=1+max(H[x.left],H[x.right])
            else:raise ValueError('acyclic actual source SLP')
            L.append(l);H.append(h)
        if any(x is not None and not 0<=x<len(L)for x in self.roots):raise ValueError('actual doc roots')
        self.length=tuple(L);self.height=tuple(H);self.n=sum(0 if x is None else L[x]for x in self.roots)
        self.leaves=sum(isinstance(x,Leaf)for x in self.nodes);self.pairs=len(L)-self.leaves
        self.records=3*len(L)+len(self.roots) # actual named node/length/height/root entries
    @classmethod
    def from_docs(cls,docs,meter,external_records=0):
        D={};N=[];R=[]
        def add(x):
            meter.charge();q=D.get(x)
            if q is None:
                q=len(N);meter.charge(0,external_records+4*(q+1)+len(R));D[x]=q;N.append(x)
            return q
        start=meter.work
        for doc in docs:
            S=[]
            for e in doc:
                q=add(Leaf(e));h=0
                while S and S[-1][0]==h:
                    q=add(Pair(S.pop()[1],q));h+=1
                S.append((h,q))
                meter.charge(0,external_records+4*len(N)+len(R)+len(S))
            q=None
            for h,x in S:q=x if q is None else add(Pair(q,x))
            meter.charge(0,external_records+4*len(N)+len(R)+1);R.append(q)
        G=cls(N,R);G.setup_work=meter.work-start;return G
    def events(self,root):
        S=[]if root is None else[root]
        while S:
            x=self.nodes[S.pop()]
            if isinstance(x,Leaf):yield x.event
            else:S.append(x.right);S.append(x.left)
    def local_bound(self,state_count,step_work_upper,documents=None):
        """Named upper of unlimited per-candidate local memo route with
        certified finite canonical state count and one-step work upper.
        Includes eval invocations, leaf work, pair/terminal products;
        excludes source prep, menu/CP, payload/limbs/actual wall.
        """
        s=state_count;c=step_work_upper
        if type(s)is not int or s<1 or type(c)is not int or c<1:raise ValueError('certified positive named bounds')
        d=len(self.roots) if documents is None else documents
        records=s*len(self.nodes);calls=d+2*s*self.pairs
        work=calls+s*self.leaves*c+s*self.pairs+d
        return work,records

@dataclass(frozen=True)
class Guard:
    kind:int # 0 empty,1 actual read constraints,2 conjunction
    data:object
    bound:int # unfolded validation upper; actual shared memo may lower
    depth:int
@dataclass(frozen=True)
class Transfer:
    state:object
    weight:object
    guard:int|None
    work:int # actual equivalent direct named event+combine work

class Bank:
    """Optional persistent source transfer+guard bank. Stable Kernel/
    Grammar binding: no mutation of body, source event/equality, basis
    or hidden parameter accesses. Guard values from actual evaluations.
    """
    def __init__(self,G,K,cache_records):
        if cache_records<0:raise ValueError('named cache budget')
        self.G=G;self.K=K;self.cap=cache_records;self.guards=[Guard(0,(),0,0)];self.guard_ids={};self.transfers=defaultdict(dict);self.count=0;self.guard_records=0;self.transfer_records=0
    @property
    def records(self):return self.guard_records+self.transfer_records
    def room(self,n,run):return self.records+n<=self.cap and run.named()+n<=run.meter.records
    def leaf(self,reads,run):
        if reads is None:return None
        q=frozenset(reads)
        if not q:return 0
        key=(1,q);g=self.guard_ids.get(key)
        if g is not None:return g
        n=2+len(q)
        if not self.room(n,run):return None
        run.meter.charge(1,run.named()+n);g=len(self.guards);self.guards.append(Guard(1,q,1+len(q),1));self.guard_ids[key]=g;self.guard_records+=n;return g
    def join(self,a,b,run):
        if a is None or b is None:return None
        if a==b or b==0:return a
        if a==0:return b
        if a>b:a,b=b,a
        key=(2,(a,b));g=self.guard_ids.get(key)
        if g is not None:return g
        n=4
        if not self.room(n,run):return None
        A=self.guards[a];B=self.guards[b];run.meter.charge(1,run.named()+n);g=len(self.guards);self.guards.append(Guard(2,(a,b),1+A.bound+B.bound,1+max(A.depth,B.depth)));self.guard_ids[key]=g;self.guard_records+=n;return g
    def add(self,key,t,run):
        if t.guard is None:return
        V=self.transfers.get(key,{})
        run.meter.charge();q=V.get(t.guard)
        if q is not None:
            if q.state!=t.state or q.weight!=t.weight:raise AssertionError('same actual guard conflicts with purity')
            return
        n=1+int(not V)
        if not self.room(n,run):return
        run.meter.charge(1,run.named()+n);self.transfers[key][t.guard]=t;self.count+=1;self.transfer_records+=n
    def clear(self):
        self.guards=[Guard(0,(),0,0)];self.guard_ids.clear();self.transfers.clear();self.count=self.guard_records=self.transfer_records=0

class Run:
    """Streams one candidate score at a time, local exact memo plus
    optional cross-candidate guard validity masks. No global Cartesian
    state table; actual demanded (segment,incoming canonical state).
    """
    def __init__(self,B,menu,initial,meter,external_records=0):
        self.B=B;self.G=B.G;self.K=B.K;self.M=menu;self.initial=tuple(self.K.initial(s)for s in initial);self.meter=meter;self.external_records=external_records
        if len(self.initial)!=len(self.G.roots):raise ValueError('actual external document starts')
        self.local={};self.masks={0:menu.all};self.stat=defaultdict(int)
        meter.charge(0,self.named())
    def named(self):return self.external_records+self.G.records+self.B.records+self.M.records+len(self.local)+len(self.masks)
    def _mask(self,g):
        if g in self.masks:return self.masks[g]
        # Whole remaining guard mask upper admitted before traversal.
        # If not, exact single assignment check; no partial proof.
        if self.named()+len(self.B.guards)>self.meter.records:return None
        S=[(g,False)]
        while S:
            q,done=S.pop()
            if q in self.masks:continue
            z=self.B.guards[q]
            if z.kind==2 and not done:
                S.append((q,True));a,b=z.data
                if b not in self.masks:S.append((b,False))
                if a not in self.masks:S.append((a,False))
                continue
            self.meter.charge();self.stat['guard_mask_nodes']+=1
            if z.kind==1:
                m=self.M.all
                for k,v in z.data:self.meter.charge();m&=self.M.equal_mask(k,v)
            elif z.kind==2:a,b=z.data;m=self.masks[a]&self.masks[b]
            else:m=self.M.all
            self.masks[q]=m;self.meter.charge(0,self.named())
        return self.masks[g]
    def valid(self,g,i):
        m=self._mask(g)
        if m is not None:
            self.meter.charge();return bool(m&(1<<i))
        # Exact fallback on actual single candidate; avoids large menu
        # masks/visited sets. Pure conjunction can short-circuit.
        if self.named()+self.B.guards[g].depth+1>self.meter.records:return False # no cert; actual replay, never prune
        S=[g]
        while S:
            q=S.pop();self.meter.charge();z=self.B.guards[q]
            if z.kind==1:
                for k,v in z.data:
                    self.meter.charge()
                    if self.M.get(i,k)!=v:return False
            elif z.kind==2:S.extend(z.data)
        return True
    def _hit(self,b,t):
        self.stat['skipped']+=self.G.length[b];self.stat['saved_named']+=t.work
    def direct(self,b,s,i):
        M=self.K.M;w=M.unit;c=0
        if b is not None:
            for e in self.G.events(b):
                s,q,_,n=self.K.run(s,e,lambda k:self.M.get(i,k),self.meter)
                w=M.mul(w,q,self.meter);self.stat['steps']+=1;c+=n+1
        return Transfer(s,w,None,c)
    def eval(self,b,s,i,guarded=True):
        self.meter.charge();self.stat['segment_calls']+=1
        key=(b,s);x=self.local.get(key)
        if x is not None:self._hit(b,x);return x
        if guarded:
            # Each cache test is actual work; skip only when its worst
            # validation cost exceeds the direct minimum and no memoized
            # candidate mask exists. This is an *execution route deferral*,
            # not a semantic candidate exclusion.
            V=self.B.transfers.get(key,{})
            # Many alternate guards can cost more than direct replay.
            # Bound lookup count by direct minimum named event work;
            # if larger, defer all guard tests (no semantic exclusion).
            for t in V.values() if len(V)<=2*self.G.length[b] else ():
                self.meter.charge();self.stat['guard_tests']+=1
                if t.guard not in self.masks and self.B.guards[t.guard].bound>t.work:continue
                if self.valid(t.guard,i):
                    self._hit(b,t);self.stat['guard_hits']+=1;self.keep_local(key,t);return t
        x=self.G.nodes[b]
        if isinstance(x,Leaf):
            q=max(0,min(self.B.cap-self.B.records,self.meter.records-self.named())) if guarded else 0
            z,w,R,c=self.K.run(s,x.event,lambda k:self.M.get(i,k),self.meter,guarded,q)
            self.stat['steps']+=1;g=self.B.leaf(R,self) if guarded else None;t=Transfer(z,w,g,c+1)
        else:
            a=self.eval(x.left,s,i,guarded);d=self.eval(x.right,a.state,i,guarded);w=self.K.M.mul(a.weight,d.weight,self.meter)
            g=self.B.join(a.guard,d.guard,self) if guarded else None;t=Transfer(d.state,w,g,a.work+d.work)
        if guarded:self.B.add(key,t,self)
        self.keep_local(key,t);return t
    def keep_local(self,key,t):
        if key not in self.local and self.named()+1<=self.meter.records:
            self.local[key]=t;self.meter.charge(0,self.named())
    def choose(self,state_count=None,step_work_upper=None,quoted_costs=None,quoted_memory=None,route_memory_budget=None):
        """Actual measured route intervals or a certified finite-state
        structural named envelope. No fitted state-count assumption.
        Unknown general case -> direct. Explicit 'guarded' can exploit
        known repeated active states/transfer guards not covered by bound.
        """
        D=self.G.n*2+len(self.G.roots)
        if quoted_costs is not None:
            if quoted_memory is None:raise ValueError('route memory envelopes')
            c=choose_route(quoted_costs[0],quoted_costs[1],quoted_memory[0],quoted_memory[1],self.meter.records if route_memory_budget is None else route_memory_budget)
            if c=='refuse':raise Refuse('actual route memory envelope')
            return 'guarded'if c=='compiled'else'direct'
        if state_count is not None and step_work_upper is not None:
            work,records=self.G.local_bound(state_count,step_work_upper)
            if self.named()+records<=self.meter.records and work<=D:return 'local'
        return 'direct'
    def score(self,i,route='auto',state_count=None,step_work_upper=None,quoted_costs=None,quoted_memory=None,route_memory_budget=None):
        if not 0<=i<self.M.n:raise ValueError('offered candidate index')
        self.local.clear();start=self.meter.work;S0=dict(self.stat);M=self.K.M;w=M.unit;F0=[]
        if route=='auto':route=self.choose(state_count,step_work_upper,quoted_costs,quoted_memory,route_memory_budget)
        if route not in ('direct','local','guarded'):raise ValueError('route')
        try:
            for b,s in zip(self.G.roots,self.initial):
                if b is None:t=Transfer(s,M.unit,None,0)
                elif route=='direct':t=self.direct(b,s,i)
                else:t=self.eval(b,s,i,route=='guarded')
                w=M.mul(w,t.weight,self.meter);F0.append(t.state)
        except RecursionError as e:raise Refuse('reference segment recursion limit; direct expansion available')from e
        D={k:v-S0.get(k,0)for k,v in self.stat.items()}
        steps=D.get('steps',0);skipped=D.get('skipped',0)
        if steps+skipped!=self.G.n:raise AssertionError('actual segment expansion coverage')
        return Score(w,tuple(F0),steps,skipped,D.get('saved_named',0),route,self.meter.work-start,D)
    def scores(self,**kwargs):
        for i in range(self.M.n):yield i,self.score(i,**kwargs)
    def stats(self):
        return dict(self.stat,grammar_nodes=len(self.G.nodes),expanded_events=self.G.n,grammar_named=self.G.records,guard_named=self.B.guard_records,transfer_named=self.B.transfer_records,transfers=self.B.count,local_named=len(self.local),mask_named=len(self.masks),mask_payload_bytes=sum((v.bit_length()+7)//8 for v in self.masks.values()),menu_named=self.M.records,external_named=self.external_records)

class Hybrid:
    """Optional segment compiler on the incumbent's actual retained
    causal checkpoint blocks. Coalescent clean runs still use old range
    products; only dirty/divergent blocks demand new segment transfers.
    Built from same immutable Ledger source and same base/Menu. No
    second old scorer required. Grammar alignment is a representation
    choice, not a restriction on model state or operations.
    """
    def __init__(self,L,menu,meter,cache_records):
        if not L.retaining:raise Refuse('no retained checkpoint block cover; whole-doc segment/direct available')
        if dict(menu.base)!=dict(L.old):raise ValueError('same immutable incumbent cell binding')
        self.L=L;self.M=menu;self.ids=[];starts=[];n=0
        def docs():
            nonlocal n
            for d,V in enumerate(L.blocks):
                I=[]
                for B in V:
                    I.append(n);n+=1;starts.append(B.start)
                    yield (L.docs[d][j] for j in range(B.a,B.b))
                self.ids.append(tuple(I))
        ext=L.records+L.index_records
        G=Grammar.from_docs(docs(),meter,external_records=ext+menu.records);self.B=Bank(G,L.K,cache_records)
        self.R=Run(self.B,menu,starts,meter,external_records=ext+sum(map(len,self.ids)))
    def score(self,i,coalescence='auto',segment='guarded'):
        if not 0<=i<self.M.n:raise ValueError('actual offered candidate')
        if segment not in ('guarded','local','direct'):raise ValueError('segment route')
        R=self.R;R.local.clear();meter=R.meter;start=meter.work;S0=dict(R.stat)
        def block(d,j,s,E,m):
            if m is not meter:raise ValueError('one actual meter')
            b=R.G.roots[self.ids[d][j]]
            A=dict(R.stat);q=meter.work
            t=R.direct(b,s,i)if segment=='direct'else R.eval(b,s,i,segment=='guarded')
            D={k:v-A.get(k,0)for k,v in R.stat.items()}
            return Score(t.weight,(t.state,),D.get('steps',0),D.get('skipped',0),D.get('saved_named',0),segment,meter.work-q,D)
        z=self.L.score(self.M.edits[i],meter,coalescence,block)
        D={k:v-S0.get(k,0)for k,v in R.stat.items()}
        return Score(z.weight,z.finals,z.steps,z.skipped,z.saved_old_work,'hybrid '+z.route,meter.work-start,dict(z.details,segment_stats=D))
    def scores(self,**kw):
        for i in range(self.M.n):yield i,self.score(i,**kw)

