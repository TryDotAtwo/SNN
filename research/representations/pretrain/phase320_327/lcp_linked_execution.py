"""Exact reusable deterministic LCP enriched source trajectory.

Actual immutable public schedule/term DAG comes from latent_content_terms.
Pure public predicates and routing can be cached across candidate codes;
all-use operation edits replay only changed demanded rows and descendants.
Full owner term interpretation remains exact resource fallback. No source
learner, gold labels, stochastic approximation or deployment data in code.
"""
from collections import defaultdict,Counter
from collections.abc import Sequence
from array import array
from dataclasses import dataclass
from types import MappingProxyType
from heapq import heappush,heappop,heapify
from math import prod
from bisect import bisect_right
from time import perf_counter
import struct,sys
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_content_terms import check,deterministic,Interpretation,interpret

def work(D,n,kind):
    D.W.charge(n,kind=kind);D.L.charge(n)

class Vector(Sequence):
    """Immutable sparse substitution over an immutable baseline."""
    def __init__(self,B,D):
        self.B=B;self.D=MappingProxyType(dict(D))
    def __len__(self):return len(self.B)
    def __getitem__(self,i):
        if isinstance(i,slice):return tuple(self[j]for j in range(*i.indices(len(self))))
        if i<0:i+=len(self)
        if not 0<=i<len(self):raise IndexError(i)
        return self.D.get(i,self.B[i])
    def __iter__(self):
        for i,v in enumerate(self.B):yield self.D.get(i,v)

class PublicCodes:
    """Exact partial predicate bitsets only over actual distinct public
    source objects. A new Code can reuse any same Test, not merely the
    previous tree prefix. Bitsets are optional execution certificates.
    """
    def __init__(self,D):
        self.D=D;self.H=Arena(D.L);self.P=len(D.public)-1;self.words=(self.P+63)//64
        self.tests={};self.stats=Counter()
    def _ids(self,S):
        # Linear word scan, not repeated huge-integer lowbit extraction.
        for j,(x,)in enumerate(struct.iter_unpack("<Q",S.to_bytes(8*self.words,"little"))):
            while x:
                q=x&-x;x-=q;yield 64*j+q.bit_length()
    def _test(self,t,S):
        D=self.D;L=D.L;K,Y=self.tests.get(t,(0,0));work(D,3*self.words,"actual public predicate bitset")
        unknown=S&~K;H=Arena(L)
        try:
            H.add(3*self.words);T=bytearray((Y&S).to_bytes(8*self.words,"little"))
            for i in self._ids(unknown):
                v=D.public[i];work(D,1,"actual demanded public predicate")
                if t.apply(v.features,v.y,L):T[(i-1)//8]|=1<<((i-1)%8)
                self.stats["predicate_calls"]+=1
            T=int.from_bytes(T,"little")
            if t in self.tests:self.tests[t]=(K|S,Y|T)
            elif 1+2*self.words<=L.cells-L.live:
                self.H.add(1+2*self.words);self.tests[t]=(S,T)
            return T
        finally:H.close()
    def _direct(self,code):
        D=self.D;H=Arena(D.L)
        try:
            H.add(self.P+1);work(D,self.P,"actual complete direct public code")
            return (0,)+tuple(code.value(x.features,x.y,D.L)+1 for x in D.public[1:])
        finally:H.close()
    def labels(self,code):
        D=self.D;L=D.L;P=self.P
        # Integer limb budget is explicit; no guessed bitset cutoff.
        if not P:return (0,)
        if L.bits is not None and P>L.bits or P+1+self.words>L.cells-L.live:
            self.stats["direct_codes"]+=1
            return self._direct(code)
        H=Arena(L);pending={};heap=[];V=[0]*(P+1);done=0
        try:
            H.add(P+1+self.words)
            def add(x,S):
                nonlocal done
                if not S:return
                work(D,self.words,"actual decision DAG partition")
                if not x&1:
                    z=x//2+1
                    H.add(self.words)
                    try:
                        for i in self._ids(S):
                            work(D,1,"actual complete public label output")
                            if V[i]:raise AssertionError("actual disjoint public decision paths")
                            V[i]=z;done+=1
                    finally:H.drop(self.words)
                elif x in pending:pending[x]|=S
                else:H.add(2+self.words);pending[x]=S;heappush(heap,-x)
            add(code.root,(1<<P)-1)
            while heap:
                x=-heappop(heap);S=pending.pop(x);H.drop(2+self.words)
                n=code.nodes[x//2];U=self._test(n.test,S);add(n.no,S&~U);add(n.yes,U)
            if done!=P:raise AssertionError("actual complete public code partition")
            self.stats["bitset_codes"]+=1;return tuple(V)
        except Refused:
            # Optional bitset state dropped. All pure Test results
            # retained so far remain valid; no refunded work.
            H.close()
            if L.used>=L.work:raise
            self.stats["direct_codes"]+=1
            return self._direct(code)
        finally:H.close()
    def shed(self):self.tests.clear();self.H.close()
    close=shed

class Routes:
    """One physical route per exact actual structural+content call.
    Code/Router changes never change public type signatures or term DAG.
    """
    def __init__(self,D):
        self.D=D;self.H=Arena(D.L);self.sig=[];self.term=[];self.post=[];self.public=defaultdict(list);self.struct=defaultdict(list);self.memo={};self.MH=Arena(D.L);self.stats=Counter()
        I={}
        try:
            for j,t in enumerate(D.terms):
                D.L.charge(1+len(t.content));self.H.add(1)
                if t.op<0:self.term.append(-1);continue
                k=t.op,t.content;s=I.get(k)
                if s is None:
                    self.H.add(4+len(t.content)+len(set(t.content)))
                    s=len(self.sig);I[k]=s;self.sig.append(k);self.post.append([]);self.struct[t.op].append(s)
                    for p in set(t.content):self.public[p].append(s)
                self.H.add(1);self.post[s].append(j);self.term.append(s)
            self.sig=tuple(self.sig);self.term=tuple(self.term);self.post=tuple(tuple(x)for x in self.post)
        except BaseException:self.close();raise
    def resolve(self,M,V,s):
        op,K=self.sig[s];r=M.D.get(op)
        if r is None:return op
        k=tuple(V[K[j]]for j in r.args);m=r,M.inherit,k
        if m in self.memo:self.stats["route_cache_hits"]+=1;return self.memo[m]
        i=r.resolve(k,M.parents,self.D.L);self.stats["route_resolve"]+=1
        z=3+len(k)
        if z<=self.D.L.cells-self.D.L.live:self.MH.add(z);self.memo[m]=i
        return i
    def initial(self,M,V):return tuple(self.resolve(M,V,s)for s in range(len(self.sig)))
    def change(self,base,M,V0,V):
        if base.code==M.code and base.routers==M.routers and base.inherit==M.inherit:return ()
        D=self.D;H=Arena(D.L);dirty=set();R={}
        def put(s):
            if s not in dirty:H.add(1);dirty.add(s)
        try:
            work(D,len(V)+len(self.struct),"actual public and router comparison")
            for i,(a,b)in enumerate(zip(V0,V)):
                if a!=b:
                    work(D,1+len(self.public.get(i,())),"actual changed public content postings")
                    for s in self.public.get(i,()):put(s)
            for op,S in self.struct.items():
                a,b=base.D.get(op),M.D.get(op)
                if a!=b or a is not None and base.inherit!=M.inherit:
                    work(D,1+len(S),"actual changed router incidence")
                    for s in S:put(s)
            # Caller compares physical outputs to baseline.
            for s in sorted(dirty):R[s]=self.resolve(M,V,s)
            return tuple(R.items())
        finally:H.close()
    def shed(self):self.memo.clear();self.MH.close()
    def close(self):
        self.shed();self.sig=();self.term=();self.post=();self.public.clear();self.struct.clear();self.H.close()

def opkey(M,i):
    o=M.ops[i];return o,tuple(M.types[t].axes for t in (*o.inputs,o.output))

class OpPlan:
    """Compile physical deterministic table or exact coordinate digits
    from actual decoded Op. No flatten overflow in Python fallback."""
    def __init__(self,M,i,H):
        self.o=o=M.ops[i];self.dims=tuple(M.types[t].dim for t in o.inputs);self.out=M.types[o.output].dim
        self.kind=int(o.default is None);self.H=H
        if not self.kind:
            if len(o.default.terms)!=1 or any(len(r.terms)!=1 for _,r in o.rows):raise ValueError("actual deterministic typed op required")
            self.default=o.default.terms[0][0];self.rows=dict((k,r.terms[0][0])for k,r in o.rows);H.add(4+len(self.dims)+2*len(self.rows))
            self.coords=()
        else:
            T=tuple(M.types[t]for t in o.inputs);O=M.types[o.output];ends=[0]
            for t in T:ends.append(ends[-1]+len(t.axes))
            U=[]
            for q,k in zip(o.coords,O.axes):
                if q&1:U.append((-1,q//2,0,k))
                else:
                    p=q//2;a=bisect_right(ends,p)-1;b=p-ends[a];h=T[a].axes[b]
                    U.append((a,prod(T[a].axes[b+1:]),h,k))
            self.coords=tuple(U);H.add(4+len(self.dims)+4*len(U));self.rows={};self.default=0
    @property
    def visit_bound(self):return 1+len(self.dims)+len(self.coords)
    def apply(self,X):
        if len(X)!=len(self.dims)or any(not 0<=x<d for x,d in zip(X,self.dims)):raise ValueError("actual typed operand state")
        z=0
        if not self.kind:
            for x,d in zip(X,self.dims):z=z*d+x
            return self.rows.get(z,self.default)
        for a,s,h,k in self.coords:z=z*k+(s if a<0 else X[a]//s%h)
        return z

class Ops:
    def __init__(self,D,M):
        self.D=D;self.M=M;self.H=Arena(D.L);self.P={};self.stats=Counter()
    def apply(self,i,X):
        k=i;p=self.P.get(k)
        if p is None:
            o=self.M.ops[i];z=5+len(o.inputs)+2*len(o.rows)+4*len(o.coords)
            if z<=self.D.L.cells-self.D.L.live:
                p=OpPlan(self.M,i,self.H);self.H.add(1);self.P[k]=p
        if p is None:
            work(self.D,1+len(X)+len(self.M.ops[i].rows),"actual direct owner operation")
            self.stats["direct_calls"]+=1;return deterministic(self.M,i,X)
        work(self.D,p.visit_bound,"actual compiled deterministic operation")
        self.stats["compiled_calls"]+=1;return p.apply(X)
    def close(self):self.P.clear();self.H.close()

def offsets(M):
    O=[];n=0
    for t in M.types:O.append(n);n+=t.dim
    if n>1<<32:raise Refused("actual uint32 global typed color extent")
    return tuple(O)

class Evaluation:
    """Complete source trajectory; close releases named local payload.
    Sparse colors borrow the immutable Session baseline; no baseline
    commit while this result is consumed. Python process AS separate.
    """
    def __init__(self,S,M,V,R,C,H,stats):
        self.S=S;self.M=M;self.labels=V;self.routes=R;self.colors=C;self.H=H;self.stats=stats;self.valid=True;self.buffer=None;self.I=None;S.leases+=1
    def physical(self,i):
        s=self.S.routes.term[i];return -1 if s<0 else self.routes[s]
    def interpretation(self):
        if not self.valid or not self.S.valid:raise Refused("actual closed evaluation")
        if self.I is not None:return self.I
        D=self.S.D;self.H.add(len(D.terms)+sum(2+len(t.args)for t in D.terms if t.op>=0))
        C=tuple(self.colors);Q=tuple(None if t.op<0 else(self.physical(i),tuple(C[j]for j in t.args),C[i])for i,t in enumerate(D.terms))
        self.I=Interpretation(C,self.labels,Q);return self.I
    def trajectory(self):
        if not self.valid or not self.S.valid:raise Refused("actual closed evaluation")
        if self.buffer is not None:return self.buffer
        S=self.S;D=S.D;O=offsets(self.M);E=D.events
        if E is None or len(E)!=D.n:raise ValueError("actual complete retained event incidence")
        t=perf_counter();self.H.add(D.n)
        if isinstance(self.colors,Vector)and S.prepare_trajectory():
            # Same physical global offset mapping may shift after
            # type birth; patch every affected observed type, not just
            # changed local colors. Entire output copy is charged.
            A=set(i for i in self.colors.D if i in S.events_by_term)
            for ty,(a,b)in enumerate(zip(S.base_offsets,O)):
                if a!=b:A.update(S.observed_by_type.get(ty,()))
            touched=sum(len(S.events_by_term[i])for i in A)
            if touched<D.n:
                self.H.add(D.n);q=bytearray(S.base_buffer)
                for i in A:
                    z=O[D.terms[i].type]+self.colors[i]
                    for j in S.events_by_term[i]:struct.pack_into("<I",q,4*j,z)
                self.buffer=bytes(q);self.H.drop(D.n)
                self.stats.update(trajectory_route="patch",trajectory_patched_events=touched,trajectory_seconds=perf_counter()-t)
                work(D,D.n+touched,"actual full trajectory copy and patches")
                return self.buffer
        # Existing native complete colors can be gathered without
        # Python per-event tuple decoding. Optional same-law fallback.
        if S.native is not None and self.stats.get("route")=="native":
            try:
                self.buffer,st=S.native.trajectory(S,self.M,self.colors);self.stats.update(st,trajectory_route="native_gather",trajectory_seconds=perf_counter()-t);return self.buffer
            except Refused:self.stats["native_gather_refused"]=True
        # Full direct chronological gather from term colors; exact.
        q=array("I")
        if q.itemsize!=4:raise Refused("actual uint32 trajectory host ABI")
        for i in E:q.append(O[D.terms[i].type]+self.colors[i])
        if sys.byteorder!="little":q.byteswap()
        self.H.add(D.n);self.buffer=q.tobytes();self.H.drop(D.n)
        work(D,D.n,"actual full chronological trajectory gather")
        self.stats.update(trajectory_route="gather",trajectory_patched_events=D.n,trajectory_seconds=perf_counter()-t)
        return self.buffer
    def close(self):
        if self.valid:self.valid=False;self.S.leases-=1;self.buffer=None;self.I=None;self.H.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()

class Session:
    """Same owner sealed enriched DAG, one immutable baseline. A
    candidate can be accepted by constructing a new baseline session;
    no stale mutable candidate state is promoted silently.
    """
    def __init__(self,D,M,*,native=None):
        check(D,M);self.D=D;self.base=M;self.H=Arena(D.L);self.valid=False;self.codes=None;self.routes=None
        self.native=native;self.leases=0;self.groups={};self.group_cells={};self.base_buffer=None;self.events_by_term=None;self.observed_by_type=None;self.base_offsets=None
        t=perf_counter()
        P=Ops(D,M)
        try:
            self.codes=PublicCodes(D);self.routes=Routes(D);N=len(D.terms)
            self.base_labels=self.codes.labels(M.code);self.base_routes=self.routes.initial(M,self.base_labels)
            self.H.add(N+len(self.base_labels)+len(self.base_routes));self.base_colors=self.direct(M,self.base_routes,P)
            self.H.add(N+len(M.types))
            self.reverse=[[]for _ in D.terms];self.by_phys=defaultdict(list);self.max_state=[-1]*len(M.types)
            for i,z in enumerate(D.terms):
                self.max_state[z.type]=max(self.max_state[z.type],self.base_colors[i])
                if z.op>=0:
                    p=self.physical(self.base_routes,i);self.H.add(1);self.by_phys[p].append(i)
                for q in set(z.args):
                    if not 0<=q<i:raise AssertionError("actual causal term DAG")
                    self.H.add(1);self.reverse[q].append(i)
            self.reverse=tuple(tuple(x)for x in self.reverse);self.full_quote=sum(2+len(t.args)for t in D.terms)
            self.valid=True;self.prep_seconds=perf_counter()-t;self.prep_named=self.H.n+self.routes.H.n+self.codes.H.n
        except BaseException:self.close();raise
        finally:P.close()
    def physical(self,R,i):
        s=self.routes.term[i];return -1 if s<0 else R[s]
    def direct(self,M,R,P):
        D=self.D;C=[]
        for i,t in enumerate(D.terms):
            work(D,1+len(t.args),"actual direct content term")
            if t.op<0:z=M.prior.terms[0][0]
            else:z=P.apply(self.physical(R,i),tuple(C[j]for j in t.args))
            if not 0<=z<M.types[t.type].dim:raise ArithmeticError("actual typed result")
            C.append(z)
        return tuple(C)
    def _group(self,i):
        G=self.groups.get(i)
        if G is not None:return G
        D=self.D;A=self.by_phys.get(i,())
        # Complete worst named geometry for grouping each actual call
        # as a distinct demanded row. If unavailable, scan exact terms.
        cap=sum(3+len(D.terms[j].args)for j in A)
        if cap>D.L.cells-D.L.live:return None
        H=Arena(D.L);G={}
        try:
            for j in A:
                X=tuple(self.base_colors[k]for k in D.terms[j].args);work(D,1+len(X),"actual baseline demanded row incidence")
                q=G.get(X)
                if q is None:H.add(2+len(X));q=[self.base_colors[j],[]];G[X]=q
                elif q[0]!=self.base_colors[j]:raise AssertionError("actual tied deterministic row")
                H.add(1);q[1].append(j)
            self.H.add(H.n);self.groups[i]=G;self.group_cells[i]=H.n;return G
        finally:H.close()
    def seeds(self,M,R,P,H):
        D=self.D;A=set()
        def put(j):
            if j not in A:H.add(1);A.add(j)
        if M.prior!=self.base.prior:
            for j,t in enumerate(D.terms):
                if t.op<0:put(j)
        if isinstance(R,Vector):
            for s in R.D:
                for j in self.routes.post[s]:put(j)
        for i,J in self.by_phys.items():
            if i<len(M.ops)and opkey(self.base,i)==opkey(M,i):continue
            # Removed old physical ID cannot be retained by any actual
            # candidate route; route-change seeds already include it.
            if i>=len(M.ops):
                if any(self.physical(R,j)==i for j in J):raise ValueError("actual resolved physical op extent")
                continue
            G=self._group(i)
            if G is None:
                for j in J:
                    if self.physical(R,j)!=i:continue
                    X=tuple(self.base_colors[k]for k in D.terms[j].args)
                    if P.apply(i,X)!=self.base_colors[j]:put(j)
            else:
                for X,(z,J0)in G.items():
                    # When no route changed, the entire demanded row
                    # remains tied; otherwise actual retained occurrences.
                    if isinstance(R,Vector)and R.D:
                        work(D,len(J0),"actual retained physical row incidence")
                        J1=tuple(j for j in J0 if self.physical(R,j)==i)
                    else:J1=J0
                    if J1 and P.apply(i,X)!=z:
                        work(D,len(J1),"actual all-use row seed")
                        for j in J1:put(j)
        return A
    def dirty(self,M,R,P,seeds,H):
        D=self.D;queued=set(seeds);heap=list(seeds);heapify(heap);V={};visits=0;touched=0
        H.add(2*len(queued))
        while heap:
            i=heappop(heap);H.drop(1);t=D.terms[i];touched+=1;visits+=2+len(t.args)
            work(D,2+len(t.args),"actual topological dirty term")
            if t.op<0:z=M.prior.terms[0][0]
            else:z=P.apply(self.physical(R,i),tuple(V.get(j,self.base_colors[j])for j in t.args))
            if not 0<=z<M.types[t.type].dim:raise ArithmeticError("actual typed dirty output")
            if z==self.base_colors[i]:continue
            H.add(2);V[i]=z
            for j in self.reverse[i]:
                visits+=1;D.L.charge()
                if j not in queued:H.add(2);queued.add(j);heappush(heap,j)
            # Explicit bounded rental of named topological/edge path.
            # Not a wall-clock speed guarantee or exclusion.
            if visits>=self.full_quote and heap:raise Refused("actual dirty named rental exhausted")
        H.drop(len(queued));return V,dict(touched=touched,changed=len(V),dirty_visits=visits)
    def evaluate(self,M,*,route="auto"):
        if not self.valid:raise Refused("actual closed source session")
        check(self.D,M);D=self.D;L=D.L;t=perf_counter();H=Arena(L);P=Ops(D,M);Q=None
        if route not in ("auto","direct","dirty","native","native_dirty","owner"):raise ValueError("actual executor route")
        try:
            # Owner pure fallback includes complete code/route evaluation.
            if route=="owner":
                I=interpret(D,M);H.add(len(I.colors)+len(I.labels));R=tuple(I.calls[J[0]][0]for J in self.routes.post);H.add(len(R))
                return Evaluation(self,M,I.labels,R,I.colors,H,dict(route="owner",seconds=perf_counter()-t))
            V=self.base_labels if M.code==self.base.code else self.codes.labels(M.code);H.add(len(V))
            delta={s:i for s,i in self.routes.change(self.base,M,self.base_labels,V)if i!=self.base_routes[s]}
            H.add(2*len(delta));R=Vector(self.base_routes,delta);stats=dict(changed_public=sum(a!=b for a,b in zip(V,self.base_labels)),changed_route_signatures=len(delta))
            valid=all(z<M.types[i].dim for i,z in enumerate(self.max_state));S=None
            if route in ("auto","dirty","native_dirty")and valid:
                T=Arena(L)
                try:
                    S=self.seeds(M,R,P,T);stats["seeds"]=len(S)
                    # Every seeded node must be visited. If ALL source
                    # nodes seeded, direct topological scan removes heap.
                    if len(S)<len(D.terms)or route in ("dirty","native_dirty"):
                        if route=="native_dirty"and self.native is not None:
                            try:d,st=self.native.delta(self,M,R,S);stats.update(st,route="native_dirty")
                            except Refused:
                                stats["native_dirty_refused"]=True;d=None
                        else:d,st=self.dirty(M,R,P,S,T);stats.update(st,route="dirty")
                        if d is not None:H.add(2*len(d));Q=Vector(self.base_colors,d)
                except Refused:stats["dirty_refused"]=True
                finally:T.close()
            if Q is None:
                H.add(len(D.terms))
                if route in ("native","native_dirty","auto")and self.native is not None:
                    try:Q,N=self.native.colors(self,M,R);stats.update(N,route="native")
                    except Refused:Q=self.direct(M,R,P);stats.update(route="direct",native_refused=True)
                else:Q=self.direct(M,R,P);stats.update(route="direct")
            stats.update(P.stats,seconds=perf_counter()-t,complete=True)
            return Evaluation(self,M,V,R,Q,H,stats)
        except Refused:
            H.close();P.close()
            # Retained optional pure caches can be dropped before
            # exact owner interpretation, with original work sunk.
            self.codes.shed();self.routes.shed()
            for n in self.group_cells.values():self.H.drop(n)
            self.group_cells.clear();self.groups.clear()
            if route=="owner":raise
            H=Arena(L)
            try:
                I=interpret(D,M);R=tuple(I.calls[J[0]][0]for J in self.routes.post)
                H.add(len(I.colors)+len(I.labels)+len(R))
                return Evaluation(self,M,I.labels,R,I.colors,H,dict(route="owner_fallback",seconds=perf_counter()-t,complete=True))
            except BaseException:H.close();raise
        except BaseException:H.close();raise
        finally:P.close()
    def prepare_trajectory(self):
        if self.base_buffer is not None:return True
        D=self.D;E=D.events
        if E is None:return False
        # Exact named upper for output + source posting IDs; if no
        # room, direct gather is the unchanged full fallback.
        need=3*len(E)+2*min(len(E),len(D.terms))
        if need>D.L.cells-D.L.live:return False
        H=Arena(D.L)
        try:
            O=offsets(self.base);P=defaultdict(list);T=defaultdict(list);q=array("I")
            if q.itemsize!=4:return False
            H.add(need)
            for j,i in enumerate(E):
                P[i].append(j);q.append(O[D.terms[i].type]+self.base_colors[i])
            for i in P:T[D.terms[i].type].append(i)
            if sys.byteorder!="little":q.byteswap()
            b=q.tobytes();work(D,len(E),"actual baseline trajectory postings")
            self.H.add(2*len(E)+2*len(P));self.base_buffer=b;self.events_by_term=P;self.observed_by_type=T;self.base_offsets=O;return True
        except Refused:return False
        finally:H.close()
    def close(self):
        if self.leases:raise RuntimeError("actual candidate result still owns source session")
        self.valid=False
        if self.native is not None and hasattr(self.native,"detach"):self.native.detach(self)
        if self.codes is not None:self.codes.close()
        if self.routes is not None:self.routes.close()
        self.groups.clear();self.base_buffer=None;self.events_by_term=None;self.observed_by_type=None
        self.base_colors=();self.base_routes=();self.base_labels=();self.reverse=();self.by_phys={};self.H.close()
    def receipt(self):
        return dict(prep_seconds=self.prep_seconds,retained_named=self.H.n+self.routes.H.n+self.routes.MH.n+self.codes.H.n,
            terms=len(self.D.terms),public=len(self.D.public)-1,signatures=len(self.routes.sig),edges=sum(map(len,self.reverse)),
            groups=len(self.groups),predicate=self.codes.stats,router=self.routes.stats,scope="actual same public structure, no raw replay")

def evaluate(D,M,*,session=None,route="auto"):
    """General exact owner fallback if optional source plan refuses.
    A supplied session is borrowed; caller closes its Evaluation.
    """
    if session is not None:
        if session.D is not D:raise ValueError("actual same enriched source")
        return session.evaluate(M,route=route)
    return interpret(D,M)
