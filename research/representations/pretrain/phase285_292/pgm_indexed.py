"""Exact indexed direct PGM1 event executor + causal dependency patches.

Owner Program/Memory laws, no new CP, no source IO. Point and complete
range dependencies include absent keys and future matching phantom rows.
Baseline journal and candidate divergence avoid full immutable snapshots.
Resource refusal is not semantic inactive; a failed mutable transaction
invalidates the engine. Caller uses actual immutable source tape fallback.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from contextlib import contextmanager
from persistent_incidence_memory import Graph,_alias,_residue
from persistent_graph_program import _Inactive,_live_ref
from recurrent_raw_context import MemoryKeys,Snapshot
from rooted_pattern_contract import Ring,_factor,_insert,_join
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from causal_native_package import index
from time import monotonic


def limbs(v):
    if v is None:return 1
    if type(v) is int:return 1+(v.bit_length()+7)//8
    if type(v) is bytes:return 1+len(v)
    if type(v) is str:return 1+len(v)
    if type(v) is tuple:return 1+sum(map(limbs,v))
    raise TypeError("actual logical slot payload")

def tags(k,v):
    # Derived complete range index. The key itself, including exact ordered
    # ports, is never hashed into a lossy semantic identifier.
    t=k[0]
    if t=="v":return (("v",),("vt",v))
    if t=="l":return (("l",),("lv",v))
    if t=="k":return (("k",),("kh",v))
    if t=="e":
        r,p=k[1:];return (("e",),("er",r))+tuple(("ep",r,j,x)for j,x in enumerate(p))+tuple(("ev",x)for x in sorted(set(p)))
    if t in ("nv","nh"):return ()
    raise ValueError("actual logical state slot")

def entry_cells(k,v):
    return 0 if v is None else limbs(k)+limbs(v)+sum(2+limbs(t)for t in tags(k,v))

@dataclass(frozen=True)
class Certificate:
    points:frozenset
    ranges:frozenset
    @property
    def cells(self):return 2+sum(map(limbs,self.points))+sum(map(limbs,self.ranges))

@dataclass(frozen=True)
class Patch:
    dependency:Certificate
    changes:tuple # actual (slot,old,new), old/new None=absence
    active:bool
    @property
    def cells(self):return self.dependency.cells+sum(1+limbs(k)+limbs(a)+limbs(b)for k,a,b in self.changes)+1

class Recorder:
    def __init__(self,L,capture):
        self.A=Arena(L);self.capture=capture;self.points=set();self.ranges=set();self.before={};self.undo=None
    def point(self,k):
        if self.capture and k not in self.points:self.A.add(limbs(k));self.points.add(k)
    def region(self,r):
        if self.capture and r not in self.ranges:self.A.add(limbs(r));self.ranges.add(r)
    def write(self,k,old):
        self.point(k)
        if self.capture and k not in self.before:self.A.add(limbs(k)+limbs(old));self.before[k]=old
        if self.undo is not None and k not in self.undo:self.A.add(limbs(k)+limbs(old));self.undo[k]=old
    def begin(self):
        if self.undo is not None:raise AssertionError("one actual semantic transaction")
        self.undo={}
    def end(self):
        if self.undo is None:raise AssertionError("actual semantic transaction")
        self.A.drop(sum(limbs(k)+limbs(v)for k,v in self.undo.items()));self.undo=None
    def close(self):self.A.close();self.points.clear();self.ranges.clear();self.before.clear();self.undo=None

class Store:
    """Indexed mutable logical slots, complete exact range membership.
    Named counts cover represented logical keys, payloads and posting rows,
    not actual allocator/AS. Mutation never claims recovery on refusal.
    """
    def __init__(self,L):
        self.L=L;self.A=Arena(L);self.D={};self.I={};self.R=None;self.valid=True
        try:self._put(("nv",),0);self._put(("nh",),0)
        except BaseException:self.close();raise
    def _check(self):
        if not self.valid:raise ValueError("actual invalid mutable memory")
    def get(self,k):
        self._check();self.L.charge()
        if self.R is not None:self.R.point(k)
        return self.D.get(k)
    def size(self,r):
        self._check();self.L.charge()
        if self.R is not None:self.R.region(r)
        return len(self.I.get(r,()))
    @contextmanager
    def keys(self,r):
        # Stable snapshot while consumer may modify same range. Complete
        # range, not just returned keys, is a dependency.
        self._check();self.L.charge()
        if self.R is not None:self.R.region(r)
        Q=self.I.get(r,());n=len(Q);self.L.take(n)
        try:yield tuple(Q)
        finally:self.L.release(n)
    def _put(self,k,v):
        self._check()
        a=self.D.get(k)
        if a==v:return
        old=tags(k,a)if a is not None else ();new=tags(k,v)if v is not None else ()
        self.L.charge(1+len(old)+len(new));grow=entry_cells(k,v)-entry_cells(k,a)
        if grow>0:self.A.add(grow)
        # All ownership failures beyond here invalidate entire Store.
        try:
            for r in old:
                S=self.I[r];S.remove(k)
                if not S:del self.I[r]
            if v is None:del self.D[k]
            else:
                self.D[k]=v
                for r in new:self.I.setdefault(r,set()).add(k)
            if grow<0:self.A.drop(-grow)
        except BaseException:self.valid=False;raise
    def put(self,k,v):
        self._check()
        if self.R is not None:self.R.write(k,self.D.get(k))
        self._put(k,v)
    def start(self,capture=True):
        self._check()
        if self.R is not None:raise ValueError("exclusive actual operation recorder")
        self.R=Recorder(self.L,capture)
    def finish(self,active,keep=True):
        self._check();R=self.R
        if R is None or R.undo is not None:raise AssertionError("actual completed operation")
        try:
            if keep:R.A.add(3+sum(map(limbs,R.points))+sum(map(limbs,R.ranges))+sum(1+limbs(k)+limbs(a)+limbs(self.D.get(k))for k,a in R.before.items()if a!=self.D.get(k)))
            q=Patch(Certificate(frozenset(R.points),frozenset(R.ranges)),tuple((k,a,self.D.get(k))for k,a in R.before.items()if a!=self.D.get(k)),active) if keep else None
            return q
        finally:R.close();self.R=None
    def abort(self):
        self.valid=False
        if self.R is not None:self.R.close();self.R=None
    def rollback_template(self):
        # Restore template only; raw argument births and public fresh-ID
        # reservation precede this transaction in the OWNER law.
        R=self.R
        if R is None or R.undo is None:raise AssertionError("actual inactive transaction")
        for k,v in R.undo.items():self._put(k,v)
        R.end()
    def apply(self,P,check=True):
        self._check()
        if self.R is not None:raise ValueError("actual immutable patch replay")
        try:
            # Verify old values before any write (point dependency holds).
            if check and any(self.get(k)!=a for k,a,b in P.changes):raise AssertionError("actual patch precondition")
            for k,a,b in P.changes:self._put(k,b)
        except BaseException:self.abort();raise
    def close(self):
        self.abort();self.D.clear();self.I.clear();self.A.close()

class Machine:
    def __init__(self,K,L,keys):
        if not isinstance(K,MemoryKeys):raise ValueError("actual decoded memory program")
        self.K=K;self.L=L;self.keys=keys;self.S=Store(L);self.n=0
        self.stats=Counter();self.P=K.program
    def _vertex(self,h):
        if h is None:raise _Inactive()
        v=self.S.get(("l",h))
        if v is None:raise _Inactive()
        return v
    def _handle(self,v):
        with self.S.keys(("lv",v))as Q:
            if len(Q)>1:raise AssertionError("actual public boundary injection")
            return Q[0][1] if Q else None
    def _fresh(self,h,t):
        S=self.S;v=S.get(("nv",))
        if S.get(("l",h)) is not None or S.get(("v",v)) is not None:raise _Inactive()
        S.put(("nv",),v+1);S.put(("v",v),t);S.put(("l",h),v)
    def _new_public(self,t,key):
        S=self.S;h=S.get(("nh",));S.put(("nh",),h+1);self._fresh(h,t);S.put(("k",key),h);return h
    def _edge(self,r,p,c):
        S=self.S;R=Ring(self.L);k=("e",r,p);z=R.add(S.get(k)or 0,c)
        S.put(k,z if z else None)
    @contextmanager
    def _incident(self,V):
        # Complete union of actual edge incidences, arbitrary arity.
        A=Arena(self.L);D=set()
        try:
            for v in V:
                with self.S.keys(("ev",v))as Q:
                    for k in Q:
                        self.L.charge()
                        if k not in D:A.add(limbs(k));D.add(k)
            yield D
        finally:A.close()
    def _remap_keys(self,h,new):
        if h==new:return
        with self.S.keys(("kh",h))as Q:
            for k in Q:self.S.put(k,new)
    def _merge(self,H):
        S=self.S;X=set(H);h=H[0];A={x:self._vertex(x)for x in X}
        # Graph.transport iterates sorted old live handles and chooses
        # first old V as actual vertex representative. Public h is H[0].
        w=A[min(X)];F={v:w for x,v in A.items()if v!=w}
        L=self.L
        with self._incident(F)as E:
            # Remove all affected old occurrences before adding outputs;
            # otherwise a newly inserted destination could be visited as old.
            Q={};B=Arena(L)
            try:
                for k in E:
                    c=S.get(k);r,p=k[1:];z=tuple(F.get(v,v)for v in p)
                    a=(r,z);old=Q.get(a,0);new=Ring(L).add(old,c)
                    B.add(max(0,limbs(new)-limbs(old))+(limbs(a)+1 if a not in Q else 0));Q[a]=new
                    S.put(k,None)
                for (r,p),c in Q.items():self._edge(r,p,c)
            finally:B.close()
        for x,v in A.items():
            if v!=w:S.put(("v",v),None)
            if x!=h:S.put(("l",x),None);self._remap_keys(x,h)
        S.put(("l",h),w)
    def _retire(self,h,delete):
        S=self.S;v=self._vertex(h)
        if delete:
            with S.keys(("ev",v))as Q:
                for k in Q:S.put(k,None)
            S.put(("v",v),None)
        S.put(("l",h),None);self._remap_keys(h,None)
    def _rewrite(self,op,H):
        S=self.S;L=self.L;V=tuple(self._vertex(h)for h in H);E=set();A=Arena(L);Q={};R=Ring(L)
        def add_region(r):
            with S.keys(r)as K:
                for k in K:
                    L.charge()
                    if k not in E:A.add(limbs(k));E.add(k)
        try:
            if not op.keep:add_region(("e",))
            else:
                # Necessary complete candidate index per rule, first-match
                # still evaluated on actual full ordered profile.
                for r in op.rules:
                    C=(("er",r.source),)+tuple(("ep",r.source,t.port,V[t.value])for t in r.tests if t.kind==0)
                    add_region(min(C,key=S.size))
            for k in E:
                r,p=k[1:];c=S.get(k);Z={};q=[]
                for v in p:
                    h=self._handle(v);q.append(h if h is not None else Z.setdefault(v,-1-len(Z)))
                for s,w in op.outputs(self.P.spec,r,tuple(q),H,L):
                    a=s.route,tuple(p[t.index]if t.kind==0 else V[t.index]for t in s.ports);old=Q.get(a,0);new=R.add(old,R.mul(c,w))
                    A.add(max(0,limbs(new)-limbs(old))+(limbs(a)+1 if a not in Q else 0));Q[a]=new
                S.put(k,None)
            for (r,p),c in Q.items():self._edge(r,p,c)
        finally:A.close()
    def observe(self,P,bindings=()):
        """Actual owner count; complete candidate edge incidence ranges,
        exact alias+type tests and positive natural join. Isolated free
        variables sum as independent scalar cardinality, no domain rows."""
        self.P.spec.check_pattern(P);S=self.S;L=self.L;R=Ring(L,self.P.modulus);D={v:self._vertex(h)for v,h in bindings};F=[];X=None;I=set();z=1;A=Arena(L)
        try:
            for v,w in D.items():
                t=P.types[index(v,len(P.types))]
                if t is not None and S.get(("v",w))!=t:return 0
            for e in P.edges:
                scope=tuple(sorted({v for j,v in e.links}));I.update(scope);B=_factor(scope,L);F.append(B)
                C=(("er",e.route),)+tuple(("ep",e.route,j,D[v])for j,v in e.links if v in D)
                with S.keys(min(C,key=S.size))as Q:
                    for k in Q:
                        L.charge(1+len(e.links));p=k[2];c=S.get(k)
                        if e.alias is not None and _alias(p)!=e.alias:continue
                        U={};ok=True
                        for j,v in e.links:
                            w=p[j];t=P.types[v]
                            if(v in D and D[v]!=w)or(t is not None and S.get(("v",w))!=t)or(v in U and U[v]!=w):ok=False;break
                            U[v]=w
                        if ok:_insert(B,tuple(U[v]for v in scope),_residue(R,c),R)
            for v,t in enumerate(P.types):
                if v in I or v in D:continue
                n=S.size(("v",)if t is None else ("vt",t));z=R.mul(z,_residue(R,n))
                if not z:return 0
            X=_join(F,(),R);return R.mul(z,X.rows.get((),0))
        finally:
            if X is not None:X.close()
            for x in F:x.close()
            A.close()
    def _guard(self,g,U):
        n=self.observe(self.P.patterns[g.observer],tuple((v,_live_ref(U,r))for v,r in g.bindings))
        return (n==g.value,n!=g.value,n<=g.value,n>=g.value)[g.compare]
    def consume(self,route,known,keep=True):
        """Known are actual precompiled typed raw-key IDs, in event order.
        Store remains valid only on complete success or semantic inactive."""
        P=self.P;L=self.L;S=self.S;T=P.templates[index(self.K.routes[index(route,len(self.K.routes))],len(P.templates))];S.start(keep)
        try:
            U=[]
            if len(known)!=len(T.arg_types):raise ValueError("actual event port extent")
            for i,t in zip(known,T.arg_types):
                if self.keys[index(i,len(self.keys))][0]!=t:raise ValueError("actual typed event key")
                h=S.get(("k",i))
                if h is None:h=self._new_public(t,i)
                U.append(h)
            if T.fresh_count:
                nh=S.get(("nh",));N=range(nh,nh+T.fresh_count);S.put(("nh",),nh+T.fresh_count)
            else:N=()
            S.R.begin();j=0;active=True
            try:
                for s in T.steps:
                    L.charge(1+len(s.refs)+len(s.guards))
                    if not all(self._guard(g,U)for g in s.guards):continue
                    t,a=s.tag,s.args;H=tuple(_live_ref(U,r)for r in s.refs)
                    if t==0:
                        h=N[j];j+=1;self._fresh(h,a[0]);U.append(h)
                    elif t==1:self._edge(a[0],tuple(self._vertex(h)for h in H),a[2])
                    elif t==2:
                        self._merge(H);X=set(H);U=[H[0]if h in X else h for h in U]
                    elif t in (3,4):
                        h=H[0];self._retire(h,t==4);U=[None if x==h else x for x in U]
                    elif t==5:self._rewrite(P.rewrites[a[0]],H)
                    else:raise AssertionError("actual decoded operation")
                for r in T.outputs:_live_ref(U,r)
                S.R.end()
            except _Inactive:
                S.rollback_template();active=False
            q=S.finish(active,keep);self.n+=1;self.stats["active" if active else "inactive"]+=1;L.charge(0);return q
        except BaseException:S.abort();raise
    def replay(self,q):
        self.S.apply(q);self.n+=1;self.stats["active" if q.active else "inactive"]+=1
    def graph(self):
        self.S._check();D=self.S.D;A=Arena(self.L)
        try:
            A.add(sum(entry_cells(k,v)for k,v in D.items()));return Graph(self.P.spec,tuple(sorted((k[1],v)for k,v in D.items()if k[0]=="v")),tuple(sorted((k[1],v)for k,v in D.items()if k[0]=="l")),tuple(sorted(((k[1],k[2]),v)for k,v in D.items()if k[0]=="e")),D["nv",])
        finally:A.close()
    def snapshot(self,schema,token):
        G=self.graph();D=self.S.D
        return Snapshot(schema,token,G,tuple(sorted((self.keys[k[1]],v)for k,v in D.items()if k[0]=="k")),D["nh",],self.n,tuple(sorted(self.stats.items())))
    def close(self):self.S.close()

class Divergence:
    """Exact logical disagreement set + region membership union from
    BOTH stores. No probabilistic hash equality or whole-state scan."""
    def __init__(self,L):self.A=Arena(L);self.L=L;self.D={};self.C=Counter()
    def _drop(self,k):
        q=self.D.pop(k,None)
        if q is None:return
        for r in q:
            self.C[r]-=1
            if not self.C[r]:del self.C[r]
        self.A.drop(limbs(k)+sum(1+limbs(r)for r in q)+1)
    def update(self,B,V,keys):
        for k in keys:
            self.L.charge();a=B(k);b=V.D.get(k);self._drop(k)
            if a==b:continue
            q=frozenset((tags(k,a)if a is not None else ())+ (tags(k,b)if b is not None else ()))
            self.A.add(limbs(k)+sum(1+limbs(r)for r in q)+1);self.D[k]=q
            for r in q:self.C[r]+=1
    def clean(self,C):
        self.L.charge(len(C.points)+len(C.ranges)+1)
        return self.D.keys().isdisjoint(C.points) and self.C.keys().isdisjoint(C.ranges)
    def close(self):self.A.close();self.D.clear();self.C.clear()

