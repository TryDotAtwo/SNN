"""Causal chronological raw-role adapter for persistent recurrent PGM.

Uses actual decoded Grammar/SpanBank and Schema ports on complete PRIOR
canonical blocks in true byte order, not sorted row-set order. No gold
facts or answer labels in event/operation acquisition. Raw witness
renderer/storage remains unchanged; recurrent graph only supplies keys.
Outer actual proper query/answer law and full tariff remain owner duties.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from dynamic_clause_memory import RawContext,Execution
from context_key_graph import Schema
from contextual_join_recipe import ContextView,ContextRecipe,KeyRef
from latent_rule_provenance import Arena
from linear_key_operation import _pack
from joint_latent_parse import Refused
from persistent_incidence_memory import Summary,Graph,fresh,Spec
from persistent_incidence_rewrite import Rewrite,Rule,Test,Shape,Port
from persistent_graph_program import Program,Template,Step
from rooted_pattern_contract import Pattern,Edge

class _PrefixContext(RawContext):
    """Already observed immutable prior field, but all current-field
    raw accesses are certified within the committed event prefix. Avoid
    repeated full prefix byte copying; earlier Ref reads are validated."""
    def __init__(self,G,fields,writer):super().__init__(G,fields);self.writer=writer;self.cutoff=0
    def descriptor(self,w):
        j,a,b,z=super().descriptor(w)
        if j==self.writer and b>self.cutoff:raise ValueError("actual causal completed prefix extent")
        return j,a,b,z
    def raw(self,j,a,b,L,max_output):
        if j==self.writer and b>self.cutoff:raise ValueError("actual causal prefix read")
        return super().raw(j,a,b,L,max_output)

@dataclass(frozen=True)
class Event:
    route:int
    values:tuple # actual namespace/raw bytes in ordered schema ports

def events(S,fields,L,max_output=None):
    """Every event emitted after complete observed canonical block and
    actual delimiter (or observed STOP). Canonical parse of each PRIOR
    field is explicit; no claim that arbitrary tokenizer boundaries are
    known before its field STOP. Ref execution receives only earlier
    fields plus current observed prefix, never future query/answer.
    """
    A=tuple(fields)
    if tuple(j for j,w in A)!=tuple(sorted(set(j for j,w in A)))or any(j>=S.target_field for j,w in A):raise ValueError("actual strictly prior source chronology")
    G=S.G;R={r.key:i for i,r in enumerate(S.routes)};prior=[]
    for j,w in A:
        L.charge(len(w)+1);p=0;ids=G.source_delims if j==0 else G.query_delims
        C=_PrefixContext(G,tuple(prior)+((j,w),),j);X=Execution(S.bank,C)
        for b,d in G.blocks(w,bool(j)):
            L.charge(1+len(b)*len(G.templates));t,c=G.parse(b);a=p;z=p+len(b)
            if w[a:z]!=b:raise ValueError("actual chronological block bytes")
            if d:
                q=G.tok.words[ids[index(d-1,len(ids))]]
                if not w.startswith(q,z):raise ValueError("actual delimiter extent")
                p=z+len(q)
            else:
                p=z
                if p!=len(w):raise ValueError("actual final field STOP")
            k=R.get((j,t))
            if k is None:continue
            # Ref validation already ensures strict prior field reads.
            C.cutoff=p;row=(u(j)+u(a)+u(z),u(d))
            yield Event(k,tuple(P.ref.value(row,X,L,max_output)for P in S.routes[k].ports))
        if p!=len(w):raise ValueError("actual full canonical event extent")
        prior.append((j,w))

@dataclass(frozen=True)
class Read:
    pattern:int
    variables:tuple
    def __post_init__(self):
        if type(self.pattern)is not int or self.pattern<0 or type(self.variables)is not tuple or tuple(sorted(set(self.variables)))!=self.variables or any(type(v)is not int or v<0 for v in self.variables):raise ValueError("actual recurrent rooted observer binding")
    def wire(self):return u(self.pattern)+u(len(self.variables))+b"".join(map(u,self.variables))
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple(R.uint()for _ in range(R.uint())))

@dataclass(frozen=True)
class MemoryKeys:
    """Actual equality is packed BYTE equality across group readouts;
    equal dimensions required externally if vector equality intended.
    Fallback bytes are explicitly part of the actual key law."""
    schema:Schema
    program:Program
    routes:tuple # actual schema route -> physical shared template
    groups:tuple # (physical key group, actual Read tuple, absent-key bytes)
    def __post_init__(self):
        # Raw event routes are an exact typed prefix; learned internal
        # relations may follow, and are NEVER emitted by the raw provider.
        if not isinstance(self.schema,Schema)or not isinstance(self.program,Program)or self.program.spec.ports[:len(self.schema.routes)]!=Spec.from_schema(self.schema).ports or type(self.routes)is not tuple or len(self.routes)!=len(self.schema.routes)or type(self.groups)is not tuple:raise ValueError("actual same typed recurrent source schema")
        for r,j in zip(self.schema.routes,self.routes):
            T=self.program.templates[index(j,len(self.program.templates))]
            if T.arg_types!=tuple(p.namespace for p in r.ports):raise ValueError("actual event argument type")
        old=-1
        for g,R,f in self.groups:
            if type(g)is not int or g<=old or type(R)is not tuple or any(not isinstance(a,Read)for a in R)or type(f)is not bytes:raise ValueError("actual recurrent group readout")
            old=g
            for a in R:
                P=self.program.patterns[index(a.pattern,len(self.program.patterns))]
                for v in a.variables:index(v,len(P.types))
    def outputs(self,g):
        for h,R,f in self.groups:
            if h==g:return R
        raise ValueError("actual physical recurrent key group")
    def fallback(self,g):
        for h,R,f in self.groups:
            if h==g:return f
        raise ValueError("actual physical recurrent key group")
    def key(self,M,h,g,L):
        R=self.outputs(g);A=tuple(self.program.observe(M,r.pattern,L,{v:h for v in r.variables})for r in R)
        if self.program.modulus is None:return u(len(A))+b"".join(map(u,A))
        return _pack(A,self.program.modulus)
    def wire(self):
        return b"MRK1"+blob(self.schema.wire())+blob(self.program.wire())+b"".join(map(u,self.routes))+u(len(self.groups))+b"".join(u(g)+u(len(R))+b"".join(r.wire()for r in R)+blob(f)for g,R,f in self.groups)
    @classmethod
    def read(cls,w,G,bank):
        R=Code(w)
        if R.raw(4)!=b"MRK1":raise ValueError("actual recurrent typed context keys")
        S=Schema.read(R.blob(),G,bank);P=Program.read(R.blob());A=tuple(R.uint()for _ in S.routes);B=tuple((R.uint(),tuple(Read.read(R)for _ in range(R.uint())),R.blob())for _ in range(R.uint()))
        K=cls(S,P,A,B);finish(R,K.wire());return K

@dataclass(frozen=True)
class Snapshot:
    schema:Schema
    token:object
    state:Graph
    keys:tuple
    next:int
    n:int
    stats:tuple
    @property
    def cells(self):return self.state.cells+sum(2+len(k[1])for k,h in self.keys)+len(self.stats)+2

class Memory:
    """Actual causal address book external to graph vertex identities.
    Retiring a handle removes ALL raw keys referring to it; a future
    occurrence of the same raw key may create a fresh vertex (explicit
    learned memory semantics). Raw keys stay available in owner's
    independent witness storage/renderer, not silently deduplicated.
    """
    def __init__(self,K,L,*,mode="auto",max_boundary=None,max_vertices=None,max_occurrences=None):
        self.K=K;self.L=L;self.A=Arena(L);self.keys={};self.next=0;self.bound=max_boundary;self.valid=True
        X=K.program.start(L,mode=mode,max_boundary=max_boundary,max_vertices=max_vertices,max_occurrences=max_occurrences)
        self.state=X.state;self.route=X.route;self.n=0;self.stats=Counter();self.held=0
        try:self._keep(self.state)
        except BaseException:self.A.close();raise
    def _keep(self,s):
        if self.bound is not None and len(s.live)>self.bound:raise Refused("actual declared recurrent live boundary cap")
        if self.held and s is self.state:return
        self.A.add(s.cells)
        if self.held:self.A.drop(self.held)
        self.held=s.cells;self.state=s;self.stats["peak_state_cells"]=max(self.stats["peak_state_cells"],s.cells)
    def _fresh(self,t):
        h=self.next;self.next+=1;M=self.state
        self._keep(fresh(M,h,t)if isinstance(M,Summary)else M.fresh(h,t))
        self.stats["births"]+=1;return h
    def consume(self,e):
        if not self.valid:raise ValueError("actual recurrent memory transaction invalidated")
        try:self._consume(e)
        except BaseException:self.valid=False;raise
    def _consume(self,e):
        K=self.K;L=self.L;r=K.schema.routes[index(e.route,len(K.schema.routes))];P=K.program;t=K.routes[e.route];T=P.templates[t]
        if len(e.values)!=len(r.ports):raise ValueError("actual event port extent")
        A=[]
        for p,w in zip(r.ports,e.values):
            if type(w)is not bytes:raise ValueError("actual raw observed feature")
            key=p.namespace,w;h=self.keys.get(key)
            if h is None:
                h=self._fresh(p.namespace);self.A.add(2+len(w));self.keys[key]=h
            A.append(h)
        N=tuple(range(self.next,self.next+T.fresh_count));self.next+=len(N)
        X=P.invoke(self.state,t,tuple(A),N,L);self._keep(X.state)
        if X.active:
            D=dict(X.transport)
            for key,h in tuple(self.keys.items()):
                L.charge();v=D[h]
                if v is None:
                    del self.keys[key];self.A.drop(2+len(key[1]));self.stats["retired_keys"]+=1
                else:self.keys[key]=v
            self.stats["active"]+=1
        else:self.stats["inactive"]+=1
        self.n+=1;self.stats["peak_live"]=max(self.stats["peak_live"],len(self.state.live))
    def lookup(self,namespace,w):
        if not self.valid:raise ValueError("actual recurrent memory transaction invalidated")
        if type(namespace)is not int or namespace<0 or type(w)is not bytes:raise ValueError("actual public raw address")
        return self.keys.get((namespace,w))
    def observe_bound(self,pattern,bindings=()):
        """After actual source+query replay, bind any actual pattern
        variables to observed query-derived public (namespace,bytes)
        addresses. Missing/retired address is explicit None for old-head
        fallback, NOT a false zero observer. No answer in bindings."""
        if not self.valid:raise ValueError("actual recurrent memory transaction invalidated")
        D={}
        for v,(n,w) in dict(bindings).items():
            h=self.lookup(n,w)
            if h is None:return None
            D[v]=h
        return self.K.program.observe(self.state,pattern,self.L,D)
    def key(self,g,namespace,w):
        h=self.lookup(namespace,w);return self.K.fallback(g)if h is None else self.K.key(self.state,h,g,self.L)
    def snapshot(self,token):
        """Actual immutable DIRECT prefix and address state. Caller owns
        retained snapshot cells and binds same raw source prefix token.
        Changing an earlier operation requires replay, not this restore."""
        if not self.valid or not isinstance(self.state,Graph)or token is None:raise ValueError("actual direct recurrent prefix snapshot")
        n=sum(2+len(k[1])for k in self.keys)+len(self.stats)+2;self.L.take(n)
        try:return Snapshot(self.K.schema,token,self.state,tuple(sorted(self.keys.items())),self.next,self.n,tuple(sorted(self.stats.items())))
        finally:self.L.release(n)
    @classmethod
    def restore(cls,K,L,S,token,*,prefix_unchanged,max_boundary=None):
        if not isinstance(S,Snapshot)or not isinstance(K,MemoryKeys)or not prefix_unchanged or S.token!=token or S.schema.wire()!=K.schema.wire()or S.schema.G.wire()!=K.schema.G.wire()or S.schema.bank.wire()!=K.schema.bank.wire()or S.state.spec!=K.program.spec:
            raise ValueError("actual same immutable source prefix and unchanged causal operations required")
        B=dict(S.state.live_types);D=dict(S.keys)
        if len(D)!=len(S.keys)or any(type(n)is not int or type(w)is not bytes or B.get(h)!=n for (n,w),h in S.keys)or type(S.next)is not int or S.next<=max(B,default=-1)or type(S.n)is not int or S.n<0:
            raise ValueError("actual complete recurrent address snapshot")
        X=object.__new__(cls);X.K=K;X.L=L;X.A=Arena(L);X.keys={};X.next=S.next;X.bound=max_boundary;X.valid=True;X.state=S.state;X.route="direct";X.n=S.n;X.stats=Counter(dict(S.stats));X.held=0
        try:
            X._keep(S.state);X.A.add(sum(2+len(k[1])for k in D));X.keys=D;return X
        except BaseException:X.close();raise
    def close(self):self.valid=False;self.keys.clear();self.A.close();self.state=None

class RecurrentView(ContextView):
    """Same actual raw owner projection API as CKR1; only contextual
    key function replaced by decoded causal persistent memory replay."""
    def __init__(self,V,K,*,mode="auto",cache_cells=0,max_boundary=None,max_vertices=None,max_occurrences=None,max_output=None):
        if not isinstance(K,MemoryKeys)or not K.schema.matches(V):raise ValueError("actual same recurrent prior raw View")
        self.raw=V;self.K=K;self.G=V.G;self.bank=V.bank;self.target_field=V.target_field;self.fields=V.fields;self.L=V.L
        if type(cache_cells)is not int or cache_cells<0:raise ValueError("actual recurrent projection cache cap")
        self.cache_cap=cache_cells;self.used=0;self.cache={};self.keys={};self.A=Arena(self.L);self.graph=None;self.E=None;self.closed=False;self.memory=None
        try:
            self.memory=Memory(K,self.L,mode=mode,max_boundary=max_boundary,max_vertices=max_vertices,max_occurrences=max_occurrences)
            for e in events(K.schema,V.fields,self.L,max_output):self.memory.consume(e)
        except BaseException:self.close();raise
    def key(self,route,r,w):
        if self.closed:raise ValueError("actual live recurrent prior")
        self.K.schema.verify_feature(route,r.ref,r.namespace);return self.memory.key(r.group,r.namespace,w)
    def close(self):
        if not self.closed:
            if self.memory is not None:self.memory.close()
            super().close()

def append_templates(S):
    """Neutral structural control: actual chronological append, no
    learned edits. Actual raw witness semantics remain independent."""
    A=[]
    for i,r in enumerate(S.routes):
        T=tuple(p.namespace for p in r.ports);A.append(Template(T,(Step(1,(i,tuple(range(len(T))),1)),)))
    return tuple(A)

def local_patterns(S):
    """General source-only initial observer atoms from actual declared
    typed route/port geometry. No semantic ontology or answer labels.
    Complete arbitrary-arity/higher-order patterns admitted separately.
    """
    A=[]
    for i,r in enumerate(S.routes):
        for j,p in enumerate(r.ports):
            A.append(Pattern((p.namespace,),(Edge(i,((j,0),),None),),(0,)))
    return tuple(dict.fromkeys(A))

@dataclass(frozen=True)
class Offer:
    route:int
    template:Template
    rewrite:object
    support:int
    kind:str

def acquire(S,frames,L,records):
    """Input-only chronological structural operation offers. Actual
    frame event stream reset each source context. Same-namespace
    cooccurrence/recurrence and actual temporal port links determine
    support priority; unoffered higher unions not excluded.
    No observed query target or answer in acquisition.
    """
    if type(records)is not int or records<0:raise ValueError("actual structural acquisition record cap")
    A=append_templates(S);merge=Counter();retire=Counter();link=Counter();n=0
    def put(D,k):
        if k not in D and len(merge)+len(retire)+len(link)>=records:raise Refused("actual structural offer records")
        D[k]+=1
    for rows in frames:
        past=defaultdict(set);seen=set()
        for e in rows:
            r=S.routes[index(e.route,len(S.routes))]
            if len(e.values)!=len(r.ports)or any(type(w)is not bytes for w in e.values):raise ValueError("actual chronological event values")
            V=tuple((p.namespace,w)for p,w in zip(r.ports,e.values));n+=1
            for i,x in enumerate(V):
                L.charge()
                if x in seen:put(retire,(e.route,i))
                for j,y in enumerate(V):
                    if i<j and x[0]==y[0]and x!=y:put(merge,(e.route,i,j))
                for old,port in past[x]:
                    L.charge();put(link,(e.route,i,old,port))
            for i,x in enumerate(V):seen.add(x);past[x].add((e.route,i))
    # Reusable merge, forget and causal content-addressed edge rewires
    # constructed from actual observed geometry. All other operation
    # compositions remain admitted by full Program grammar.
    O=[]
    def emit(o):
        L.charge(1+len(o.template.steps))
        if len(O)>=records:raise Refused("actual offered structural program records")
        O.append(o)
    for (r,i,j),n in sorted(merge.items(),key=lambda x:(-x[1],x[0])):
        T=A[r];emit(Offer(r,Template(T.arg_types,(Step(2,(i,j)),)+T.steps),None,n,"merge"))
    # Actual compatible cooccurrence components give a linked multi-port
    # merge offer, not just one pair. All other partitions deferred.
    for r,T in enumerate(A):
        D={}
        def root(i):
            while i in D:i=D[i]
            return i
        count=0
        for (j,a,b),n in merge.items():
            if j!=r:continue
            x,y=root(a),root(b)
            if x!=y:D[y]=x;count+=n
        Q=defaultdict(list)
        for i in range(len(T.arg_types)):Q[root(i)].append(i)
        C=tuple(Step(2,tuple(v))for v in Q.values()if len(v)>1)
        if C and sum(len(x.args)-1 for x in C)>1:emit(Offer(r,Template(T.arg_types,C+T.steps),None,count,"merge_union"))
    for (r,i),n in sorted(retire.items(),key=lambda x:(-x[1],x[0])):
        T=A[r];emit(Offer(r,Template(T.arg_types,T.steps+(Step(3,(i,)),)),None,n,"retire"))
    for (r,i,old,j),n in sorted(link.items(),key=lambda x:(-x[1],x[0])):
        T=A[r];oldtypes=tuple(p.namespace for p in S.routes[old].ports)
        # One actual shared linked write replaces a selected old endpoint
        # by a compatible current argument. All eligible positions from
        # actual types offered, no answer-defined shape.
        for a,t in enumerate(oldtypes):
            for b,z in enumerate(T.arg_types):
                if t!=z:continue
                L.charge();P=tuple(Port(1,b)if k==a else Port(0,k)for k in range(len(oldtypes)))
                R=Rewrite(T.arg_types,(Rule(old,(Test(j,0,i),),((Shape(old,P),1),)),))
                emit(Offer(r,Template(T.arg_types,(Step(5,(0,tuple(range(len(T.arg_types))))),)+T.steps),R,n,"rewire"))
    return tuple(O)


def materialize(S,patterns,groups,offer=None,modulus=None):
    T=list(append_templates(S));R=()
    if offer is not None:
        T[index(offer.route,len(T))]=offer.template;R=()if offer.rewrite is None else (offer.rewrite,)
    P=Program(Spec.from_schema(S),tuple(patterns),R,tuple(T),modulus)
    return MemoryKeys(S,P,tuple(range(len(T))),tuple(groups))

def wire_recipe(K,R):
    R.execute(K)
    return b"MRR1"+blob(K.wire())+blob(R.wire(K.schema.G))

def read_recipe(w,G,bank):
    R=Code(w)
    if R.raw(4)!=b"MRR1":raise ValueError("actual recurrent typed join component")
    K=MemoryKeys.read(R.blob(),G,bank);b=R.blob();Q=Code(b);J=ContextRecipe.read(Q,G);finish(Q,J.wire(G));finish(R,wire_recipe(K,J));return K,J

