"""Proper raw byte+STOP predictive graph memory, deterministic causal core.

No gold field length or answer labels. Features read only observed prefix
and first-completed delimiter segments; actual PGM writes occur AFTER
the symbol. Counts are nonnegative tickets, not unnormalized logits.
Exact same strongest old local input reserve at every symbol.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict,deque
from fractions import Fraction as F
from types import SimpleNamespace
from causal_native_package import u,blob,Reader as Code,finish,index
from phase194_joint_local import read_jml
from learned_span_operations import SpanBank
from rooted_pattern_contract import Pattern,Edge,Ring
from persistent_incidence_memory import Graph,Spec,_alias
from persistent_graph_program import Program,Template,Step,_Inactive,_live_ref
from pgm_indexed import Store,Machine,limbs
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import ticks

STOP=256
LABEL=tuple(u(y)for y in range(STOP+1))
SYMBOL={w:y for y,w in enumerate(LABEL)}

def base_jml(old):
    """Actual strongest local law, optionally verified fixed causal
    rate dispatch over same PPM/grammar shadows (not posterior ECP1)."""
    if old.startswith(b"JML1"):return old
    if old.startswith((b"ECF1",b"ECB1")):
        from causal_evidence_training import FixedModel
        return FixedModel.read(old).base
    raise ValueError("actual supported strongest local input CP")

def uint(x):
    if type(x)is not int or x<0:raise ValueError("actual raw causal integer")
    return x

@dataclass(frozen=True)
class Feature:
    namespace:int
    tag:int
    args:tuple=()
    # 0 exact recent byte suffix(length); 1 completed segment bytes(age)
    # 2 capture(age,slot); 3 template(age); 4 delimiter(age);
    # 5 actual phase; 6 current segment position; 7 SpanBank op(prior features);
    # 8 position since last observed STOP (not known total length)
    def __post_init__(self):
        uint(self.namespace);uint(self.tag)
        if self.tag>8 or type(self.args)is not tuple:raise ValueError("actual raw feature")
        n=(1,1,2,1,1,0,0,None,0)[self.tag]
        if self.tag==7:
            if len(self.args)!=2 or type(self.args[1])is not tuple:raise ValueError("actual feature operation call")
            uint(self.args[0]);[uint(i)for i in self.args[1]]
        elif len(self.args)!=n:raise ValueError("actual causal feature arity")
        else:[uint(i)for i in self.args]
    def wire(self):
        a=self.args;z=u(self.namespace)+bytes((self.tag,))
        return z+(u(a[0])+u(len(a[1]))+b"".join(map(u,a[1]))if self.tag==7 else b"".join(map(u,a)))
    @classmethod
    def read(cls,R):
        n,t=R.uint(),R.raw(1)[0]
        if t==7:return cls(n,t,(R.uint(),tuple(R.uint()for _ in range(R.uint()))))
        if t>8:raise ValueError("actual feature tag")
        return cls(n,t,tuple(R.uint()for _ in range((1,1,2,1,1,0,0,None,0)[t])))

@dataclass(frozen=True)
class Write:
    template:int
    refs:tuple # even 2*featureID; odd 2*namespace+1 actual observed target label
    phases:int=3
    def __post_init__(self):
        uint(self.template)
        if type(self.refs)is not tuple or type(self.phases)is not int or self.phases not in (1,2,3):raise ValueError("actual recurrent raw write")
        [uint(i)for i in self.refs]
    def wire(self):return u(self.template)+bytes((self.phases,))+u(len(self.refs))+b"".join(map(u,self.refs))
    @classmethod
    def read(cls,R):
        t,p=R.uint(),R.raw(1)[0];return cls(t,tuple(R.uint()for _ in range(R.uint())),p)

@dataclass(frozen=True)
class Read:
    pattern:int
    bindings:tuple # sorted (pattern value variable, actual prebyte featureID)
    output:int # actual pattern variable decoded to finite raw symbol label
    namespace:int
    weight:int=1
    phases:int=3
    def __post_init__(self):
        [uint(x)for x in (self.pattern,self.output,self.namespace,self.weight)]
        if not self.weight or self.phases not in (1,2,3)or type(self.bindings)is not tuple or tuple(sorted({v for v,i in self.bindings}))!=tuple(v for v,i in self.bindings):raise ValueError("actual positive typed raw read")
        for v,i in self.bindings:uint(v);uint(i)
    def wire(self):return u(self.pattern)+u(self.output)+u(self.namespace)+u(self.weight)+bytes((self.phases,))+u(len(self.bindings))+b"".join(u(v)+u(i)for v,i in self.bindings)
    @classmethod
    def read(cls,R):
        p,o,n,w,t=R.uint(),R.uint(),R.uint(),R.uint(),R.raw(1)[0];return cls(p,tuple((R.uint(),R.uint())for _ in range(R.uint())),o,n,w,t)

class Model:
    def __init__(self,old,rate,reset,segment_limit,bank,features,program,writes,reads):
        self.old=bytes(old);self.jml=base_jml(self.old);_,_,A=read_jml(self.jml);self.G=A.G
        if type(rate)is not int and not isinstance(rate,F):raise ValueError("actual exact graph gate")
        self.rate=F(rate);self.reset=uint(reset);self.segment_limit=uint(segment_limit)
        self.bank=bank;self.features=tuple(features);self.program=program;self.writes=tuple(writes);self.reads=tuple(reads)
        if not 0<self.rate<1 or not isinstance(bank,SpanBank)or bank.G.wire()!=self.G.wire()or not isinstance(program,Program)or not self.reads:raise ValueError("actual strict reserve and typed raw graph")
        for j,f in enumerate(self.features):
            if not isinstance(f,Feature):raise ValueError("actual typed causal feature")
            if f.tag==7:
                op,args=f.args
                if bank.ops[index(op,len(bank.ops))].arity!=len(args)or any(i>=j for i in args):raise ValueError("actual previously defined causal feature call")
        for w in self.writes:
            if not isinstance(w,Write):raise ValueError("actual typed raw write")
            t=program.templates[index(w.template,len(program.templates))]
            A=tuple(i//2 if i&1 else self.features[index(i//2,len(self.features))].namespace for i in w.refs)
            if A!=t.arg_types:raise ValueError("actual typed event/template arity")
        for r in self.reads:
            if not isinstance(r,Read):raise ValueError("actual typed raw read")
            P=program.patterns[index(r.pattern,len(program.patterns))];t=P.types[index(r.output,len(P.types))]
            if t is not None and t!=r.namespace:raise ValueError("actual typed raw output variable")
            for v,i in r.bindings:
                t=P.types[index(v,len(P.types))];f=self.features[index(i,len(self.features))]
                if t is not None and t!=f.namespace:raise ValueError("actual typed prebyte binding")
    def wire(self):
        return b"RGP1"+blob(self.old)+u(self.rate.numerator)+u(self.rate.denominator)+u(self.reset)+u(self.segment_limit)+blob(self.bank.wire())+u(len(self.features))+b"".join(f.wire()for f in self.features)+blob(self.program.wire())+u(len(self.writes))+b"".join(w.wire()for w in self.writes)+u(len(self.reads))+b"".join(r.wire()for r in self.reads)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RGP1":raise ValueError("actual proper raw graph CP")
        old=R.blob();_,_,A=read_jml(base_jml(old));p=F(R.uint(),R.uint());reset,cap=R.uint(),R.uint();B=SpanBank.read(R.blob(),A.G)
        X=cls(old,p,reset,cap,B,tuple(Feature.read(R)for _ in range(R.uint())),Program.read(R.blob()),tuple(Write.read(R)for _ in range(R.uint())),tuple(Read.read(R)for _ in range(R.uint())))
        finish(R,X.wire());return X

def append_model(old,bank,features,groups,rate,*,reset,segment_limit,output_namespace=None):
    """General actual variable-arity typed direct association control.
    groups=(tuple(actual featureIDs), positive read weight, phase mask).
    No fixed depth, literal target or hand-picked source label.
    """
    F0=tuple(features);out=max((f.namespace for f in F0),default=-1)+1 if output_namespace is None else uint(output_namespace)
    S=[];T=[];P=[];W=[];R=[]
    for a,weight,phases in groups:
        a=tuple(a);i=len(S);types=tuple(F0[index(j,len(F0))].namespace for j in a)+(out,);S.append(types)
        J=tuple(range(len(types)));T.append(Template(types,(Step(1,(i,J,1)),)))
        P.append(Pattern(types,(Edge(i,tuple((j,j)for j in J),None),),(len(a),)))
        W.append(Write(i,tuple(2*j for j in a)+(2*out+1,),phases));R.append(Read(i,tuple(enumerate(a)),len(a),out,weight,phases))
    return Model(old,rate,reset,segment_limit,bank,F0,Program(Spec(tuple(S)),tuple(P),(),tuple(T)),tuple(W),tuple(R))

@dataclass(frozen=True)
class Segment:
    phase:int
    delimiter:int
    raw:object # None = declared over-limit unavailable, not impossible raw history
    template:object
    captures:object
    @property
    def cells(self):return 6+(0 if self.raw is None else len(self.raw))+sum(1+len(x)for x in (self.captures or ()))

class Clock:
    """Earliest completed raw delimiter (longest/first among SAME cut).
    Parse only the committed segment body, no future tokenizer lookahead.
    Explicit semantic retention for over-limit body and STOP reset.
    """
    def __init__(self,M,L):
        self.M=M;self.L=L;self.A=Arena(L);self.fields=0;self.pos=0;self.offset=0;self.recent=bytearray();self.buf=bytearray();self.history=deque()
        self.keep=max((f.args[0]+1 for f in M.features if f.tag in (1,2,3,4)),default=0);self.split=bool(self.keep or any(f.tag==6 for f in M.features))
        self.body=any(f.tag in(1,2,3)for f in M.features);self.parse=any(f.tag in(2,3)for f in M.features)
        self.D=tuple(tuple((i+1,M.G.tok.words[j])for i,j in enumerate(A))for A in (M.G.source_delims,M.G.query_delims)) if self.split else ((),())
        if any(not w for A in self.D for i,w in A):raise ValueError("actual nonempty raw delimiters")
        self.dmax=max((len(w)for A in self.D for i,w in A),default=0)
        self.rmax=max(self.dmax,max((f.args[0]for f in M.features if f.tag==0),default=0))
    @property
    def phase(self):return self.fields&1
    def features(self):
        X=[];L=self.L
        for f in self.M.features:
            L.charge();a=f.args;t=f.tag;z=None
            if t==0:
                d=a[0]
                if len(self.recent)>=d:z=bytes(self.recent[-d:])if d else b""
            elif t in(1,2,3,4):
                if a[0]<len(self.history):
                    q=self.history[-1-a[0]]
                    if t==1:z=q.raw
                    elif t==2:z=q.captures[a[1]]if q.captures is not None and a[1]<len(q.captures)else None
                    elif t==3:z=None if q.template is None else u(q.template)
                    else:z=u(q.delimiter)
            elif t==5:z=u(self.phase)
            elif t==6:z=u(self.pos)
            elif t==8:z=u(self.offset)
            else:
                op,J=a;V=tuple(X[i]for i in J)
                if all(v is not None for v in V):z=self.M.bank.apply(op,V,L,max_output=max(0,L.cells-L.live))
            X.append(z)
        return tuple(X)
    def complete(self,i,n):
        M=self.M;L=self.L
        if self.keep:
            raw=None;template=None;captures=None;size=self.pos-n
            if self.body and size<=M.segment_limit:
                if len(self.buf)!=self.pos:raise AssertionError("actual full retained completed segment")
                L.charge(size+1);raw=bytes(self.buf[:size])
                if self.parse:
                    L.charge(1+len(raw)*len(M.G.templates));template,captures=M.G.parse(raw);captures=tuple(captures)
            q=Segment(self.phase,i,raw,template,captures)
            self.A.add(q.cells);self.history.append(q)
            if len(self.history)>self.keep:self.A.drop(self.history.popleft().cells)
        if self.buf:self.A.drop(len(self.buf));self.buf.clear()
        self.pos=0
    def commit(self,y):
        L=self.L;M=self.M
        if y==STOP:
            if self.split:self.complete(0,0)
            self.fields+=1;self.offset=0
            if self.recent:self.A.drop(len(self.recent));self.recent.clear()
            self.pos=0
            if M.reset and self.fields%M.reset==0:
                for q in self.history:self.A.drop(q.cells)
                self.history.clear();return True
            return False
        self.pos+=1;self.offset+=1;L.charge()
        if self.rmax:
            if len(self.recent)==self.rmax:del self.recent[0]
            else:self.A.add(1)
            self.recent.append(y)
        if self.split:
            if self.body and len(self.buf)<M.segment_limit+self.dmax:
                self.A.add(1);self.buf.append(y)
            D=[]
            for i,w in self.D[self.phase]:
                L.charge(1+len(w))
                if len(w)<=self.pos and self.recent.endswith(w):D.append((i,w))
            if D:
                i,w=min(D,key=lambda q:(-len(q[1]),q[0]));self.complete(i,len(w))
        return False
    def close(self):self.A.close();self.history.clear();self.recent.clear();self.buf.clear()

@dataclass(frozen=True)
class Image:
    graph:Graph
    keys:tuple
    next_h:int

class Direct(Machine):
    """General actual PGM operation semantics with dynamic raw key slots.
    Same mutable indexed primitives; no preknown source key vocabulary.
    """
    def __init__(self,M,L,image=None):
        self.M=M;self.K=SimpleNamespace(routes=tuple(w.template for w in M.writes));self.P=M.program;self.L=L;self.S=Store(L);self.n=0;self.stats=Counter();self.keys=()
        if image is not None:
            try:
                G=image.graph
                for v,t in G.vertices:self.S._put(("v",v),t)
                for h,v in G.live:self.S._put(("l",h),v)
                for k,h in image.keys:self.S._put(("k",k),h)
                for (r,p),c in G.edges:self.S._put(("e",r,p),c)
                self.S._put(("nv",),G.next_id);self.S._put(("nh",),image.next_h)
            except BaseException:self.close();raise
    def consume_keys(self,j,keys):
        P=self.P;T=P.templates[self.K.routes[j]];S=self.S;L=self.L;S.start(False)
        try:
            U=[];keys=tuple(keys)
            if len(keys)!=len(T.arg_types):raise ValueError("actual raw event arity")
            for (t,w),typ in zip(keys,T.arg_types):
                if t!=typ or type(w)is not bytes:raise ValueError("actual raw event type")
                k=t,w;h=S.get(("k",k))
                if h is None:h=self._new_public(t,k)
                U.append(h)
            if len(U)!=len(T.arg_types):raise ValueError("actual raw event arity")
            if T.fresh_count:
                h=S.get(("nh",));N=range(h,h+T.fresh_count);S.put(("nh",),h+T.fresh_count)
            else:N=()
            S.R.begin();j=0;active=True
            try:
                for s in T.steps:
                    L.charge(1+len(s.refs)+len(s.guards))
                    if not all(self._guard(g,U)for g in s.guards):continue
                    t,a=s.tag,s.args;H=tuple(_live_ref(U,r)for r in s.refs)
                    if t==0:self._fresh(N[j],a[0]);U.append(N[j]);j+=1
                    elif t==1:self._edge(a[0],tuple(self._vertex(h)for h in H),a[2])
                    elif t==2:
                        self._merge(H);X=set(H);U=[H[0]if h in X else h for h in U]
                    elif t in(3,4):
                        h=H[0];self._retire(h,t==4);U=[None if x==h else x for x in U]
                    elif t==5:self._rewrite(P.rewrites[a[0]],H)
                for r in T.outputs:_live_ref(U,r)
                S.R.end()
            except _Inactive:S.rollback_template();active=False
            S.finish(active,False);self.n+=1;L.charge(0)
        except BaseException:S.abort();raise
    def image(self):
        D=self.S.D;return Image(self.graph(),tuple(sorted((k[1],v)for k,v in D.items()if k[0]=="k")),D["nh",])
    def commit(self,events):
        for j,a in events:self.consume_keys(j,a)
    def query(self,V,reads):
        I=self.image();A=Arena(self.L)
        try:A.add(I.graph.cells+sum(2+len(k[1])for k,h in I.keys));return direct_query(self.M,I,V,reads,self.L)
        finally:A.close()

def direct_query(M,image,V,reads,L):
    """General same-law raw output tensor fallback. Actual live raw
    labels are decoded explicitly; merged labels count as separate
    emitted symbols, never undisclosed mass loss.
    """
    K=dict(image.keys);P=M.program;G=image.graph;D={};R=Ring(L)
    for r in reads:
        B={};ok=True
        for v,i in r.bindings:
            f=M.features[i];w=V[i];h=None if w is None else K.get((f.namespace,w))
            if h is None:ok=False;break
            B[v]=h
        if not ok:continue
        C={}
        for y,w in enumerate(LABEL):
            L.charge();h=K.get((r.namespace,w))
            if h is None or r.output in B and B[r.output]!=h:continue
            if h not in C:
                A=dict(B);A[r.output]=h;C[h]=P.observe(G,r.pattern,L,A)
            z=R.mul(C[h],r.weight)
            if z:D[y]=R.add(D.get(y,0),z)
    n=0
    for z in D.values():n=R.add(n,z)
    return TicketView(((1,D,n),),L,owned=sum(2+limbs(v)for v in D.values()))

class TicketView:
    """Several actual positive count rows, weighted; target/total only
    source path need not enumerate the entire alphabet."""
    def __init__(self,parts,L,owned=0):
        self.parts=tuple(parts);self.L=L;self.owned=owned;R=Ring(L);self.total=0
        for a,D,n in self.parts:self.total=R.add(self.total,R.mul(a,n))
    def hit(self,y):
        R=Ring(self.L);z=0
        for a,D,n in self.parts:z=R.add(z,R.mul(a,D.get(y,0)))
        return z
    def weights(self):
        D={};R=Ring(self.L)
        for a,Q,n in self.parts:
            for y,v in Q.items():D[y]=R.add(D.get(y,0),R.mul(a,v))
        return D


def appendable(M):
    return all(not s.guards and s.tag==1 for w in M.writes for s in M.program.templates[w.template].steps) and all(not M.program.templates[w.template].fresh_count for w in M.writes)

class Projection:
    """Actual one-edge positive output projection. Arbitrary arity and
    equality links; no physical output label enumeration per query."""
    def __init__(self,M,r):
        P=M.program.patterns[r.pattern];e=P.edges[0];self.r=r;self.P=P;self.e=e;self.M=M
        J=defaultdict(list)
        for j,v in e.links:J[v].append(j)
        self.groups=tuple((v,tuple(a))for v,a in sorted(J.items()));self.linked=frozenset(J)
        self.context=tuple((v,i)for v,i in r.bindings if v in J)
        self.isolated=tuple(v for v in range(len(P.types))if v not in J and v not in dict(r.bindings))
        self.rows={};self.totals={}
    @classmethod
    def make(cls,M,r):
        P=M.program.patterns[r.pattern]
        if M.program.modulus is None and len(P.edges)==1 and r.output in {v for j,v in P.edges[0].links}:return cls(M,r)
        return None
    def project(self,ports):
        P=self.P;e=self.e
        if e.alias is not None and _alias(ports)!=e.alias:return None
        V={}
        for v,J in self.groups:
            a=ports[J[0]];t=P.types[v]
            if t is not None and a[0]!=t or any(ports[j]!=a for j in J):return None
            V[v]=a
        a=V[self.r.output]
        if a[0]!=self.r.namespace:return None
        y=SYMBOL.get(a[1])
        if y is None:return None
        return tuple(V[v]for v,i in self.context),y
    def update(self,ports,c,R,A):
        a=self.project(ports);R.L.charge(1+sum(len(J)for v,J in self.groups))
        if a is None:return
        k,y=a;D=self.rows.get(k)
        if D is None:
            A.add(3+len(k));D={};self.rows[k]=D;self.totals[k]=0
        b=D.get(y,0);z=R.add(b,c);t=self.totals[k];w=R.add(t,c)
        A.add((2 if not b else 0)+max(0,limbs(z)-limbs(b))+max(0,limbs(w)-limbs(t)));D[y]=z;self.totals[k]=w
    def query(self,V,vertices,typed,R):
        M=self.M;r=self.r;B={}
        for v,i in r.bindings:
            w=V[i]
            if w is None:return None
            f=M.features[i];k=f.namespace,w
            if k not in vertices:return None
            B[v]=k
        k=tuple(B[v]for v,i in self.context);D=self.rows.get(k)
        if D is None:return None
        a=r.weight
        for v in self.isolated:
            t=self.P.types[v];a=R.mul(a,len(vertices)if t is None else typed[t])
        return a,D,self.totals[k]

class Append:
    """Append-only exact direct state plus optional derived projection
    indexes. The full weighted graph is retained, so shedding optional
    indexes never changes law or demands raw prefix replay."""
    def __init__(self,M,L,image=None):
        self.M=M;self.L=L;self.A=Arena(L);self.I=Arena(L);self.vertices={};self.typed=Counter();self.edges={};self.plans={};self.route=defaultdict(list);self.indexed=True
        try:
            for r in M.reads:
                if r in self.plans:continue
                p=Projection.make(M,r)
                if p is not None:self.plans[r]=p;self.route[p.e.route].append(p)
            if image is not None:
                G=image.graph;K=dict(image.keys);B=dict(G.live);V=dict(G.vertices)
                # Require actual append-only first-birth identity
                # layout; a differently represented valid state uses
                # general direct fallback, not an inferred remapping.
                if G.next_id!=len(V)or image.next_h!=len(V)or B!={i:i for i in range(len(V))}or set(V)!=set(B)or len(K)!=len(V)or set(K.values())!=set(V):
                    raise ValueError("not an actual append-only continuation representation")
                X={h:k for k,h in K.items()}
                for h in range(len(V)):
                    k=X[h]
                    if k[0]!=V[h]:raise ValueError("actual append-only typed key")
                    self.birth(k)
                for (r,p),c in G.edges:self.edge(r,tuple(X[v]for v in p),c)
                try:
                    for (r,p),c in self.edges.items():
                        for q in self.route[r]:q.update(p,c,Ring(L),self.I)
                except Refused:self.shed()
        except BaseException:self.close();raise
    def birth(self,k):
        if k not in self.vertices:
            self.A.add(3+len(k[1]));self.vertices[k]=len(self.vertices);self.typed[k[0]]+=1
    def edge(self,r,p,c):
        if not c:return
        k=r,p;R=Ring(self.L);old=self.edges.get(k,0);z=R.add(old,c)
        self.A.add((3+len(p)if not old else 0)+max(0,limbs(z)-limbs(old)));self.edges[k]=z
    def shed(self):
        for p in self.plans.values():p.rows.clear();p.totals.clear()
        self.I.close();self.indexed=False
    def commit(self,events):
        # Actual complete graph writes first, optional derived index
        # update second. If the latter refuses, exact graph remains
        # complete; no repeated observed input or changed probability.
        U=[];A=Arena(self.L);R=Ring(self.L)
        try:
            for j,keys in events:
                t=self.M.program.templates[self.M.writes[j].template]
                for k in keys:self.L.charge();self.birth(k)
                for s in t.steps:
                    r,J,c=s.args;self.L.charge(1+len(J));p=tuple(keys[i]for i in J);self.edge(r,p,c)
                    if self.indexed and c:
                        try:A.add(3+len(p));U.append((r,p,c))
                        except Refused:self.shed();U.clear();A.close()
            if self.indexed:
                try:
                    for r,p,c in U:
                        for q in self.route[r]:q.update(p,c,R,self.I)
                except Refused:self.shed()
            self.L.charge(0)
        finally:A.close()
    def image(self):
        V=tuple(sorted((i,k[0])for k,i in self.vertices.items()));B=tuple((i,i)for i,t in V);D=self.vertices
        E=tuple(sorted(((r,tuple(D[k]for k in p)),c)for (r,p),c in self.edges.items()))
        return Image(Graph(self.M.program.spec,V,B,E,len(V)),tuple(sorted(self.vertices.items())),len(V))
    def query(self,V,reads):
        U=[];fallback=[];owned=0;R=Ring(self.L)
        for r in reads:
            p=self.plans.get(r)if self.indexed else None
            if p is None:fallback.append(r)
            else:
                z=p.query(V,self.vertices,self.typed,R)
                if z is not None:U.append(z)
        if fallback:
            I=self.image();A=Arena(self.L)
            try:
                A.add(I.graph.cells+sum(2+len(k[1])for k,h in I.keys))
                D=direct_query(self.M,I,V,fallback,self.L);U.extend(D.parts);owned+=D.owned
            finally:A.close()
        return TicketView(U,self.L,owned)
    def close(self):self.shed();self.vertices.clear();self.typed.clear();self.edges.clear();self.A.close()

def start_graph(M,L,route="auto",image=None):
    if route not in ("auto","append","direct"):raise ValueError("actual causal graph route")
    if route!="direct"and appendable(M):
        try:return Append(M,L,image)
        except ValueError:
            if image is None or route=="append":raise
        except Refused:
            if route=="append":raise
    elif route=="append":raise ValueError("actual append projection certificate unavailable")
    return Direct(M,L,image)

class Engine:
    """One decoded deterministic graph/clock state. prepare is read-only,
    target(y) = actual integer (hit,total), commit exactly once AFTER
    actual observed byte or STOP, independent of chosen reserve branch.
    """
    def __init__(self,M,L,*,route="auto",image=None,clock=None):
        self.M=M;self.L=L;self.route=route;self.clock=Clock(M,L)if clock is None else clock
        self.G=None;self.A=Arena(L);self.V=None;self.T=None;self.poison=False;self.events=0;self.writes=0;self.resets=0
        try:
            if self.clock.M is not M or self.clock.L is not L:raise ValueError("actual same causal feature state")
            self.G=start_graph(M,L,route,image)
        except BaseException:self.close();raise
    def ready(self):
        if self.poison:raise Refused("actual failed raw graph transaction")
        self.L.charge(0)
    def prepare(self):
        self.ready()
        if self.V is not None:return self.V
        X=self.clock.features();A=Arena(self.L)
        try:
            A.add(sum(1+(0 if x is None else len(x))for x in X)+len(X))
            T=self.G.query(X,tuple(r for r in self.M.reads if r.phases>>self.clock.phase&1));A.add(1+3*len(T.parts)+T.owned)
            self.A.close();self.A=A;self.V=X;self.T=T;return X
        except BaseException:A.close();raise
    def target(self,y):
        if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
        self.prepare();return self.T.hit(y),self.T.total
    def share(self,y):
        h,n=self.target(y);return None if not n else F(h,n)
    def weights(self):
        self.prepare();return self.T.weights(),self.T.total
    def commit(self,y):
        self.prepare()
        if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
        X=self.V;phase=self.clock.phase;M=self.M;A=Arena(self.L);E=[]
        try:
            for j,w in enumerate(M.writes):
                if not w.phases>>phase&1:continue
                Z=[];ok=True
                for i in w.refs:
                    self.L.charge()
                    if i&1:Z.append((i//2,LABEL[y]))
                    elif X[i//2] is None:ok=False;break
                    else:Z.append((M.features[i//2].namespace,X[i//2]))
                if ok:A.add(2+sum(2+len(z)for t,z in Z));E.append((j,tuple(Z)))
            self.T=None # no readout remains live over mutation
            self.G.commit(E)
            if self.clock.commit(y):
                self.G.close();self.G=None;self.G=start_graph(M,self.L,self.route);self.resets+=1
            self.events+=1;self.writes+=len(E);self.V=None;self.A.close();self.ready()
        except BaseException:self.poison=True;raise
        finally:A.close()
    def image(self):
        self.ready()
        if self.clock.offset or self.clock.pos or self.clock.recent or self.clock.buf:raise ValueError("actual completed STOP boundary only")
        return self.G.image()
    def receipt(self):
        return dict(events=self.events,writes=self.writes,resets=self.resets,fields=self.clock.fields,route="append-index"if isinstance(self.G,Append)and self.G.indexed else "append-direct"if isinstance(self.G,Append)else "direct",retained_cells=self.L.live,poisoned=self.poison)
    def close(self):
        self.poison=True;self.A.close()
        if self.G is not None:self.G.close();self.G=None
        self.clock.close()

@dataclass(frozen=True)
class SourceRow:
    frame:int
    phase:int
    position:int
    y:int
    old:tuple
    features:tuple # immutable prebyte actual feature values per Engine
    tickets:tuple # exact integer (hit,total) per Engine

def source_rows(fields,old_mass_iter,engines,*,owner_certified=False):
    """Actual complete TRAIN chronology and previously verified same
    old byte+STOP packet. No additional old PPM/grammar traversal.
    Each output row already has exactly one actual observer commit.
    """
    if owner_certified is not True:raise ValueError("actual same source/old law bound externally")
    E=tuple(engines);old=iter(old_mass_iter)
    if not E or any(e.clock.fields or e.clock.pos or e.events for e in E):raise ValueError("actual fresh prequential engine")
    if any(e.M.old!=E[0].M.old for e in E):raise ValueError("actual same strongest old CP")
    for i,F0 in enumerate(fields):
        if len(F0)!=2:raise ValueError("actual alternating source framing")
        for j,w in enumerate(F0):
            if type(w)is not bytes:raise ValueError("actual raw source field")
            q=next(old,None)
            if q is None:raise ValueError("actual truncated old target packet")
            a,b,P=q
            if a!=i or b!=j or len(P)!=len(w)+1:raise ValueError("actual old target packet alignment")
            for k in range(len(w)+1):
                y=w[k]if k<len(w)else STOP;B=tuple(map(F,P[k]))
                if len(B)!=2 or not 0<B[0]<=B[1]<=1:raise ValueError("actual positive stopped target interval")
                if any(e.clock.phase!=j for e in E):raise ValueError("actual engine phase")
                X=tuple(e.prepare()for e in E);T=tuple(e.target(y)for e in E)
                try:
                    for e in E:e.commit(y)
                except BaseException:
                    for e in E:e.poison=True
                    raise
                yield SourceRow(i,j,k,y,B,X,T)
    sentinel=object()
    if next(old,sentinel)is not sentinel:raise ValueError("actual complete old packet extent")

def relative(B,hit,total,rate):
    if not total:return F(1),F(1)
    if not 0<=hit<=total:raise ArithmeticError("actual proper graph tickets")
    r=F(hit,total);p=F(rate)
    return 1-p+p*r/B[1],1-p+p*r/B[0]

def score(fields,old_mass_iter,engines,bits,*,owner_certified=False):
    E=tuple(engines);S=[[0,0,0,0]for e in E];n=0
    for row in source_rows(fields,old_mass_iter,E,owner_certified=owner_certified):
        n+=1
        for j,(h,w)in enumerate(row.tickets):
            if not w:continue
            e=E[j];l,u=relative(row.old,h,w,e.M.rate)
            S[j][0]+=ticks(l,bits)[0];S[j][1]+=ticks(u,bits)[1]
            S[j][2]+=ticks(max(F(1),F(h,w)/row.old[0]),bits)[1] # independent-event upper, ANY fixed gate
            S[j][3]+=1
    return tuple(dict(complete=True,events=n,active=a,raw_ticks=(l,h),all_rate_oracle_upper_ticks=u,
        fee_bits=8*(len(e.M.wire())-len(e.M.old)),minimum_active_fee_bits=8*(minimum_bytes(e.M)-len(e.M.old)),scale=1<<bits,receipt=e.receipt())for e,(l,h,u,a)in zip(E,S))


def minimum_bytes(M):
    # Gate encoded primitive numerator,denominator. Every active strict
    # rational has >=2 ULEB bytes; (1,2) attains this with identical body.
    return len(M.wire())-len(u(M.rate.numerator))-len(u(M.rate.denominator))+2

class GateAccumulator:
    """Fixed proper head gate-independent teacher trajectory. Directed
    dyadic accumulation of the existing generic G/C certificate; no
    full ratio histogram, no repeated DGR/old/graph replay to exclude.
    """
    def __init__(self,bits,L):
        if type(bits)is not int or bits<2:raise ValueError("actual moment precision")
        self.S=1<<bits;self.L=L;self.D=[[0,0]for _ in range(6)];self.events=self.active=self.neutral=self.misses=self.possible_positive=self.ambiguous_sign=0
    def add(self,B,h,n):
        L=self.L;self.events+=1;L.charge()
        if not n:return
        self.active+=1
        if not 0<=h<=n:raise ArithmeticError("actual positive graph tickets")
        S=self.S
        if not h:
            # Exact miss contributes -1 derivative and unit curvature.
            self.misses+=1
            for j in (1,3):self.D[j][0]+=S;self.D[j][1]+=S
            self.D[5]=[S,S]
            if L.bits is not None and self.D[1][1].bit_length()>L.bits:raise Refused("actual miss accumulator width")
            return
        # Directed rational d=hit/(total * old_p)-1, without constructing
        # a separate Fraction per head/moment/event.
        a,b=B
        d=n*b.numerator;e=n*a.numerator
        p=h*b.denominator-d;q=h*a.denominator-e
        if p==q==0:self.neutral+=1;return
        if q>0:self.possible_positive+=1
        if p<0<q:self.ambiguous_sign+=1
        x,y=max(0,p),max(0,q);w,z=max(0,-q),max(0,-p)
        for j,(ln,ld,hn,hd)in enumerate(((x,d,y,e),(w,e,z,d),(x*x,d*d,y*y,e*e),(w*w,e*e,z*z,d*d),(x,d,y,e),(w,e,z,d))):
            lo=(ln*S)//ld;hi=(hn*S+hd-1)//hd
            if j<4:self.D[j][0]+=lo;self.D[j][1]+=hi
            else:self.D[j][0]=max(self.D[j][0],lo);self.D[j][1]=max(self.D[j][1],hi)
            if L.bits is not None and max(self.D[j][0].bit_length(),self.D[j][1].bit_length())>L.bits:raise Refused("actual moment accumulator integer width")
    def finish(self):
        from proper_gate_gc import Moments
        return Moments(*(tuple(F(x,self.S)for x in q)for q in self.D),self.events,self.active,self.neutral,self.misses,self.possible_positive,self.ambiguous_sign)

def summarize(fields,old_mass_iter,engines,bits,*,owner_certified=False):
    E=tuple(engines);A=tuple(GateAccumulator(bits,e.L)for e in E)
    for row in source_rows(fields,old_mass_iter,E,owner_certified=owner_certified):
        for a,(h,n)in zip(A,row.tickets):a.add(row.old,h,n)
    return tuple(dict(complete=True,moments=a.finish(),minimum_cp_bytes=minimum_bytes(e.M),actual_cp_bytes=len(e.M.wire()),
        receipt=e.receipt(),limit=e.L.receipt())for a,e in zip(A,E))

