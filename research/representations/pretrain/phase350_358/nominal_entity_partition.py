"""Exact occurrence-backbone quotient for the entity-node architecture.

Every observed current ROLE occurrence has a private canonical mention
ordinal, separate from public surface key and semantic entity. A
latent world is a typed partition of mention ordinals: each new
mention either starts a class or joins an existing class. The actual
direct PGM entity graph is the pushforward of the ONE observed
chronological relation backbone under this partition:
  surface associations SET; directed role relations COUNT;
  unique active tuple = classes of last actual mention tuple.
No merges of two already existing classes in this declared builder.

Arbitrary private-name graph edits require actual general NBI fallback.
This representation does not reduce worst-case Bell posterior support;
it removes per-world raw graph duplication and supports exact one-world
incremental deterministic updates. No source data or execution.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from itertools import product
from fractions import Fraction as F
from causal_native_package import index
from nominal_entity_builder import Builder,roles
from nominal_reification import Schema
from nominal_binding_kernel import World
from persistent_incidence_memory import Graph
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def _keys(S,post,values):
    A=S.post[index(post,len(S.post))];V=tuple(values)
    if len(V)!=len(A)or any(type(v)is not bytes for v in V):raise ValueError("actual complete typed post anchor values")
    return tuple(zip(A,V))

@dataclass(frozen=True)
class Backbone:
    S:Schema
    mentions:tuple=() # actual (namespace,opaque public anchor key)
    relations:tuple=() # (post route,prior mention tuple,current mention tuple)
    active:tuple=()
    anchors:tuple=()
    def next(self,post,values):
        """One actual observed event geometry independent of any
        latent identity choices. Descriptor owner shares ONCE among
        all current partition worlds. No target known at prior read."""
        K=_keys(self.S,post,values);r=roles(self.S,post)
        if r is None:return Backbone(self.S,self.mentions,self.relations,self.active,tuple(sorted(set(self.anchors)|set(K)))),()
        X=tuple(K[i]for i in r.prior)
        if tuple(self.mentions[i]for i in self.active)!=X:raise ValueError("actual owner previous argument chronology")
        Y=tuple(K[i]for i in r.current);J=tuple(range(len(self.mentions),len(self.mentions)+len(Y)))
        return Backbone(self.S,self.mentions+Y,self.relations+((post,self.active,J),),J,tuple(sorted(set(self.anchors)|set(K)))),J
    @property
    def cells(self):return 3+sum(2+len(w)for t,w in self.mentions)+sum(2+len(x)+len(y)for p,x,y in self.relations)+sum(2+len(w)for t,w in self.anchors)

@dataclass(frozen=True)
class Partition:
    labels:tuple=() # canonical first mention representative per class
    def check(self,T):
        if len(self.labels)!=len(T.mentions):raise ValueError("actual same observed occurrence backbone")
        for i,z in enumerate(self.labels):
            if type(z)is not int or not 0<=z<=i or self.labels[z]!=z or T.mentions[i][0]!=T.mentions[z][0]:raise ValueError("actual canonical typed entity partition")
        return self
    def extend(self,T,U,J,target=None):
        """Fresh current roles each distinct; reuse chooses actual
        ordered tuple of EXISTING typed classes. No arbitrary numeric
        private label inserted or older class merged."""
        self.check(T)
        if T.S!=U.S or U.mentions[:len(T.mentions)]!=T.mentions or J!=tuple(range(len(T.mentions),len(U.mentions))):raise ValueError("actual append-only shared occurrence backbone")
        Z=J if target is None else tuple(target)
        if len(Z)!=len(J):raise ValueError("actual current entity role arity")
        if target is not None:
            for i,z in zip(J,Z):
                if type(z)is not int or not 0<=z<len(self.labels)or self.labels[z]!=z or U.mentions[i][0]!=T.mentions[z][0]:raise ValueError("actual previous private entity class target")
        return Partition(self.labels+Z)

class View:
    """Exact mutable quotient graph sufficient statistics for actual
    entity builder operations/reads. Never stores raw spelling beyond
    actual provider opaque anchor keys. Named state owner; arbitrary
    general graph queries can materialize exact World as fallback.
    """
    def __init__(self,S,L):
        self.S=S;self.L=L;self.H=Arena(L);self.types={};self.surface=defaultdict(set);self.by=defaultdict(set);self.rel=defaultdict(lambda:defaultdict(Counter));self.anchors=set();self.active=();self.last=();self.next_id=0;self.valid=True
    def _key(self,k):
        if k not in self.anchors:self.H.add(3+len(k[1]));self.anchors.add(k)
    def _entity(self,z,t):
        if z not in self.types:self.H.add(3);self.types[z]=t
        elif self.types[z]!=t:raise ValueError("actual same typed private entity")
    def _surface(self,z,k):
        self._key(k);self._entity(z,k[0])
        if k not in self.surface[z]:self.H.add(4);self.surface[z].add(k);self.by[k].add(z)
    def _relation(self,post,X,Y):
        self.L.charge(1+len(X)+len(Y));D=self.rel[post]
        if X not in D:self.H.add(2+len(X));D[X]=Counter()
        Q=D[X]
        if Y not in Q:self.H.add(2+len(Y))
        a=Q[Y];b=a+1
        if self.L.bits is not None and b.bit_length()>self.L.bits:raise Refused("actual relational occurrence count limb")
        self.H.add(max(0,(b.bit_length()+63)//64-(a.bit_length()+63)//64));Q[Y]=b
    def append(self,post,values,target=None):
        if not self.valid:raise Refused("actual entity quotient invalidated")
        r=roles(self.S,post);K=_keys(self.S,post,values);L=self.L
        try:
            for k in K:self._key(k)
            if r is None:return ()
            X=tuple(K[i]for i in r.prior);Y=tuple(K[i]for i in r.current)
            if X!=self.last or len(self.active)!=len(X):raise ValueError("actual same observed prior role chronology")
            Z=tuple(range(self.next_id,self.next_id+len(Y)))if target is None else tuple(target)
            if len(Z)!=len(Y)or target is not None and any(self.types.get(z)!=k[0]for z,k in zip(Z,Y)):raise ValueError("actual existing typed selected entity tuple")
            self.next_id+=len(Y)
            for z,k in zip(Z,Y):self._surface(z,k)
            self._relation(post,self.active,Z);self.active=Z;self.last=Y
            return Z
        except BaseException:self.valid=False;raise
    @classmethod
    def build(cls,T,P,L):
        P.check(T);V=cls(T.S,L)
        try:
            for k in T.anchors:V._key(k)
            for i,k in enumerate(T.mentions):V._surface(P.labels[i],k)
            for j,X,Y in T.relations:V._relation(j,tuple(P.labels[i]for i in X),tuple(P.labels[i]for i in Y))
            V.active=tuple(P.labels[i]for i in T.active);V.last=tuple(T.mentions[i]for i in T.active);V.next_id=len(T.mentions);return V
        except BaseException:V.close();raise
    def close(self):
        self.valid=False;self.types.clear();self.surface.clear();self.by.clear();self.rel.clear();self.anchors.clear();self.H.close()
    def address_targets(self,post,values):
        K=_keys(self.S,post,values);r=roles(self.S,post)
        if r is None:return iter(())
        # Surface SET weight1; each actual ordered tuple is one
        # distinct witness, aliases allowed across repeated roles.
        return ((tuple(X),1)for X in product(*(tuple(self.by.get(K[i],()))for i in r.current)))
    def unique_address(self,post,values):
        K=_keys(self.S,post,values);r=roles(self.S,post)
        if r is None:return None
        A=tuple(self.by.get(K[i],())for i in r.current)
        if any(len(a)!=1 for a in A):return None
        return tuple(next(iter(a))for a in A)
    def neighbors(self,source):
        """Actual active entity tuple, prior directed relation target
        counts. Same address can have many different private entities."""
        return tuple(self.rel.get(source,{}).get(self.active,{}).items())
    def targets(self,source,mode,pre):
        """Actual directed source relation projection. mode 0 public
        source-address vs 1 active variable vs 2 detached. Return
        exact target entity tuple multiplicities."""
        if not self.valid:raise Refused("actual entity quotient invalidated")
        r=roles(self.S,source);D=self.rel.get(source,{})
        if r is None:raise ValueError("actual active relation source")
        if mode==1:return self.neighbors(source)
        if mode not in(0,2):raise ValueError("actual declared entity read mode")
        if mode==0:
            if len(pre)!=len(r.prior_types):raise ValueError("actual typed public prior context")
            K=tuple(zip(r.prior_types,pre))
            if any(w is None for t,w in K):return ()
        Q=Counter();H=Arena(self.L)
        try:
            for X,D0 in D.items():
                self.L.charge(1+len(X))
                if mode==0 and any(k not in self.surface[z]for z,k in zip(X,K)):continue
                for Y,n in D0.items():
                    self.L.charge()
                    if Y not in Q:H.add(2+len(Y))
                    Q[Y]+=n
                    if self.L.bits is not None and Q[Y].bit_length()>self.L.bits:raise Refused("actual projected relation count limb")
            return tuple(Q.items())
        finally:H.close()
    def renders(self,source,mode,pre,route,render_id,renderer,allowed=None):
        """Every actual prior render path, exact occurrence weight
        times fixed renderer ticket. Surface role aliases are ordered
        Cartesian choices just as actual positive PGM join; repeated
        entity labels preserve actual shared identity (surface values
        may differ by role). Never filter by observed target here."""
        for Y,n in self.targets(source,mode,pre):
            for K in product(*(tuple(self.surface[z])for z in Y)):
                self.L.charge(1+len(K));V=renderer(route,render_id,tuple(K))if renderer is not None else ((K[0][1],1),)
                if V is None:continue
                for w,p in V:
                    if type(w)is not bytes or type(p)is not int and not isinstance(p,F)or p<=0:raise ValueError("actual positive finite render path")
                    if allowed is not None and not allowed(route,w):continue
                    q=F(n)*F(p)
                    if self.L.bits is not None and max(q.numerator.bit_length(),q.denominator.bit_length())>self.L.bits:raise Refused("actual entity render weight limb")
                    yield Y,w,q
    def graph(self,layout):
        """General same-law actual PGM graph materialization at a
        completed event boundary (no transient pending marker).
        Internal private label ordinals are alpha-names, not content.
        layout must be actual same NodeBuilder role schema."""
        if not self.valid or layout.S!=self.S:raise ValueError("actual same entity graph layout")
        P=layout.finish().P;K=tuple(sorted(self.anchors));B={k:i for i,k in enumerate(K)};Q={z:len(K)+i for i,z in enumerate(sorted(self.types))};V=tuple((B[k],k[0])for k in K)+tuple((Q[z],layout.Etype[self.types[z]])for z in sorted(Q));E=[]
        for z,A in self.surface.items():
            for k in A:E.append(((layout.surface[k[0]],(Q[z],B[k])),1))
        for j,R in self.rel.items():
            for X,D in R.items():
                for Y,n in D.items():E.append(((layout.relation[j],tuple(Q[z]for z in X+Y)),n))
        if self.active:
            T=tuple(self.types[z]for z in self.active);E.append(((layout.active[T],tuple(Q[z]for z in self.active)),1))
        G=Graph(P.spec,tuple(sorted(V)),tuple((i,i)for i,t in sorted(V)),tuple(sorted(E)),len(V));return World(G,tuple((k,B[k])for k in K))

@dataclass(frozen=True)
class Contract:
    S:Schema
    pre:int
    post:int
    source:int
    render:object
    same_address:bool=True
    read_mode:int=1
    bind_posts:object=None
    def binds(self):return (self.post,)if self.bind_posts is None else tuple(self.bind_posts)
    def model(self,head=None):
        from nominal_unique_binding import proposal
        return proposal(self.S,self.pre,self.post,self.source,self.render,head_row=head,same_address=self.same_address,read_mode=self.read_mode,bind_posts=self.binds())
    def check(self,M):
        # Exact actual full decoded builder law, not class-name guess.
        if M.wire()!=self.model(M.base.routes[self.pre].row).wire():raise ValueError("actual general NDU graph fallback required")
        return M

class UniqueEngine:
    """Exact direct sufficient view for CERTIFIED generated NDU model.
    One world; no full graph/canonicalization per event. Positive head
    rates with fixed support don't change deterministic update. All
    general patterns/point-template edits outside exact Contract use
    actual NDU Filter fallback. Optional Backbone retained for parity.
    """
    def __init__(self,M,C,L,*,provider_token,owner_certified=False,renderer=None,allowed=None,keep_backbone=False,render_projection=None):
        if owner_certified is not True or provider_token is None or type(keep_backbone)is not bool:raise ValueError("actual same decoded provider contract")
        if C.render is not None and renderer is None:raise ValueError("actual paid renderer operation required")
        self.M=C.check(M);self.C=C;self.L=L;self.renderer=renderer;self.allowed=allowed;self.render_projection=render_projection;self.keep=keep_backbone;self.V=View(C.S,L);self.T=Backbone(C.S)if keep_backbone else None;self.P=Partition()if keep_backbone else None;self.B=Arena(L);self.valid=True;self.stats=Counter()
        if self.keep:self.B.add(self.T.cells)
    def close(self):self.valid=False;self.V.close();self.B.close()
    def _reset(self):
        self.V.close();self.V=View(self.C.S,self.L);self.B.close()
        if self.keep:self.T=Backbone(self.C.S);self.P=Partition();self.B.add(self.T.cells)
    def observe(self,route,pre,word,old_mass,post,values,reset):
        """Actual target mass Q(w)=a·B(w)+h, then unique deterministic
        matching effect update. Every recipe denominator from complete
        prior render paths; target is used ONLY after those paths exist.
        Return exact a,h and actual source relative interval. No full
        raw dictionary or private graph world copy."""
        if not self.valid or type(word)is not bytes or type(reset)is not bool or not 0<old_mass[0]<=old_mass[1]<=1:raise ValueError("actual complete observed deterministic entity event")
        C=self.C;V=self.V;R=self.M.base.routes[index(route,len(self.M.base.routes))];chosen=None;ambiguous=False;a=F(1);h=F(0);n=z=F(0);active=False
        if self.allowed is not None and not self.allowed(route,word):raise ValueError("actual observed stopped word domain")
        try:
            if route==C.pre and any(i==1 for i,t in R.row.terms):
                if self.render_projection is not None:
                    n,z,chosen,ambiguous=self.render_projection(V,C.source,C.read_mode,pre,route,C.render,self.renderer,self.allowed,word,post in C.binds()and not reset)
                    n,z=F(n),F(z)
                    if not 0<=z<=n or type(ambiguous)is not bool or chosen is not None and type(chosen)is not tuple:raise ValueError("actual exact owner-certified render projection row")
                else:
                    for Y,w,q in V.renders(C.source,C.read_mode,pre,route,C.render,self.renderer,self.allowed):
                        n+=q
                        if w==word:
                            z+=q
                            if post in C.binds()and not ambiguous:
                                if chosen is None:chosen=Y
                                elif chosen!=Y:ambiguous=True
                        if self.L.bits is not None and max(n.numerator.bit_length(),n.denominator.bit_length(),z.numerator.bit_length(),z.denominator.bit_length())>self.L.bits:raise Refused("actual normalized render mass limb")
                if n:
                    d=dict(R.row.terms);k=sum(d.values());a=F(d[0],k);h=F(d[1],k)*z/n;active=True
            r=roles(C.S,post);target=None
            if not reset and r is not None:
                if chosen is not None and not ambiguous:
                    target=chosen;self.stats["unique_render_effect"]+=1
                elif C.same_address and post==C.post:
                    target=V.unique_address(post,values)
                    self.stats["unique_address"if target is not None else"fresh"]+=1
                else:self.stats["fresh"]+=1
            if reset:self._reset()
            else:
                if self.keep:
                    T,J=self.T.next(post,values);P=self.P.extend(self.T,T,J,target if J else None);self.B.add(T.cells+len(P.labels));self.B.drop(self.T.cells+len(self.P.labels));self.T=T;self.P=P
                V.append(post,values,target)
            self.stats["events"]+=1;self.stats["active"]+=int(active);self.stats["hit"]+=int(bool(z));self.stats["ambiguous_render"]+=int(ambiguous)
            return dict(a=a,h=h,relative=(a+h/F(old_mass[1]),a+h/F(old_mass[0])),active=active,renderer_hit=z,renderer_total=n)
        except BaseException:self.valid=False;raise

