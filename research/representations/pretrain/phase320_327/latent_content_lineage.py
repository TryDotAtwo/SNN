"""Demand-directed typed copy lineages for content-aware state birth.

Different structural constructors are NOT equated. A newly lifted
coordinate follows the ACTUAL default clone input role: first input
with the same output type, or constant zero if none. This gives a
well-founded typed parent forest on enriched source terms. Selecting
one cloned operation to write coordinate 1 yields OR over its actual
calls on that exact lineage (other default copies preserve it).
Arbitrary other clone maps/coupled multi-axis births require full
term interpretation, not this OR certificate.

Source-native public content predicates compare setwise occurrence on
two actual same-state residual lineages. No arbitrary per-byte mask,
no replay per demand, no finite quality claim. Actual decoded clone
routing and full paid likelihood verification remain authority.
"""
from dataclasses import dataclass
from collections import Counter
from itertools import product
from causal_native_package import index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_content_code import Code,Node,predicates
from latent_stack_content import Model,Router
from latent_content_terms import interpret
from latent_stack_language import Tickets
from latent_axis_lift import lift,Clone

def parent(D,i):
    """Actual default new-axis copy input role, no inferred alignment."""
    t=D.terms[index(i,len(D.terms))]
    if t.op<0:return None
    o=D.M.ops[t.op]
    for p,a in enumerate(o.inputs):
        if a==t.type:return t.args[p]
    return None

class Masks:
    """Packed raw content-ID sets when admitted by actual limb cap,
    sparse exact fallback otherwise. IDs remain source-private."""
    def __init__(self,n,L):self.n=n;self.L=L;self.packed=L.bits is None or n<=L.bits
    @property
    def zero(self):return 0 if self.packed else frozenset()
    def one(self,i):return 1<<index(i,self.n)if self.packed else frozenset((index(i,self.n),))
    def union(self,x,y):
        self.L.charge(max(1,(self.n+63)//64)if self.packed else 1+len(x)+len(y));return x|y
    def intersects(self,x,y):
        self.L.charge(max(1,(self.n+63)//64)if self.packed else 1+min(len(x),len(y)));return bool(x&y)
    def difference(self,x,y):
        self.L.charge(max(1,(self.n+63)//64)if self.packed else 1+len(x)+len(y));return x&~y if self.packed else x-y
    def contains(self,x,i):return bool(x&(1<<i))if self.packed else i in x
    def cells(self,x):return 1+(x.bit_length()+7)//8 if self.packed else 1+len(x)

class Lineage:
    """Demand-lazy shared support memo of actual structural operation
    and public argument positions along default typed copy ancestry.
    Exact sparse walk fallback sheds memo on named retention refusal,
    never reprocesses raw source or alters any support.
    """
    def __init__(self,D,M,*,interpretation=None):
        self.D=D;self.M=M;self.L=D.L;self.W=D.W;self.I=interpret(D,M)if interpretation is None else interpretation;self.mask=Masks(len(D.public),D.L);self.A=Arena(D.L);self.memo={};self.cached=True;self.stats=Counter();self.global_slots=None
        if len(self.I.colors)!=len(D.terms)or len(self.I.labels)!=len(D.public):raise ValueError("actual complete source content interpretation")
    def _extend(self,S,i):
        t=self.D.terms[i]
        if t.op>=0:
            for p,c in enumerate(t.content):
                k=t.op,p;S[k]=self.mask.union(S.get(k,self.mask.zero),self.mask.one(c))
        return S
    def _size(self,S):return 1+sum(2+self.mask.cells(v)for k,v in S.items())
    def _walk(self,i):
        S={};A=Arena(self.L)
        try:
            while i is not None:
                self.W.charge(1,kind="actual typed copy lineage walk");self.L.charge();self.stats["walk_vertices"]+=1
                # Track complete previous/new support geometry.
                n=self._size(S);self._extend(S,i);m=self._size(S)
                if m>n:A.add(m-n)
                i=parent(self.D,i)
            return tuple(sorted(S.items()))
        finally:A.close()
    def support(self,i):
        if not self.cached:return self._walk(i)
        P=[];H=Arena(self.L);j=i
        try:
            while j is not None and j not in self.memo:
                self.W.charge(1,kind="actual typed source copy lineage path");self.L.charge();H.add(1);P.append(j);j=parent(self.D,j)
            S={}if j is None else dict(self.memo[j])
            for j in reversed(P):
                self._extend(S,j);Q=tuple(sorted(S.items()));self.A.add(self._size(S));self.memo[j]=Q;self.stats["memo_vertices"]+=1
            return self.memo[i]
        except Refused as e:
            if str(e)!="retained vector cells":raise
            self.memo.clear();self.A.close();self.cached=False;self.stats["memo_shed"]+=1
        finally:H.close()
        return self._walk(i)
    def catalogue(self):
        """One actual complete term geometry scan, not model replay.
        No content-specific proposal if condition is constant on every
        observed use of that structural op/argument (source-equivalent
        to structural whole-op selection for initial one-arg router)."""
        if self.global_slots is not None:return self.global_slots
        S={}
        for i in range(len(self.D.terms)):
            self.W.charge(1,kind="actual complete content argument slot support");self.L.charge();self._extend(S,i)
        self.A.add(self._size(S));self.global_slots=S;return S
    def witness(self,i,op,p,mask):
        while i is not None:
            self.W.charge(1,kind="actual typed source write witness");self.L.charge();t=self.D.terms[i]
            if t.op==op and self.mask.contains(mask,t.content[p]):return i
            i=parent(self.D,i)
        raise AssertionError("actual support occurrence missing")
    def close(self):self.memo.clear();self.A.close()

@dataclass(frozen=True)
class Condition:
    leaf:object # old Code label split; None existing code
    test:object
    branch:object # which predicate direction receives NEW label
    label:object # existing shifted code, if no split
    mask:object # actual private set of raw content IDs

def conditions(X,tests=None,*,records):
    """Actual source native predicate conditions, both feasible branch
    orientations; identical source ID sets deduplicated by actual
    Code physical predicate syntax. Existing label including missing
    root0 is a separate actual code-route proposal."""
    D=X.D;M=X.M;L=X.L;A=Arena(L);R=[];reason=None
    if tests is None:
        z=predicates(tuple(D.public[1:]),tuple(range(-1,len(M.features))),L,records);tests=z["tests"];reason=z["reason"]
    labels={};seen={}
    try:
        for i,c in enumerate(X.I.labels):
            labels[c]=X.mask.union(labels.get(c,X.mask.zero),X.mask.one(i))
        for c,m in sorted(labels.items()):A.add(4+X.mask.cells(m));R.append(Condition(None,None,None,c,m))
        for t in tests:
            p={}
            for i,v in enumerate(D.public[1:],1):
                c=X.I.labels[i];q=t.apply(v.features,v.y,L);k=c,q;p[k]=X.mask.union(p.get(k,X.mask.zero),X.mask.one(i))
            for (c,b),m in p.items():
                if (c,not b)not in p:continue
                k=c,m
                old=seen.get(k)
                if old is None:
                    if len(R)>=records:raise Refused("actual source lineage condition records")
                    A.add(4+X.mask.cells(m));seen[k]=len(R);R.append(Condition(c-1,t,b,None,m))
                elif (len(t.wire()),t.wire(),b)<(len(R[old].test.wire()),R[old].test.wire(),R[old].branch):
                    R[old]=Condition(c-1,t,b,None,m)
    except Refused as e:reason=reason or str(e)
    finally:A.close()
    return tuple(R),reason

@dataclass(frozen=True)
class Offer:
    op:int
    position:int
    condition:Condition
    priority:object
    demands:int
    source_pair:tuple
    active_term:int
    active_side:int

def proposals(X,demands,*,tests=None,records):
    """Actual same-type/current-state contrast source pairs may have
    different structural constructors. Compare exact typed ancestor
    supports, not only coincident immediate constructors. A candidate
    active condition appearing on one lineage but not the other is a
    concrete one-register OR-write witness. For existing multi-arg
    router context, actual routed clone all-use check still required.
    """
    D=X.D;I=X.I;L=X.L;W=X.W;O={};A=Arena(L);C,reason=conditions(X,tests,records=records);done=0
    G=X.catalogue()
    try:
        for w,u,v,y in demands:
            if not 0<=u<len(D.terms)or not 0<=v<len(D.terms)or D.terms[u].type!=D.terms[v].type or I.colors[u]!=I.colors[v]or w<=0:raise ValueError("actual same-state fitted residual")
            S=dict(X.support(u));T=dict(X.support(v));H=Arena(L)
            try:
                H.add(X._size(S)+X._size(T))
                for k in S.keys()|T.keys():
                    a,b=S.get(k,X.mask.zero),T.get(k,X.mask.zero)
                    if a==b:continue
                    g=G.get(k,X.mask.zero)
                    for c in C:
                        W.charge(1,kind="actual typed lineage content condition contrast")
                        x,y=X.mask.intersects(a,c.mask),X.mask.intersects(b,c.mask)
                        if x==y:continue
                        if not X.mask.difference(g,c.mask):
                            X.stats["source_constant_slot"]+=1;continue
                        z=k,c;R=O.get(z)
                        if R is None:
                            if len(O)>=records:raise Refused("actual lineage content offer records")
                            i=X.witness(u if x else v,k[0],k[1],c.mask);A.add(8+X.mask.cells(c.mask));O[z]=[w,1,(u,v),i,0 if x else 1]
                        else:R[0]+=w;R[1]+=1
                done+=1
            finally:H.close()
    except Refused as e:reason=reason or str(e)
    finally:A.close()
    R=tuple(Offer(k[0],k[1],c,w,n,p,i,b)for (k,c),(w,n,p,i,b)in O.items())
    def key(a):
        c=a.condition
        return -a.priority,-a.demands,a.op,a.position,c.label if c.label is not None else -1,c.leaf if c.leaf is not None else -1,b""if c.test is None else c.test.wire(),bool(c.branch)
    return dict(offers=tuple(sorted(R,key=key)),demands=done,conditions=len(C),receipt=dict(X.stats,packed_masks=X.mask.packed),reason=reason,
                scope="actual typed copy-lineage OR condition proposals, overlapping priority not paid likelihood")

def oriented_split(M,c):
    """Both actual predicate directions can receive NEW code descendant.
    This avoids mistakenly cloning old parent class (which would also
    affect new inherited child). Neutral class partition otherwise same."""
    if c.test is None:return M,c.label
    B,new=M.split(c.leaf,c.test)
    if not c.branch:
        def swap(x):
            if x&1:return x
            if x//2==c.leaf:return 2*new
            if x//2==new:return 2*c.leaf
            return x
        C=Code(tuple(Node(n.test,swap(n.no),swap(n.yes))for n in B.code.nodes),swap(B.code.root))
        B=Model(B.base,C,B.inherit,B.routers)
    return B,new+1

def isolated_clone(M,op,args,key,L,cap):
    """Actual finite-domain exact physical override selected only at
    specified full code tuple, even if that tuple has descendants.
    Existing wildcard/ancestor routes preserved elsewhere. Process
    exact tuples by increasing fixed specificity: added exact row can
    affect only itself and descendants (strictly GREATER depth).
    No all-context enumeration if actual cap refuses; defer offer.
    """
    R=M.D[op]
    if R.args!=tuple(args)or len(key)!=len(args):raise ValueError("actual complete router key")
    old=R.resolve(key,M.parents,L);i=len(M.ops);B=M.with_ops(M.ops+(M.ops[old],));D=dict(R.rows);D[tuple(key)]=i
    A=(0,)+tuple(x+1 for x in M.code.labels);n=1
    for _ in args:
        if n>cap//len(A):raise Refused("actual complete code-domain isolation extent")
        n*=len(A)
    depth={}
    for a in A:
        v=a;d=0
        while v in M.parents:v=M.parents[v];d+=1
        depth[a]=d
    H=Arena(L)
    try:
        H.add(n*(1+len(args)));Q=sorted(product(A,repeat=len(args)),key=lambda X:(sum(depth[x]for x in X),X))
        for X in Q:
            L.charge(1+len(X));r=Router(op,R.args,tuple(sorted(D.items())))
            want=i if X==tuple(key)else R.resolve(X,M.parents,L)
            if r.resolve(X,M.parents,L)!=want:H.add(1+len(X));D[X]=want
        S=Router(op,R.args,tuple(sorted(D.items())));Q=tuple(sorted(tuple(x for x in B.routers if x.op!=op)+(S,),key=lambda x:x.op))
        return Model(B.base,B.code,B.inherit,Q),i
    finally:H.close()

def birth(D,M,offer,L,records,*,physical_cap=None):
    """Actual neutral public code/route construction then isolated
    physical operation clone and smallest binary state-axis lift.
    Returns actual complete model and source-demand witness. Native
    all-use OR evaluator or direct exact interpret verifies colors."""
    B,c=oriented_split(M,offer.condition);R=B.D.get(offer.op);A=()if R is None else R.args
    if offer.position not in A:B=B.expand_router(offer.op,A+(offer.position,))
    r=B.D[offer.op];t=D.terms[offer.active_term]
    if t.op!=offer.op:raise ValueError("actual typed lineage active constructor")
    def label(i):
        if not i:return 0
        x=D.public[i];return B.code.value(x.features,x.y,L)+1
    key=tuple(label(t.content[p])for p in r.args)
    if key[r.args.index(offer.position)]!=c:raise ValueError("actual selected new/old code argument witness")
    C,j=isolated_clone(B,offer.op,r.args,key,L,records)
    Z,S=lift(C,C.ops[j].output,2,Tickets(((0,1),)),L,records,clones=((j,Clone.constant(1)),))
    cp=Z.wire()
    if physical_cap is not None and len(cp)>physical_cap:return None
    return dict(model=Z,cp=cp,physical_op=j,axis_type=C.ops[j].output,key=key,source_pair=offer.source_pair,receipt=S)

