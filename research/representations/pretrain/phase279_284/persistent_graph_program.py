"""Portable variable-arity recurrent graph operation component.

Graph state from actual prior events; decoded reusable typed templates
create/merge/seal/drop handles, append occurrences and invoke learned
edge-local structural transductions. Guards read actual current observer
counts/residues. Invalid semantic handle/alias invocation is explicit
neutral transaction (no partial write); resource refusal is NOT neutral.
The outer actual raw provider supplies live/fresh handles and proper
next-symbol readout; this file is the recurrent memory component, not
a whole dataset-specific parser or full language model.
"""
from dataclasses import dataclass
from causal_native_package import u,blob,Reader as Code,finish,index
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from rooted_pattern_contract import Pattern,Edge
from persistent_incidence_memory import (Spec,Summary,Graph,fresh,append,transport,seal,drop,observe,dimension_bound,_uint)
from persistent_incidence_rewrite import Rewrite,closure,rewrite,direct

def _pat_wire(P,S):
    S.check_pattern(P)
    return u(len(P.types))+b"".join(u(0 if t is None else t+1)for t in P.types)+u(len(P.edges))+b"".join(e.wire(S)for e in P.edges)+u(len(P.roots))+b"".join(map(u,P.roots))
def _pat_read(R,S):
    T=tuple(x-1 if x else None for x in(R.uint()for _ in range(R.uint())));A=[]
    for _ in range(R.uint()):
        j,k=R.uint(),R.raw(1)[0]
        if k not in (0,1):raise ValueError("actual pattern alias flag")
        n=len(S.ports[index(j,len(S.ports))]);B=tuple(R.uint()for _ in range(n))if k else None
        A.append(Edge(j,tuple((R.uint(),R.uint())for _ in range(R.uint())),B))
    P=Pattern(T,tuple(A),tuple(R.uint()for _ in range(R.uint())));S.check_pattern(P);return P

@dataclass(frozen=True)
class Guard:
    observer:int
    bindings:tuple # sorted (actual pattern value var, local handle ref)
    compare:int # equality, inequality, <=, >=
    value:int
    def __post_init__(self):
        _uint(self.observer);_uint(self.value)
        if type(self.compare)is not int or self.compare not in (0,1,2,3)or type(self.bindings)is not tuple or tuple(sorted(set(v for v,r in self.bindings)))!=tuple(v for v,r in self.bindings):
            raise ValueError("actual finite recurrent observer guard")
        for v,r in self.bindings:_uint(v);_uint(r)
    @property
    def refs(self):return tuple(r for v,r in self.bindings)
    def check(self,P,types):
        X=P.patterns[index(self.observer,len(P.patterns))]
        for v,r in self.bindings:
            t=X.types[index(v,len(X.types))];a=types[index(r,len(types))]
            if t is not None and t!=a:raise ValueError("actual typed observer binding")
    def test(self,P,M,args,L):
        D={v:_live_ref(args,r)for v,r in self.bindings}
        z=observe(M,self.observer,L,D)if isinstance(M,Summary)else M.observe(P.patterns[self.observer],L,D,P.modulus)
        if self.compare==0:return z==self.value
        if self.compare==1:return z!=self.value
        if self.compare==2:return z<=self.value
        return z>=self.value
    def wire(self):
        return u(self.observer)+u(len(self.bindings))+b"".join(u(v)+u(r)for v,r in self.bindings)+bytes((self.compare,))+u(self.value)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())),R.raw(1)[0],R.uint())

@dataclass(frozen=True)
class Step:
    tag:int
    args:tuple
    guards:tuple=()
    # 0 fresh(namespace), 1 append(route,refs,copies),
    # 2 merge(refs with first representative), 3 seal(ref), 4 drop(ref),
    # 5 rewrite(op index, refs)
    def __post_init__(self):
        if type(self.tag)is not int or self.tag not in range(6)or type(self.args)is not tuple or type(self.guards)is not tuple or any(not isinstance(g,Guard)for g in self.guards):raise ValueError("actual recurrent template instruction")
        if self.tag==0 and self.guards:raise ValueError("actual fresh local slots always allocated")
    @property
    def refs(self):
        t,a=self.tag,self.args
        if t==0:return ()
        if t in (1,5):return a[1]
        return a
    def check(self,P,types):
        t,a=self.tag,self.args
        for g in self.guards:g.check(P,types)
        if any(type(r)is not int or not 0<=r<len(types)for r in self.refs):raise ValueError("actual prior local handle ref")
        if t==0:
            if len(a)!=1:_bad()
            return types+(_uint(a[0]),)
        if t==1:
            r,R,c=a;_uint(c)
            if tuple(types[i]for i in R)!=P.spec.ports[index(r,len(P.spec.ports))]:_bad()
        elif t==2:
            if len(a)<2 or len(set(types[r]for r in a))!=1:_bad()
        elif t in (3,4):
            if len(a)!=1:_bad()
        elif t==5:
            j,R=a
            if tuple(types[r]for r in R)!=P.rewrites[index(j,len(P.rewrites))].arg_types:_bad()
        return types
    def wire(self,P):
        t,a=self.tag,self.args;w=u(len(self.guards))+b"".join(g.wire()for g in self.guards)+bytes((t,))
        if t in (0,3,4):return w+u(a[0])
        if t==1:
            r,R,c=a;return w+u(r)+b"".join(map(u,R))+u(c)
        if t==2:return w+u(len(a))+b"".join(map(u,a))
        if t==5:
            j,R=a;return w+u(j)+b"".join(map(u,R))
        _bad()
    @classmethod
    def read(cls,R,P):
        G=tuple(Guard.read(R)for _ in range(R.uint()));t=R.raw(1)[0]
        if t in (0,3,4):return cls(t,(R.uint(),),G)
        if t==1:
            j=R.uint();A=tuple(R.uint()for _ in P.spec.ports[index(j,len(P.spec.ports))]);return cls(t,(j,A,R.uint()),G)
        if t==2:return cls(t,tuple(R.uint()for _ in range(R.uint())),G)
        if t==5:
            j=R.uint();A=tuple(R.uint()for _ in P.rewrites[index(j,len(P.rewrites))].arg_types);return cls(t,(j,A),G)
        _bad()

def _bad():raise ValueError("actual typed recurrent instruction")

@dataclass(frozen=True)
class Template:
    arg_types:tuple
    steps:tuple
    outputs:tuple=()
    def __post_init__(self):
        if type(self.arg_types)is not tuple or any(type(t)is not int or t<0 for t in self.arg_types)or type(self.steps)is not tuple or any(not isinstance(s,Step)for s in self.steps)or type(self.outputs)is not tuple:
            raise ValueError("actual reusable recurrent graph operation")
    @property
    def fresh_count(self):return sum(s.tag==0 for s in self.steps)
    def check(self,P):
        T=self.arg_types
        for s in self.steps:T=s.check(P,T)
        for r in self.outputs:index(r,len(T))
    def wire(self,P):
        self.check(P)
        return u(len(self.arg_types))+b"".join(map(u,self.arg_types))+u(len(self.steps))+b"".join(s.wire(P)for s in self.steps)+u(len(self.outputs))+b"".join(map(u,self.outputs))
    @classmethod
    def read(cls,R,P):
        T=tuple(R.uint()for _ in range(R.uint()));A=tuple(Step.read(R,P)for _ in range(R.uint()));return cls(T,A,tuple(R.uint()for _ in range(R.uint())))

@dataclass(frozen=True)
class Program:
    spec:Spec
    patterns:tuple # actual original observer bank; closure derived
    rewrites:tuple
    templates:tuple
    modulus:object=None
    def __post_init__(self):
        if not isinstance(self.spec,Spec)or type(self.patterns)is not tuple or type(self.rewrites)is not tuple or type(self.templates)is not tuple:raise ValueError("actual complete recurrent graph component")
        if self.modulus is not None and(type(self.modulus)is not int or self.modulus<2):raise ValueError("actual finite recurrent carrier")
        if len(set(self.patterns))!=len(self.patterns):raise ValueError("actual distinct original observer bank")
        for p in self.patterns:self.spec.check_pattern(p)
        for a in self.rewrites:
            if not isinstance(a,Rewrite):raise ValueError("actual edge transduction")
            a.check(self.spec)
        for t in self.templates:
            if not isinstance(t,Template):raise ValueError("actual recurrent operation")
            t.check(self)
    def wire(self):
        S=self.spec
        return b"PGM1"+u(len(S.ports))+b"".join(u(len(p))+b"".join(map(u,p))for p in S.ports)+u(0 if self.modulus is None else self.modulus)+u(len(self.patterns))+b"".join(blob(_pat_wire(p,S))for p in self.patterns)+u(len(self.rewrites))+b"".join(blob(r.payload(S))for r in self.rewrites)+u(len(self.templates))+b"".join(blob(t.wire(self))for t in self.templates)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"PGM1":raise ValueError("actual recurrent graph component wire")
        S=Spec(tuple(tuple(R.uint()for _ in range(R.uint()))for _ in range(R.uint())));q=R.uint()or None;P=[];A=[];T=[]
        for _ in range(R.uint()):
            b=R.blob();Q=Code(b);p=_pat_read(Q,S);finish(Q,_pat_wire(p,S));P.append(p)
        for _ in range(R.uint()):
            b=R.blob();Q=Code(b);a=Rewrite.read_payload(Q,S);finish(Q,a.payload(S));A.append(a)
        X=cls(S,tuple(P),tuple(A),(),q)
        for _ in range(R.uint()):
            b=R.blob();Q=Code(b);t=Template.read(Q,X);finish(Q,t.wire(X));T.append(t)
        X=cls(S,tuple(P),tuple(A),tuple(T),q);finish(R,X.wire());return X
    def complete_patterns(self,L):return closure(self.spec,self.patterns,self.rewrites,L)
    def _read(self,M,which,L,bindings=None):
        if isinstance(M,Summary):
            if M.spec!=self.spec or M.modulus!=self.modulus or M.patterns[:len(self.patterns)]!=self.patterns:raise ValueError("actual same summary observer bank")
            return observe(M,which,L,bindings)
        if not isinstance(M,Graph)or M.spec!=self.spec:raise ValueError("actual same direct memory")
        return M.observe(self.patterns[index(which,len(self.patterns))],L,bindings,self.modulus)
    def observe(self,M,which,L,bindings=None):
        index(which,len(self.patterns));return self._read(M,which,L,bindings)
    def invoke(self,M,which,args,new_handles,L):
        return invoke(self,M,self.templates[index(which,len(self.templates))],args,new_handles,L)
    def start(self,L,*,mode="auto",max_boundary=None,max_vertices=None,max_occurrences=None):
        """Resource-aware ordinary start. If a finite observer closure
        plus actual declared max-live boundary admits a smaller bounded
        named-state offer than direct, choose exact summary; otherwise
        direct. No invented prior/wall claim. Closure prep is charged.
        Fixed deployed operation bank only; new observer or unsupported
        edit demands actual direct graph or replay.
        """
        if mode not in ("auto","summary","direct"):raise ValueError("actual recurrent state route")
        for n in (max_boundary,max_vertices,max_occurrences):
            if n is not None:_uint(n)
        if mode=="direct"or(mode=="auto"and max_boundary is None):return Start(Graph.empty(self.spec),"direct",None,None)
        P=None
        try:
            P=self.complete_patterns(L)
            # Worst-case retained summary cells, excluding source/output
            # scratch. Exact count magnitude requires finite declared limb.
            bits=(self.modulus-1).bit_length()if self.modulus is not None else L.bits
            s=None
            if max_boundary is not None and bits is not None:
                s=2*max_boundary+sum(1+dimension_bound(self.spec,p,max_boundary)*(3+sum(1+len(self.spec.ports[e.route])for e in p.edges)+(bits+7)//8)for p in P)
            d=None
            if max_vertices is not None and max_occurrences is not None:
                # Actual direct multiplicities are NOT reduced mod q.
                # Each count <= total actual occurrences, independently
                # of the observer's finite residue carrier.
                dbits=max(1,max_occurrences.bit_length())
                a=max(map(len,self.spec.ports),default=0);d=4*max_vertices+max_occurrences*(2+a+(dbits+7)//8)
            if mode=="summary"or(s is not None and s<=L.cells-L.live and(d is None or s<d)):
                M=Summary.empty(self.spec,P,(),self.modulus);L.take(M.cells);L.release(M.cells)
                return Start(M,"summary",s,d)
            return Start(Graph.empty(self.spec),"direct",s,d)
        except Refused:
            if mode=="summary":raise
            return Start(Graph.empty(self.spec),"direct",None,None)

@dataclass(frozen=True)
class Start:
    state:object
    route:str
    summary_bound:object
    direct_bound:object

class _Inactive(Exception):pass
def _live_ref(A,r):
    h=A[index(r,len(A))]
    if h is None:raise _Inactive()
    return h

def _live(M):return M.live if isinstance(M,Summary)else M.live_types

@dataclass(frozen=True)
class Result:
    state:object
    active:bool
    outputs:tuple
    transport:tuple # actual prior boundary handle -> surviving handle or None

def invoke(P,M,T,args,new_handles,L):
    """Actual semantic transaction; resource failure raises. The
    returned remap is applied to ALL caller public addresses sharing
    the old actual handles, not just named local operands."""
    if not isinstance(T,Template):raise ValueError("actual reusable template")
    T.check(P)
    if isinstance(M,Summary):
        if M.spec!=P.spec or M.modulus!=P.modulus or M.patterns[:len(P.patterns)]!=P.patterns:raise ValueError("actual same recurrent memory")
    elif not isinstance(M,Graph)or M.spec!=P.spec:raise ValueError("actual same recurrent graph")
    B=dict(_live(M));A=tuple(args);N=tuple(new_handles);old=tuple(B);neutral=Result(M,False,(None,)*len(T.outputs),tuple((h,h)for h in old))
    if len(A)!=len(T.arg_types)or any(type(h)is not int or B.get(h)!=t for h,t in zip(A,T.arg_types))or len(N)!=T.fresh_count or len(set(N))!=len(N)or any(type(h)is not int or h<0 or h in B for h in N):
        return neutral
    U=list(A);D={h:h for h in old};Q=M;j=0;summary=isinstance(M,Summary);hold=Arena(L)
    # Original immutable state caller-owned; each new state is named while
    # subsequent transaction steps prepare their replacement.
    try:
        for s in T.steps:
            L.charge(1+len(s.refs)+len(s.guards))
            if not all(g.test(P,Q,U,L)for g in s.guards):continue
            t,a=s.tag,s.args;H=tuple(_live_ref(U,r)for r in s.refs);W=None
            if t==0:
                h=N[j];j+=1
                if h in dict(_live(Q)):raise _Inactive()
                W=fresh(Q,h,a[0])if summary else Q.fresh(h,a[0]);U.append(h)
            elif t==1:W=append(Q,a[0],H,a[2],L)if summary else Q.append(a[0],H,a[2],L)
            elif t==2:
                x=H[0];S=set(H);F={h:x if h in S else h for h,t0 in _live(Q)}
                W=transport(Q,F,L)if summary else Q.transport(F,L)
                U=[F[h]if h is not None else None for h in U];D={h:F[k]if k is not None else None for h,k in D.items()}
            elif t in (3,4):
                h=H[0]
                if t==3:W=seal(Q,h,L)if summary else Q.seal(h)
                else:W=drop(Q,h,L)if summary else Q.drop(h)
                U=[None if k==h else k for k in U];D={v:None if k==h else k for v,k in D.items()}
            elif t==5:
                op=P.rewrites[a[0]];W=rewrite(Q,op,H,L)if summary else direct(Q,op,H,L)
            else:_bad()
            # Retain immutable next state while dropping previous local
            # transaction state; original M owned by caller separately.
            if W is not Q:
                if W is not M:hold.add(W.cells)
                if Q is not M:hold.drop(Q.cells)
                Q=W
        O=tuple(_live_ref(U,r)for r in T.outputs)
        return Result(Q,True,O,tuple(sorted(D.items())))
    except _Inactive:return neutral
    finally:hold.close()

