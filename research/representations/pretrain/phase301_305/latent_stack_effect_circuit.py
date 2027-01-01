"""Exact all-use effect circuit for a declared latent stack language.

Same actual raw causal Clock/dispatch and typed operation signatures
as LSP1. Structure fixed for numerical prior/head/kernel edits; a
changed public action route or type signature requires new actual
trace (no baseline-only path assumption). Each node is sparse matrix
effect, not an independent posterior. Actual physical operation IDs
remain tied even when two current numeric tables happen to be equal.
This is a source optimizer/execution representation, not new CP.
"""
from dataclasses import dataclass
from collections import Counter
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from raw_graph_language import Clock,STOP
from latent_stack_language import matrix_compose,effect

@dataclass(frozen=True)
class Node:
    kind:int # 0 prior,1 emission diagonal,2 composed,3 typed operation
    args:tuple
    children:tuple
    shape:tuple
    deps:int # physical prior/head/operation dependency mask

class Trace:
    """Actual owner-bound complete input prefix/field trace. No answer
    or future raw symbols in dispatch. Full mode only; detached/hard
    comparator uses actual neutral Engine, not this global mass law.
    If refused, source Engine is general exact streaming fallback."""
    def __init__(self,M,L,source_token):
        if M.mode or source_token is None:raise ValueError("actual full latent structural source")
        self.M=M;self.contract=M.structural();self.L=L;self.source_token=source_token;self.clock=Clock(M,L);self.H=Arena(L);self.nodes=[];self.I={};self.roots=Counter();self.frames=[];self.events=0;self.sealed=False;self.valid=True;self.segment_events=0
        try:
            self.prior=self._node(0,(),(),(1,M.types[M.initial].dim),1)
            self.frames=[(M.initial,self.prior)]
        except BaseException:self.close();raise
    def _node(self,k,args,children,shape,deps=0):
        self.L.charge(1+len(children));K=(k,args,children,shape)
        j=self.I.get(K)
        if j is not None:return j
        for c in children:deps|=self.nodes[c].deps
        self.H.add(5+len(args)+len(children)+(deps.bit_length()+63)//64)
        j=len(self.nodes);self.I[K]=j;self.nodes.append(Node(k,args,children,shape,deps));return j
    def _compose(self,a,b):
        A,B=self.nodes[a],self.nodes[b]
        if A.shape[1]!=B.shape[0]:raise AssertionError("actual typed effect composition")
        return self._node(2,(),(a,b),(A.shape[0],B.shape[1]))
    def _end(self):
        X=self.frames[0][1]
        for _,j in self.frames[1:]:X=self._compose(X,j)
        if X not in self.roots:self.H.add(2)
        self.roots[X]+=1
        self.frames=[(self.M.initial,self.prior)];self.segment_events=0
    def add(self,y,b):
        if not self.valid or self.sealed or type(y)is not int or not 0<=y<=STOP or not 0<b[0]<=b[1]<=1:raise ValueError("actual observed source byte and old target")
        try:
            M=self.M;S=tuple(t for t,j in self.frames);V=self.clock.features();P=M.dispatch(S,V,y,self.L)
            t,j=self.frames[-1];d=M.types[t].dim
            # Same numeric old bound may hash-cons only with same
            # physical state-head and observed symbol identity.
            e=self._node(1,(t,y,tuple(b)),(),(d,d),1<<(1+t))
            self.frames[-1]=(t,self._compose(j,e))
            for i in P:
                o=M.ops[i];k=len(o.inputs);t,j=self.frames[-k];C=tuple(v for _,v in self.frames[1-k:]if k>1)
                a=self._node(3,(i,),C,(M.types[t].dim,M.types[o.output].dim),1<<(1+len(M.types)+i))
                if o.mode:self.frames.append((o.output,a))
                else:
                    del self.frames[-k:];self.frames.append((o.output,self._compose(j,a)))
            self.events+=1;self.segment_events+=1
            if self.clock.commit(y):self._end()
        except BaseException:self.valid=False;raise
    def seal(self,expected_events):
        if not self.valid or self.sealed or self.M.structural()!=self.contract or self.events!=expected_events or self.events<1:raise ValueError("actual complete declared source extent")
        if self.segment_events:self._end()
        self.sealed=True;self.clock.close();return self
    def check(self,M):
        if not self.valid or not self.sealed or M.structural()!=self.contract:raise ValueError("actual same public schedule/typed operation structure")
    def close(self):
        self.valid=False;self.clock.close();self.nodes.clear();self.I.clear();self.roots.clear();self.frames.clear();self.H.close()
    def quote(self):
        """Conservative dense retained effect cells, named only; exact
        resource decisions use actual computed sparse cells. Rational
        limbs, temporary rows and physical AS separately owned."""
        return dict(nodes=len(self.nodes),roots=len(self.roots),segments=sum(self.roots.values()),events=self.events,dense=sum(a*(1+3*b)for a,b in (n.shape for n in self.nodes)))

def cells(X):return len(X)+3*sum(map(len,X))

def value(T,M,i,values,A,H):
    n=T.nodes[i];k=n.kind
    if k==0:
        X=(M.prior.probs(A,("prior",)),);H.add(cells(X));return X
    if k==1:
        t,y,b=n.args;K=M.types[t].dim;H.add(4*K);V=M.heads[t].evaluator(M.types[t],y,A.bound(*b),A,t)
        return tuple(((i,V(i)),)for i in range(K))
    if k==2:return matrix_compose(*(values[j]for j in n.children),A,H)
    if k==3:return effect(M,M.ops[n.args[0]],tuple(values[j]for j in n.children),A,H,n.args[0])
    raise AssertionError("actual effect circuit node")

def changed(old,new):
    if old.structural()!=new.structural():raise ValueError("actual same public structural circuit")
    z=int(old.prior!=new.prior)
    for i,(a,b)in enumerate(zip(old.heads,new.heads)):
        if a!=b:z|=1<<(1+i)
    for i,(a,b)in enumerate(zip(old.ops,new.ops)):
        if a!=b:z|=1<<(1+len(old.types)+i)
    return z

@dataclass(frozen=True)
class Result:
    source_token:object
    segments:tuple # ((actual ratio lo/hi), multiplicity)
    mode:str
    receipt:dict

class Cache:
    """Complete exact effect values; row edits touch all and only nodes
    whose actual physical parameter dependencies intersect edited bank.
    Cumulative work/named resources bound actual compute; error/refusal
    invalidates this optional cache, not the immutable source Trace.
    """
    def __init__(self,T,M,A):
        T.check(M);self.T=T;self.M=M;self.bank=(M.prior,M.heads,M.ops);self.A=A;self.H=Arena(A.L);self.D={};self.valid=True;self.stats=Counter()
        try:self._update(M,None)
        except BaseException:self.close();raise
    def _update(self,M,mask):
        T=self.T;A=self.A
        for i,n in enumerate(T.nodes):
            if mask is not None and not n.deps&mask:continue
            H=Arena(A.L)
            try:
                X=value(T,M,i,self.D,A,H);k=cells(X)
                self.H.add(k)
                if i in self.D:self.H.drop(cells(self.D[i]))
                self.D[i]=X;self.stats["evaluated"]+=1
            finally:H.close()
        self.M=M;self.bank=(M.prior,M.heads,M.ops)
    def update(self,M):
        if not self.valid:raise Refused("actual effect cache invalidated")
        self.T.check(M);p,H,O=self.bank;mask=int(p!=M.prior)
        for i,(a,b)in enumerate(zip(H,M.heads)):
            if a!=b:mask|=1<<(1+i)
        for i,(a,b)in enumerate(zip(O,M.ops)):
            if a!=b:mask|=1<<(1+len(M.types)+i)
        before=self.stats["evaluated"]
        try:self._update(M,mask);return self.result(dict(changed_bits=mask.bit_count(),dirty=self.stats["evaluated"]-before))
        except BaseException:self.close();raise
    def result(self,extra=None):
        if not self.valid:raise Refused("actual effect cache invalidated")
        A=self.A;Q=tuple((A.sum(x for _,x in self.D[j][0]),c)for j,c in sorted(self.T.roots.items()))
        return Result(self.T.source_token,Q,"cache",dict(self.T.quote(),retained=self.H.n,**(extra or {})))
    def close(self):self.valid=False;self.D.clear();self.H.close()

def stream(T,M,A):
    """Exact last-use streaming contraction of complete effect circuit.
    No full cached numeric matrix history. Any preparation/refusal is
    explicit; source old B law and proper mode unchanged."""
    T.check(M);L=A.L;H=Arena(L);D={};U=Counter();roots={};n=0
    try:
        # Backward reachable actual node set: dead internal artifacts
        # from prior source path construction never need evaluation.
        J=set(T.roots);Q=list(J);H.add(len(J)+len(Q))
        while Q:
            i=Q.pop();L.charge()
            for c in T.nodes[i].children:
                U[c]+=1
                if c not in J:H.add(2);J.add(c);Q.append(c)
        for i in sorted(J):
            A0=Arena(L)
            try:
                X=value(T,M,i,D,A,A0)
                if i in T.roots:
                    H.add(3);roots[i]=A.sum(x for _,x in X[0])
                if U[i]:
                    H.add(cells(X));D[i]=X
                for j in T.nodes[i].children:
                    U[j]-=1
                    if not U[j]:H.drop(cells(D.pop(j)))
                n+=1
            finally:A0.close()
        return Result(T.source_token,tuple((roots[i],c)for i,c in sorted(T.roots.items())),"stream",dict(T.quote(),evaluated=n))
    finally:H.close()

def start(T,M,A,*,reuse=False):
    """Automatic exact route for known subsequent tied-row edits.
    Full reuse only when actual conservative named output bound fits.
    Otherwise last-use circuit, no guessed latency or partial score."""
    T.check(M)
    if reuse and T.quote()["dense"]<=A.L.cells-A.L.live:
        try:
            C=Cache(T,M,A)
            try:return C.result(),C
            except BaseException:C.close();raise
        except Refused:pass # optional cache memory/work may be spent; fallback actual remainder
    return stream(T,M,A),None

