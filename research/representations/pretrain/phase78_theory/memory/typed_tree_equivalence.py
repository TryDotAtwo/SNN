"""Exact same-labelled-tree weight equivalence for finite positive/
signed rational factored child-list operators. A sound certificate for
raw synchronous laws, not a decision for arbitrary raw equivalence.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from math import gcd
from latent_capture_factor import uv,cap,Refused
def bits(x):
    x=F(x);return max(abs(x.numerator).bit_length(),x.denominator.bit_length())
class Work:
    def __init__(self,max_pairs=None,max_ops=None,max_bits=None):
        self.pcap=cap(max_pairs);self.ocap=cap(max_ops);self.bcap=cap(max_bits);self.pairs=self.ops=self.adds=self.muls=self.divs=self.powers=self.peak_bits=self.rank_tests=self.peak_basis=self.peak_list_refs=0
    def q(self,x):
        x=F(x);n=bits(x)
        if self.bcap is not None and n>self.bcap:raise Refused("exact rational value width cap")
        self.peak_bits=max(self.peak_bits,n);return x
    def op(self,kind):
        if self.ocap is not None and self.ops>=self.ocap:raise Refused("tree equivalence scalar operation cap")
        self.ops+=1;setattr(self,kind,getattr(self,kind)+1)
    def pair(self):
        if self.pcap is not None and self.pairs>=self.pcap:raise Refused("tree-list image pair cap")
        self.pairs+=1
    def add(self,a,b):self.op('adds');return self.q(a+b)
    def mul(self,a,b):
        if not a or not b:return F(0)
        if a==1:return self.q(b)
        if b==1:return self.q(a)
        self.op('muls');return self.q(a*b)
    def div(self,a,b):self.op('divs');return self.q(a/b)
    def power(self,a,e):
        a=self.q(a)
        if not e or a==1:return F(1)
        if self.bcap is not None and max(abs(a.numerator).bit_length(),a.denominator.bit_length())*abs(e)>self.bcap:raise Refused("conservative character power width")
        self.op('powers');return self.q(a**e)
    def dot(self,a,b):
        z=F(0)
        for x,y in zip(a,b):
            if x and y:z=self.add(z,self.mul(x,y))
        return z
    def report(self):return dict(pair_evaluations=self.pairs,scalar_ops=self.ops,add=self.adds,mul=self.muls,div=self.divs,power=self.powers,rank_tests=self.rank_tests,peak_value_bits=self.peak_bits,peak_basis_rank=self.peak_basis,peak_list_witness_refs=self.peak_list_refs)
@dataclass(frozen=True)
class Step:
    left:int # list bond before slot
    k:int
    right:int # list bond after slot
    entries:tuple # (q,u,j,coefficient)
    def __post_init__(self):
        E=tuple((a,b,c,F(w))for a,b,c,w in self.entries if w)
        if min(self.left,self.k,self.right)<1 or any(not 0<=a<self.left or not 0<=b<self.k or not 0<=c<self.right for a,b,c,w in E):raise ValueError("list tensor dimensions")
        if len({(a,b,c)for a,b,c,w in E})!=len(E):raise ValueError("distinct sparse tensor cells")
        object.__setattr__(self,'entries',E)
    def apply(self,v,h,W):
        if len(v)!=self.k or len(h)!=self.right:raise ValueError("list step shape")
        z=[F(0)]*self.left
        for q,u,j,w in self.entries:
            if v[u] and h[j]:z[q]=W.add(z[q],W.mul(w,W.mul(v[u],h[j])))
        return tuple(z)
@dataclass(frozen=True)
class Kernel:
    tail:tuple
    steps:tuple
    start:tuple # k x first bond
    def __post_init__(self):
        t=tuple(map(F,self.tail));S=tuple(self.steps);A=tuple(tuple(map(F,v))for v in self.start);k=len(A)
        d=len(t)
        if not d or not k:raise ValueError("empty factored kernel")
        for R in reversed(S):
            if R.k!=k or R.right!=d:raise ValueError("bond mismatch")
            d=R.left
        if any(len(v)!=d for v in A):raise ValueError("start bond")
        object.__setattr__(self,'tail',t);object.__setattr__(self,'steps',S);object.__setattr__(self,'start',A)
    def finish(self,h,W,m=F(1)):return tuple(W.mul(m,W.dot(v,h))for v in self.start)
@dataclass(frozen=True)
class Machine:
    rules:tuple
    kernels:tuple
    root:tuple
    def __post_init__(self):
        R=tuple(self.rules);K=tuple(self.kernels);p=tuple(map(F,self.root));k=len(p)
        if not k or len(R)!=len(K)or len(set(r.wire()for r in R))!=len(R)or any(r.arity!=len(v.steps)or len(v.start)!=k for r,v in zip(R,K)):raise ValueError("ranked rule machine")
        object.__setattr__(self,'rules',R);object.__setattr__(self,'kernels',K);object.__setattr__(self,'root',p)
    @property
    def k(self):return len(self.root)
    @classmethod
    def typed(cls,M):
        sh=M.shape;R=M.rows;k,d=sh.k,sh.d;T=Step(d,k,d,tuple((q,u,j,w)for q,A in enumerate(R[2:2+d])for u in range(k)for j in range(d)if (w:=A[u*d+j])))
        K=tuple(Kernel(R[1],(T,)*m,tuple(R[sh.start(r,t)]for t in range(k)))for r,m in enumerate(sh.arity))
        return cls(M.grammar.decoded,K,R[0])
    @classmethod
    def edge(cls,M):
        arity=M.arity;k=M.net.k+1;j=0;K=[]
        for r,a in enumerate(arity):
            T=tuple(Step(1,k,1,tuple((0,t,0,w)for t,w in enumerate(v)if w))for v in M.net.A[j:j+a]);j+=a
            w=M.M.weights[r];K.append(Kernel((1,),T,tuple((w*x,)for x in M.net.B[r]) + ((w,),)))
        return cls(M.M.grammar.decoded,tuple(K),(0,)*(k-1)+(1,))
    @classmethod
    def scalar(cls,M):
        T=Step(1,1,1,((0,0,0,1),));K=tuple(Kernel((1,),(T,)*r.arity,((w,),))for r,w in zip(M.grammar.decoded,M.weights))
        return cls(M.grammar.decoded,K,(1,))
def zero_kernel(k,m):
    T=Step(1,k,1,());return Kernel((0,),(T,)*m,((0,),)*k)
def literal_counts(r):
    C=Counter()
    for a in r.X:
        if isinstance(a,bytes):C.update(a)
    return C
class Pair:
    def __init__(self,A,B,character,W):
        self.A=A;self.B=B;self.k=A.k+B.k
        R={r.wire():r for r in A.rules+B.rules};self.rules=tuple(R[w]for w in sorted(R));L={r.wire():v for r,v in zip(A.rules,A.kernels)};M={r.wire():v for r,v in zip(B.rules,B.kernels)}
        self.K=tuple((L[r.wire()]if r.wire()in L else zero_kernel(A.k,r.arity),M[r.wire()]if r.wire()in M else zero_kernel(B.k,r.arity))for r in self.rules)
        self.alphabet=tuple(sorted(set().union(*(set(literal_counts(r))for r in self.rules))))
        if any(b not in self.alphabet or F(q)<=0 for b,q in character.items()):raise ValueError("positive source character")
        self.char=tuple(W.q(character.get(b,F(1)))for b in self.alphabet);self.counts=tuple(tuple(literal_counts(r).get(b,0)for b in self.alphabet)for r in self.rules)
        self.scale=tuple(character_value(self.char,c,W)for c in self.counts)
    def tail(self,r):a,b=self.K[r];return a.tail+b.tail
    def step(self,r,i,v,h,W):
        a,b=self.K[r];A=a.steps[i];B=b.steps[i];k=self.A.k;d=A.right
        return A.apply(v[:k],h[:d],W)+B.apply(v[k:],h[d:],W)
    def finish(self,r,h,W):
        a,b=self.K[r];d=len(a.start[0])
        return a.finish(h[:d],W)+b.finish(h[d:],W,self.scale[r])
    def masses(self,v,W):
        k=self.A.k;return W.dot(self.A.root,v[:k]),W.dot(self.B.root,v[k:])
def character_value(C,counts,W):
    z=F(1)
    for a,n in zip(C,counts):
        if n and a!=1:z=W.mul(z,W.power(a,n))
    return z
class Basis:
    def __init__(self,k,W):self.k=k;self.W=W;self.e={};self.V=[]
    def reduce(self,v):
        W=self.W;W.rank_tests+=1;a=list(map(W.q,v))
        if len(a)!=self.k:raise ValueError("basis dimension")
        for p,h in sorted(self.e.items()):
            b=a[p]
            if b:
                for j in range(p,self.k):
                    if h[j]:a[j]=W.add(a[j],-W.mul(b,h[j]))
        p=next((i for i,q in enumerate(a)if q),None)
        if p is None:return None
        z=a[p];return p,tuple(W.div(q,z)if q else F(0)for q in a)
    def add(self,v,witness):
        R=self.reduce(v)
        if R is None:return False
        p,h=R;self.e[p]=h;self.V.append((tuple(v),witness));self.W.peak_basis=max(self.W.peak_basis,len(self.V));return True
class Terms:
    def __init__(self,P):self.P=P;self.nodes=[];self.counts=[];self.sizes=[];self.D={}
    def add(self,r,C):
        C=tuple(C);key=r,C
        if key in self.D:return self.D[key]
        i=len(self.nodes);self.nodes.append(key);self.D[key]=i
        self.counts.append(tuple(a+sum(self.counts[j][n]for j in C)for n,a in enumerate(self.P.counts[r])))
        self.sizes.append(1+sum(self.sizes[j]for j in C));return i
    def wire(self):
        return b'TEW1'+uv(len(self.nodes))+b''.join(uv(r)+b''.join(uv(j)for j in C)for r,C in self.nodes)
def close(A,B,character=None,work=None):
    """Exact saturation of reachable type span. Each rule image span
    via sequential bond span; basis elements are always actual trees
    or actual suffix child lists, never fictitious formed assignments.
    """
    W=Work()if work is None else work;P=None;T=None;V=None;rounds=0;naive=0
    try:
        P=Pair(A,B,{}if character is None else character,W);T=Terms(P);V=Basis(P.k,W)
        def try_add(r,h,C):
            z=P.finish(r,h,W)
            # Check independence first to avoid storing redundant trees.
            R=V.reduce(z)
            if R is None:return None
            i=T.add(r,C);p,q=R;V.e[p]=q;V.V.append((z,i));W.peak_basis=max(W.peak_basis,len(V.V))
            a,b=P.masses(z,W)
            if a==b:return None
            return dict(status="tree_mismatch",tree=i,counts=T.counts[i],tree_nodes=T.sizes[i],left=a,right_scaled=b,term_wire=T.wire(),alphabet=P.alphabet,rounds=rounds,basis_rank=len(V.V),naive_tuple_evaluations=naive,work=W.report())
        for r,R in enumerate(P.rules):
            if not R.arity:
                x=try_add(r,P.tail(r),())
                if x:return x
        while True:
            rounds+=1;prev=len(V.V)
            for r,R in enumerate(P.rules):
                m=R.arity
                if not m or not V.V:continue
                C=tuple(V.V);naive+=len(C)**m
                h=P.tail(r);H=Basis(len(h),W);H.add(h,())
                for i in range(m-1,-1,-1):
                    a,b=P.K[r];D=Basis(a.steps[i].left+b.steps[i].left,W)
                    for v,j in C:
                        for h,K in H.V:
                            W.pair();D.add(P.step(r,i,v,h,W),(j,)+K)
                    H=D;W.peak_list_refs=max(W.peak_list_refs,sum(len(K)for h,K in H.V))
                    if not H.V:break
                for h,K in H.V:
                    x=try_add(r,h,K)
                    if x:return x
            if len(V.V)==prev:break
        return dict(status="equal_tree_weights",alphabet=P.alphabet,rounds=rounds,basis_rank=len(V.V),naive_tuple_evaluations=naive,term_wire=T.wire(),basis_vectors=tuple(v for v,i in V.V),work=W.report())
    except Refused as e:
        return dict(status="refused",reason=str(e),rounds=rounds,basis_rank=0 if V is None else len(V.V),naive_tuple_evaluations=naive,work=W.report())
