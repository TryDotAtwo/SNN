"""Portable typed quotient classifiers and operation bank.
No dataset. Actual finite deterministic types; arbitrary arity and
typed deterministic output tuples. Proper positive group-odds readout,
explicit unseen effect fallback. Outer actual causal provider/old CP
still required for full raw law; bank price alone not model score.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import reduce
from math import gcd,lcm
from causal_native_package import u,blob,Reader as Code,finish,index
from leaf_role_policy import ref_codec,read_refs,deltas,read_deltas
from confidence_quantizer import exact

class LiteralTypes:
    """Actual public causal feature bytes -> type; no source row ID."""
    def __init__(self,K,default,rows):
        if type(K)is not int or K<1 or type(default)is not int or not 0<=default<K:raise ValueError('actual literal type carrier')
        D={}
        for w,v in rows:
            if type(w)is not bytes or type(v)is not int or not 0<=v<K or w in D:raise ValueError('actual unique literal observable feature')
            D[w]=v
        self.K=K;self.default=default;self.rows=tuple(sorted((w,v)for w,v in D.items()if v!=default));self.D=dict(self.rows)
    @property
    def state_bits(self):return (self.K-1).bit_length()
    def type(self,w):
        if type(w)is not bytes:raise ValueError('actual causal feature bytes')
        return self.D.get(w,self.default)
    def wire(self):
        A=self.rows;h=b'KTC1'+u(self.K)+u(self.default)+u(len(A));V=ref_codec(tuple(v for w,v in A),self.K)
        p=b'\0'+b''.join(blob(w)for w,v in A)+V
        q=b'\1';old=b''
        for w,v in A:
            j=0
            while j<min(len(w),len(old))and w[j]==old[j]:j+=1
            q+=u(j)+blob(w[j:]);old=w
        q+=V
        return h+min((p,q),key=lambda x:(len(x),x))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'KTC1':raise ValueError('actual literal type CP')
        K,d,n,t=R.uint(),R.uint(),R.uint(),R.raw(1)[0];A=[]
        if t==0:A=[R.blob()for _ in range(n)]
        elif t==1:
            old=b''
            for _ in range(n):
                j=R.uint()
                if j>len(old):raise ValueError('actual literal type front code')
                old=old[:j]+R.blob();A.append(old)
        else:raise ValueError('actual literal type layout')
        V=read_refs(R,n,K);X=cls(K,d,tuple(zip(A,V)));finish(R,X.wire());return X
    @classmethod
    def from_source(cls,K,rows):
        A=tuple(rows);D=set(v for w,v in A)|{0}
        # All offered actual observed defaults; unseen default choice
        # is explicit semantics, source-equivalent NOT all-history.
        return min((cls(K,d,A)for d in D),key=lambda q:(len(q.wire()),q.wire()))

def ids(T,V,weights=None):
    """Actual class label permutation; exact for independent additive
    ULEB field multiplicity weights. Otherwise canonical minimum
    source atom labels; outer shared-code pricing may compare other
    permutations without claim of additive optimum."""
    if weights is not None and any(type(v)is not int or v<0 for v in weights.values()):raise ValueError('actual additive code field multiplicity')
    A={};sorts=tuple(dict.fromkeys(x.sort for x in T.atoms))
    for i,a in enumerate(T.atoms):A.setdefault(a.sort,set()).add(V.partition[i])
    D={};K=[]
    for s in sorts:
        R=sorted(A[s],key=lambda x:(0 if weights is None else -weights.get((s,x),0),x))
        K.append(len(R));D.update((x,j)for j,x in enumerate(R))
    return sorts,tuple(K),D

@dataclass(frozen=True)
class Interface:
    kind:int # 0 proper group odds; 1 deterministic typed effect
    inputs:tuple
    outputs:tuple=()
    groups:int=0
    fallback:tuple=()
    def __post_init__(self):
        A=tuple(self.inputs);B=tuple(self.outputs);D=tuple(self.fallback)
        if type(self.kind)is not int or self.kind not in(0,1)or not A or any(type(x)is not int or x<0 for x in A+B):
            raise ValueError('actual typed operation interface')
        if self.kind==0:
            if B or D or type(self.groups)is not int or self.groups<2:raise ValueError('actual proper group odds interface')
        elif self.groups or len(D)!=len(B)or any(type(x)is not int or x<0 for x in D):raise ValueError('actual deterministic effect fallback')
        object.__setattr__(self,'inputs',A);object.__setattr__(self,'outputs',B);object.__setattr__(self,'fallback',D)
    def wire(self):
        w=bytes((self.kind,))+u(len(self.inputs))+b''.join(map(u,self.inputs))
        if not self.kind:return w+u(self.groups)
        return w+u(len(self.outputs))+b''.join(map(u,self.outputs))+b''.join(map(u,self.fallback))
    @classmethod
    def read(cls,R):
        k=R.raw(1)[0];A=tuple(R.uint()for _ in range(R.uint()))
        if k==0:return cls(k,A,groups=R.uint())
        if k!=1:raise ValueError('actual operation interface tag')
        B=tuple(R.uint()for _ in range(R.uint()));D=tuple(R.uint()for _ in B);return cls(k,A,B,0,D)

def primitive(P):
    P=tuple(map(exact,P))
    if not P or min(P)<=0:raise ValueError('actual strict positive odds row')
    d=lcm(*(p.denominator for p in P));A=tuple(int(p*d)for p in P);g=reduce(gcd,A)
    return tuple(a//g for a in A)
def mixed_index(A,K):
    q=0
    for a,k in zip(A,K):q=q*k+a
    return q
def mixed_decode(q,K):
    A=[]
    for k in reversed(K):q,a=divmod(q,k);A.append(a)
    if q:raise ValueError('actual mixed type tuple extent')
    return tuple(reversed(A))

def table_wire(A,K):
    # Actual sparse key encoding: direct typed tuple vs mixed-radix
    # ordered index deltas. Values direct vs shared dictionary.
    A=tuple(A);I=tuple(mixed_index(k,K)for k,v in A)
    p=b'\0'+b''.join(b''.join(map(u,k))for k,v in A)
    q=b'\1'+deltas(I);key=min((p,q),key=lambda x:(len(x),x))
    D=tuple(sorted(set(v for k,v in A)));J={v:i for i,v in enumerate(D)}
    p=b'\0'+b''.join(b''.join(map(u,v))for k,v in A)
    q=b'\1'+u(len(D))+b''.join(b''.join(map(u,v))for v in D)+ref_codec(tuple(J[v]for k,v in A),max(1,len(D)))
    return u(len(A))+key+min((p,q),key=lambda x:(len(x),x))
def table_read(R,K,d):
    n,t=R.uint(),R.raw(1)[0]
    if t==0:A=tuple(tuple(R.uint()for _ in K)for _ in range(n))
    elif t==1:A=tuple(mixed_decode(i,K)for i in read_deltas(R,n))
    else:raise ValueError('actual type tuple key layout')
    t=R.raw(1)[0]
    if t==0:V=tuple(tuple(R.uint()for _ in range(d))for _ in range(n))
    elif t==1:
        D=tuple(tuple(R.uint()for _ in range(d))for _ in range(R.uint()));V=tuple(D[i]for i in read_refs(R,n,max(1,len(D))))
    else:raise ValueError('actual type result row layout')
    return tuple(zip(A,V))

class Bank:
    def __init__(self,cardinalities,interfaces,rows):
        K=tuple(cardinalities);I=tuple(interfaces);T=tuple(rows)
        if not K or any(type(x)is not int or x<1 for x in K)or len(T)!=len(I)or any(not isinstance(x,Interface)for x in I):raise ValueError('actual finite typed operation bank')
        def dims(A):return tuple(K[index(x,len(K))]for x in A)
        V=[];D=[]
        for x,R in zip(I,T):
            A=dims(x.inputs);B=dims(x.outputs)
            if x.kind and any(not 0<=v<k for v,k in zip(x.fallback,B)):raise ValueError('actual typed effect fallback')
            H={};default=(1,)*x.groups if not x.kind else x.fallback
            for q,p in R:
                q=tuple(q);p=primitive(p)if not x.kind else tuple(p)
                if len(q)!=len(A)or any(type(v)is not int or not 0<=v<k for v,k in zip(q,A))or q in H:raise ValueError('actual complete typed argument tuple')
                if not x.kind and len(p)!=x.groups or x.kind and (len(p)!=len(B)or any(type(v)is not int or not 0<=v<k for v,k in zip(p,B))):raise ValueError('actual typed output row')
                H[q]=p
            H={q:p for q,p in H.items()if p!=default};V.append(tuple(sorted(H.items())));D.append(H)
        self.K=K;self.I=I;self.rows=tuple(V);self.D=tuple(D)
    def wire(self):
        return b'TQA1'+u(len(self.K))+b''.join(map(u,self.K))+u(len(self.I))+b''.join(blob(x.wire())+blob(table_wire(R,tuple(self.K[i]for i in x.inputs)))for x,R in zip(self.I,self.rows))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'TQA1':raise ValueError('actual typed operation bank')
        K=tuple(R.uint()for _ in range(R.uint()));I=[];A=[]
        for _ in range(R.uint()):
            Q=Code(R.blob());x=Interface.read(Q);finish(Q,x.wire());I.append(x);Q=Code(R.blob())
            A.append(table_read(Q,tuple(K[index(i,len(K))]for i in x.inputs),x.groups if not x.kind else len(x.outputs)))
        X=cls(K,I,A);finish(R,X.wire());return X
    def row(self,i,args):
        I=self.I[index(i,len(self.I))];A=tuple(args)
        if len(A)!=len(I.inputs)or any(type(v)is not int or not 0<=v<self.K[s]for v,s in zip(A,I.inputs)):raise ValueError('actual typed invocation')
        return self.D[i].get(A,(1,)*I.groups if not I.kind else I.fallback)
    def law(self,i,args,base,group):
        I=self.I[index(i,len(self.I))]
        if I.kind:raise ValueError('actual readout not effect')
        B=tuple(map(exact,base));G=tuple(group);P=self.row(i,args)
        if len(B)!=len(G)or min(B)<0 or sum(B)!=1 or any(type(x)is not int or not 0<=x<I.groups for x in G):raise ValueError('actual normalized old law/group partition')
        D=sum(p*P[g]for p,g in zip(B,G))
        return tuple(p*P[g]/D for p,g in zip(B,G))
    def effect(self,i,args):
        if not self.I[index(i,len(self.I))].kind:raise ValueError('actual effect interface')
        return self.row(i,args)

def compile_bank(T,V,rates,*,weights=None):
    """Actual quotient materialization from supplied fitted binary
    odds rows (group1 relative group0). Source deterministic effects
    preserved by congruence, unseen reads neutral/effects typed zero.
    Outer classifier/provider/whole CP built and raw replayed by owner."""
    sorts,K,D=ids(T,V,weights);S={s:i for i,s in enumerate(sorts)}
    I=[];R=[];M={}
    def key(k):return tuple(D[x]for x in k[1])
    def interface(kind,k,out=()):
        z=kind,k[0]
        if z not in M:
            A=tuple(S[T.atoms[v].sort]for v in k[1]);B=tuple(S[T.atoms[v].sort]for v in out)
            M[z]=len(I);I.append(Interface(kind,A,groups=2)if kind==0 else Interface(kind,A,B,0,(0,)*len(B)));R.append([])
        return M[z]
    E={}
    for k,v in V.readouts:
        i=interface(0,k);r=exact(rates.get(k,F(1)))
        if r<=0:raise ValueError('actual fitted positive odds')
        R[i].append((key(k),(F(1),r)));E[k]=i
    if any(k not in E for k in rates):raise ValueError('actual rate rows outside declared quotient')
    for k,v in V.effects:
        i=interface(1,k,v);z=tuple(D[x]for x in v);R[i].append((key(k),z))
    B=Bank(K,I,R)
    for k,v in V.effects:
        if B.effect(M[1,k[0]],key(k))!=tuple(D[x]for x in v):raise ArithmeticError('actual typed effect quotient witness')
    for k,v in V.readouts:
        a,b=B.row(M[0,k[0]],key(k))
        if F(b,a)!=rates.get(k,F(1)):raise ArithmeticError('actual typed odds row witness')
    return B,sorts,D,M

def public_labels(T,V,D):
    """Only actual observable feature atoms need classifiers.
    Anonymous internal result classes are generated by shared effect
    rows, never serialized as source occurrence IDs or teacher labels."""
    R={}
    for i,a in enumerate(T.atoms):
        if a.anonymous:continue
        R.setdefault(a.sort,[]).append((a.observable,D[V.partition[i]]))
    return {s:tuple(A)for s,A in R.items()}

