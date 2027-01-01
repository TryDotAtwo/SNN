"""JCT1: learned typed nonnegative compatibility operation, arbitrary arity.

On actual prior donor bindings with finite contextual state keys c_r,
W(c_1,...,c_d)=sum_j ticket_j prod_r Axis_jr(c_r), nonnegative integer.
Term is a genuine shared latent operation mode, with its own proper
old-relative answer row. Any finite rational nonnegative tensor and declared proper rational
old+literal conditional head law has an exact one-hot product-sum fallback. No imposed equality,
symmetry, fixed arity, raw ontology or post-target provider.

Complete normalized law selects a weighted full binding and term;
empty support uses original old JML query × strongest old answer.
Outer positive accepted JQG2 reserve fixed relative weights. Factorized
source counts avoid full Cartesian combinations for separable anchored
donors. General aliased/cyclic or arbitrary-render positive assignment
fallback. Matched detached query draws product of COMPLETE weighted
joint role marginals (separable scope), same-input old answer exact.
"""
from dataclasses import dataclass,field
from collections import defaultdict,Counter
from fractions import Fraction as F
from functools import reduce
from math import gcd
from itertools import product
from contextlib import closing
from types import MappingProxyType
from causal_native_package import u,blob,Reader as Code,finish,index
from causal_join_emitter import Recipe,mul,add
from contextual_join_recipe import Keys,ContextRecipe,ContextView,KeyRef,Atom
from context_key_program import Program,Step
from contextual_joint_codec import shared_schema,read_schema,recipe_body,read_recipe,normalize_groups
from phase234_query_library import decode as decode_query
from phase194_joint_local import read_local
from joint_query_fixed_head import query_prefix
from raw_typed_answer import AnswerRow,compact_answer_wire,compact_answer_read
from latent_relation_head import NEUTRAL
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from linear_key_operation import _bytes,_width


@dataclass(frozen=True)
class Axis:
    tag:int=0 # finite nonnegative row or actual decoded state coordinate
    default:int=1
    overrides:tuple=()
    coordinate:int=0
    D:object=field(init=False,repr=False,compare=False,hash=False)
    def __post_init__(self):
        T=tuple(sorted(self.overrides))
        if self.tag not in (0,1)or type(self.default)is not int or self.default<0 or type(self.coordinate)is not int or self.coordinate<0 or any(type(k)is not bytes or type(v)is not int or v<0 for k,v in T)or len({k for k,v in T})!=len(T):raise ValueError('actual finite nonnegative typed axis')
        if self.tag and (self.default!=1 or T)or not self.tag and self.coordinate:raise ValueError('actual canonical typed axis layout')
        T=tuple((k,v)for k,v in T if v!=self.default);object.__setattr__(self,'overrides',T);object.__setattr__(self,'D',MappingProxyType(dict(T)))
    @classmethod
    def table(cls,default=1,overrides=()):return cls(0,default,tuple(overrides))
    @classmethod
    def readout(cls,j):return cls(1,1,(),j)
    def value(self,w,width,p):
        if not self.tag:return self.D.get(w,self.default)
        if not 0<=self.coordinate<width or len(w)!=_bytes(width,p):raise ValueError('actual decoded state coordinate width')
        b=_width(p);v=int.from_bytes(w,'little');x=(v>>(self.coordinate*b))&((1<<b)-1)
        if x>=p or v>>(width*b):raise ValueError('actual finite modular state code')
        return x
    def primitive(self):
        if self.tag:return 1,self
        g=reduce(gcd,(v for k,v in self.overrides),self.default)
        if not g:return 0,self
        return g,Axis.table(self.default//g,tuple((k,v//g)for k,v in self.overrides))
    def wire(self):return b'\1'+u(self.coordinate)if self.tag else b'\0'+u(self.default)+u(len(self.overrides))+b''.join(blob(k)+u(v)for k,v in self.overrides)
    @classmethod
    def read(cls,R):
        t=R.raw(1)[0]
        if t==1:return cls.readout(R.uint())
        if t==0:return cls.table(R.uint(),tuple((R.blob(),R.uint())for _ in range(R.uint())))
        raise ValueError('actual nonnegative typed axis code')


ONE=Axis.table()


@dataclass(frozen=True)
class Term:
    ticket:int
    axes:tuple
    head:AnswerRow=NEUTRAL
    def __post_init__(self):
        if type(self.ticket)is not int or self.ticket<=0 or not self.axes or any(not isinstance(a,Axis)for a in self.axes)or not isinstance(self.head,AnswerRow):raise ValueError('actual positive typed product operation mode')
        object.__setattr__(self,'axes',tuple(self.axes))


class Bank:
    """Exact canonical positive product-sum law. Constant axis factors
    absorbed into tickets; duplicate identical term law merged; global
    ticket gcd removed. Dead zero axis terms disappear. No assumption
    that a given factorization is globally minimum nonnegative rank.
    """
    def __init__(self,arity,terms):
        if type(arity)is not int or arity<1:raise ValueError('actual arbitrary positive operation arity')
        self.arity=arity;D={}
        for T in terms:
            if not isinstance(T,Term)or len(T.axes)!=arity:raise ValueError('actual same typed argument arity')
            g=T.ticket;R=[]
            for a in T.axes:d,b=a.primitive();g*=d;R.append(b)
            if g:
                k=tuple(R),T.head;D[k]=D.get(k,0)+g
        p=reduce(gcd,D.values(),0)or 1
        self.terms=tuple(Term(D[k]//p,k[0],k[1])for k in sorted(D,key=lambda k:(tuple(a.wire()for a in k[0]),k[1].wire())))
    @classmethod
    def neutral(cls,arity):return cls(arity,(Term(1,(ONE,)*arity),))
    def without_head(self):return Bank(self.arity,tuple(Term(t.ticket,t.axes)for t in self.terms))
    def wire(self,K):
        T=self.terms;m=len(T);q=u(m)
        a=b'\0'+q+b''.join(u(t.ticket)+b''.join(r.wire()for r in t.axes)+compact_answer_wire(t.head,K)for t in T)
        R=tuple(sorted({r for t in T for r in t.axes},key=lambda r:r.wire()));I={r:i for i,r in enumerate(R)}
        b=b'\1'+u(len(R))+b''.join(r.wire()for r in R)+q+b''.join(u(t.ticket)+b''.join(u(I[r])for r in t.axes)+compact_answer_wire(t.head,K)for t in T)
        return min((a,b),key=lambda z:(len(z),z))
    @classmethod
    def read(cls,R,arity,K):
        t=R.raw(1)[0];A=[]
        if t==1:D=tuple(Axis.read(R)for _ in range(R.uint()))
        elif t!=0:raise ValueError('actual typed product bank layout')
        for _ in range(R.uint()):
            n=R.uint();Q=tuple(Axis.read(R)for _ in range(arity))if t==0 else tuple(D[index(R.uint(),len(D))]for _ in range(arity));A.append(Term(n,Q,compact_answer_read(R,K)))
        return cls(arity,A)


def widths(K,R):
    return tuple(len(K.program.outputs)if K.outputs(f.group) is None else len(K.outputs(f.group))for f in R.features)


def exclusive(v,L):
    A=[1]
    for x in v:A.append(mul(A[-1],x,L))
    Z=[0]*len(v);p=1
    for r in range(len(v)-1,-1,-1):Z[r]=mul(A[r],p,L);p=mul(p,v[r],L)
    return A[-1],tuple(Z)


def factor_rows(roles,axes,shape,p,k,L):
    """Actual weighted per-role total and every disjoint inverse hit.
    `roles` maps actual key bytes to (N,H1,...), no hidden labels.
    """
    if len(roles)!=len(axes)or len(shape)!=len(roles):raise ValueError('actual typed full factor arity')
    R=[]
    for D,a,w in zip(roles,axes,shape):
        T=[0]*k
        for c,V in D.items():
            c=c[1]if isinstance(c,tuple)else c;g=a.value(c,w,p)
            if not g:continue
            for j,v in enumerate(V):T[j]=add(T[j],mul(g,v,L),L)
        R.append(tuple(T))
    return tuple(R)


def term_counts(rows,k,L):
    n=exclusive(tuple(T[0]for T in rows),L)[0];h=0
    for j in range(1,k):h=add(h,exclusive(tuple(T[j]for T in rows),L)[0],L)
    if not 0<=h<=n:raise AssertionError('actual disjoint inverse weighted hits')
    return n,h


def counts(roles,bank,shape,p,k,L):
    """Per actual canonical term weighted n,h (+sufficient role rows)."""
    R=[]
    for t in bank.terms:
        A=factor_rows(roles,t.axes,shape,p,k,L);n,h=term_counts(A,k,L);R.append((mul(t.ticket,n,L),mul(t.ticket,h,L),A))
    return tuple(R)


def detached_counts(bank,stats,k,L):
    """Product of complete coupled role marginals, preserving each
    local witness marginal. No class equality assumption. Exact
    separable anchored target probability in O(term*arity*inverse).
    """
    m=bank.arity;N=0;M=[[0]*(k-1)for _ in range(m)]
    if len(stats)!=len(bank.terms):raise ValueError('actual complete coupled term count chart')
    for t,(n,h,R)in zip(bank.terms,stats):
        N=add(N,n,L);z,X=exclusive(tuple(A[0]for A in R),L)
        for r,A in enumerate(R):
            w=mul(t.ticket,X[r],L)
            for j in range(1,k):M[r][j-1]=add(M[r][j-1],mul(w,A[j],L),L)
    if not N:return 0,F(0)
    h=0
    for j in range(k-1):h=add(h,exclusive(tuple(T[j]for T in M),L)[0],L)
    d=exclusive((N,)*m,L)[0];z=F(h,d)
    if not 0<=z<=1:raise AssertionError('actual disjoint detached weighted target law')
    return N,z


class Actual:
    """Same actual raw donor atoms, but each role has its OWN context
    key variable. No forced equality. General exact assignment fallback
    retains all raw private variables and arbitrary existing aliases.
    """
    def __init__(self,R,K):
        R.validate(K,K.schema.G,K.schema.bank,K.schema.target_field);self.R=R;self.K=K;self.render=R.base.render;self.shape=widths(K,R);A=[];J=[];k=R.base.arity;seen=set();self.separable=True
        for a,f in zip(R.base.atoms,R.features):
            C=list(a.columns);S={v for ref,v in C}
            if seen&S:self.separable=False
            seen.update(S);ns=K.schema.namespace(a.route,f.ref)if f.namespace is None else f.namespace
            if not any(ref==f.ref for ref,v in C):C.append((f.ref,k));k+=1
            J.append(k);C.append((KeyRef(f.group,f.ref,ns),k));k+=1;A.append(Atom(a.route,tuple(C)))
        self.atoms=tuple(A);self.keys=tuple(J);self.arity=k
    def assignments(self,V):yield from Recipe.assignments(self,V)
    def role_chart(self,V,target):
        if not self.separable or self.render.op is not None:raise Refused('actual general assignment compatibility fallback required')
        L=V.L;I=tuple(self.render.inverse(target,L));k=1+len(I);A=[]
        # Existing owner exact _roles retains distinct raw tuples and
        # role key, even though no equality is imposed here.
        with self.R.execute(self.K)._roles(V)as Z:
            for S,T,C in Z:
                D={}
                for c,w in T:
                    L.charge(1+len(S)+k);V0=D.setdefault(c,[0]*k);V0[0]=add(V0[0],1,L)
                    for j,E in enumerate(I,1):
                        if all(v not in E or E[v]==x for v,x in zip(S,w)):V0[j]=add(V0[j],1,L)
                A.append({c:tuple(T)for c,T in D.items()})
        return tuple(A),k
    def term_stats(self,V,target,B):
        L=V.L;p=self.K.program.modulus
        if self.separable and self.render.op is None:
            R,k=self.role_chart(V,target);return counts(R,B,self.shape,p,k,L),k
        Q=[[0,0]for _ in B.terms]
        with closing(self.assignments(V))as A:
            for E in A:
                hit=self.render.apply(E,V.bank,L)==target;K=tuple(E[j]for j in self.keys)
                for i,t in enumerate(B.terms):
                    n=t.ticket
                    for a,w,s in zip(t.axes,K,self.shape):n=mul(n,a.value(w,s,p),L)
                    Q[i][0]=add(Q[i][0],n,L)
                    if hit:Q[i][1]=add(Q[i][1],n,L)
        return tuple((n,h,None)for n,h in Q),None
    def branches(self,V,B):
        """General actual finite weighted output/term iterator. Each
        distinct full witness/term appears with its exact integer
        ticket, normalized by total returned weights by consumer.
        No target-conditioned provider or oracle.
        """
        L=V.L;p=self.K.program.modulus
        with closing(self.assignments(V))as A:
            for E in A:
                K=tuple(E[j]for j in self.keys);q=None
                for i,t in enumerate(B.terms):
                    n=t.ticket
                    for a,w,s in zip(t.axes,K,self.shape):n=mul(n,a.value(w,s,p),L)
                    if n:
                        if q is None:q=self.render.apply(E,V.bank,L)
                        yield q,i,n


class Model:
    """Actual contextual shared full JCT1 CP and proper joint law."""
    def __init__(self,base,K,R,bank,rate,mode=0):
        self.base=bytes(base);self.old,self.rawbank,self.G,self.D,self.weights=decode_query(self.base);self.K=normalize_groups(K,R);self.R=R;self.B=bank;self.a=F(rate);self.mode=mode;self.X=Actual(R,self.K)
        if not 0<self.a<1 or mode not in (0,1)or R.mode!=0 or bank.arity!=len(R.base.atoms)or K.schema.G.wire()!=self.G.wire()or K.schema.bank.wire()!=self.rawbank.wire()or K.schema.target_field!=1:raise ValueError('actual same complete proper contextual compatibility law')
        if mode and (not self.X.separable or any(t.head!=NEUTRAL for t in bank.terms)):raise ValueError('actual matched detached separable query-only law')
        _,A=read_local(self.old);self.answers=tuple(A[-1].answers if isinstance(A,tuple)else A.answers);self.I={w:i for i,w in enumerate(self.answers)}
        for t in bank.terms:
            if any(i>=len(self.answers)for i,v in t.head.extra)or any(a.tag and a.coordinate>=n for a,n in zip(t.axes,self.X.shape)):raise ValueError('actual typed axis/head field extent')
    def wire(self):
        K=self.K;P=K.program;S=P.schema;R=self.R
        z=shared_schema(S)+u(P.modulus)+u(len(P.steps))+b''.join(s.wire(S)for s in P.steps)+u(len(P.outputs))+b''.join(map(u,P.outputs))
        z+=u(len(K.groups))+b''.join(u(g)+u(len(I))+b''.join(map(u,I))for g,I in K.groups)
        z+=recipe_body(R,S,self.D)+u(self.a.numerator)+u(self.a.denominator)+bytes((self.mode,))+self.B.wire(len(self.answers))
        return b'JCT1'+self.base[4:]+z
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'JCT1':raise ValueError('actual contextual compatibility checkpoint')
        base=query_prefix(R);old,bank,G,D,t=decode_query(base);S=read_schema(R,G,bank);q=R.uint();T=tuple(Step.read(R,S)for _ in range(R.uint()));O=tuple(R.uint()for _ in range(R.uint()));P=Program(S,q,T,O)
        K=Keys(P,tuple((R.uint(),tuple(R.uint()for _ in range(R.uint())))for _ in range(R.uint())));J=read_recipe(R,S,D);a=F(R.uint(),R.uint());mode=R.raw(1)[0];_,A=read_local(old);answers=A[-1].answers if isinstance(A,tuple)else A.answers
        B=Bank.read(R,len(J.base.atoms),len(answers));M=cls(base,K,J,B,a,mode);finish(R,M.wire());return M
    def without_head(self):return Model(self.base,self.K,self.R,self.B.without_head(),self.a,self.mode)
    def detached(self):return Model(self.base,self.K,self.R,self.B.without_head(),self.a,1)
    def ratio(self,V,target,y,bx,current,by,*,W=None,cache_cells=0):
        """Independent decoded exact target boxes. For arbitrary render
        detached general positive assignment fallback uses actual local
        role marginals, not source target-conditioned pruning.
        """
        b=tuple(map(F,bx));p=tuple(map(F,current));B=(F(by),F(by))if isinstance(by,(F,int))else tuple(map(F,by))
        if any(len(z)!=2 or not 0<z[0]<=z[1]<=1 for z in(b,p,B)):raise ValueError('actual positive aligned stopped target intervals')
        L=V.L;a=self.a
        with ContextView(V,self.K,W=W,cache_cells=cache_cells)as C:
            S,k=self.X.term_stats(C,target,self.B);n=0
            for v,h,r in S:n=add(n,v,L)
            if self.mode:
                if k is None: # arbitrary renderer, exact distinct role weighted product fallback
                    with self.R.execute(self.K)._roles(C)as Z:
                        D=[];p0=self.K.program.modulus
                        for r,(vars,T,N)in enumerate(Z):
                            A=[]
                            for c,w in T:
                                z=0
                                for t in self.B.terms:
                                    q=mul(t.ticket,t.axes[r].value(c,self.X.shape[r],p0),L)
                                    for s,(U,V0,C0)in enumerate(Z):
                                        if s==r:continue
                                        z0=0
                                        for key,v in C0.items():z0=add(z0,mul(v,t.axes[s].value(key,self.X.shape[s],p0),L),L)
                                        q=mul(q,z0,L)
                                    z=add(z,q,L)
                                if z:A.append((vars,w,z))
                            D.append(A)
                        h=0
                        for T in product(*D):
                            E={};v=1
                            for S0,w,z in T:E.update(zip(S0,w));v=mul(v,z,L)
                            if self.X.render.apply(E,C.bank,L)==target:h=add(h,v,L)
                        H=F(h,exclusive((n,)*len(D),L)[0])if n else F(0)
                else:n,H=detached_counts(self.B,S,k,L)
                J=(H,H);q=H
            else:
                h=0
                for v,t0,r in S:h=add(h,t0,L)
                q=F(h,n)if n else F(0);x=z=F(0);i=self.I.get(y,-1)
                if n:
                    for t,(_,h,r)in zip(self.B.terms,S):
                        w=F(h,n);b0=F(t.head.reserve,t.head.total);v=F(dict(t.head.extra).get(i,0),t.head.total);x+=w*(b0+v/B[1]);z+=w*(b0+v/B[0])
                J=(x,z)
        if not n:
            r=(1-a+a*b[0]/p[1],1-a+a*b[1]/p[0]);return r,r
        return (1-a+a*J[0]/p[1],1-a+a*J[1]/p[0]),(1-a+a*q/p[1],1-a+a*q/p[0])
