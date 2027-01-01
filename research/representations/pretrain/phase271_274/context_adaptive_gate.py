"""JCT2: proper source-adaptive typed compatibility gate.

For each actual nonnegative product factor term j, tie integer
channels: old accepted whole query+answer law, render+old answer,
or render+literal answer. Draw weighted full binding/term/channel;
normalization is total weighted actual binding count. The old branch
probability adapts to actual prior context term exposure, not a fixed
outer λ. A neutral all-binding term has positive old channel, ensuring
strict old reserve whenever any raw binding exists. Empty donor support
uses explicit proper accepted/current-original mixture. Any finite
rational nonnegative typed compatibility with these channel laws has
one-hot product-sum fallback; no imposed equality or fixed arity.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from functools import reduce
from math import gcd,prod
from types import SimpleNamespace
from causal_native_package import u,blob,Reader as Code,finish,index
from contextual_join_recipe import Keys,ContextRecipe,ContextView
from context_key_program import Program,Step
from contextual_joint_codec import shared_schema,read_schema,recipe_body,read_recipe,normalize_groups
from phase234_query_library import decode as decode_query
from phase194_joint_local import read_local
from joint_query_fixed_head import query_prefix
from context_compatibility import Axis,Term as WTerm,Bank as WBank,Model as WModel,Actual,ONE,detached_counts
from causal_join_emitter import mul,add
from joint_latent_parse import Refused


@dataclass(frozen=True)
class Channels:
    old:int=0
    reserve:int=0
    extra:tuple=()
    def __post_init__(self):
        A=tuple(sorted(self.extra))
        if type(self.old)is not int or type(self.reserve)is not int or min(self.old,self.reserve)<0 or any(type(i)is not int or i<0 or type(v)is not int or v<=0 for i,v in A)or len({i for i,v in A})!=len(A):raise ValueError('actual nonnegative proper emission channels')
        object.__setattr__(self,'extra',A)
    @property
    def dynamic(self):return self.reserve+sum(v for i,v in self.extra)
    @property
    def total(self):return self.old+self.dynamic
    def wire(self):return u(self.old)+u(self.reserve)+u(len(self.extra))+b''.join(u(i)+u(v)for i,v in self.extra)
    @classmethod
    def read(cls,R):return cls(R.uint(),R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())))
    def scale(self,k):return Channels(self.old*k,self.reserve*k,tuple((i,v*k)for i,v in self.extra if v*k))
    def div(self,k):return Channels(self.old//k,self.reserve//k,tuple((i,v//k)for i,v in self.extra))
    def plus(self,B):
        D=defaultdict(int,self.extra)
        for i,v in B.extra:D[i]+=v
        return Channels(self.old+B.old,self.reserve+B.reserve,tuple(D.items()))
    def without_head(self):return Channels(self.old,self.dynamic,())


@dataclass(frozen=True)
class Term:
    axes:tuple
    channels:Channels
    def __post_init__(self):
        A=tuple(self.axes)
        if not A or any(not isinstance(a,Axis)for a in A)or not isinstance(self.channels,Channels)or not self.channels.total:raise ValueError('actual positive typed gate term')
        object.__setattr__(self,'axes',A)
    @property
    def ticket(self):return 1 # Actual.term_stats unweighted term geometry


def singleton(a):
    if a.tag or a.default or len(a.overrides)!=1 or a.overrides[0][1]!=1:return None
    return a.overrides[0][0]


class Bank:
    """Canonical merged nonnegative channel tensor. Factor-scale and
    duplicate axes merge ALL channels; global gcd common normalization.
    Actual shared-axis and exact sparse tuple-table codecs compared to
    direct factor rows, no guessed code cost/hidden source dictionary.
    """
    def __init__(self,arity,terms):
        if type(arity)is not int or arity<1:raise ValueError('actual positive typed gate arity')
        self.arity=arity;D={}
        for t in terms:
            if not isinstance(t,Term)or len(t.axes)!=arity:raise ValueError('actual complete argument arity')
            R=[];g=1
            for a in t.axes:p,b=a.primitive();g*=p;R.append(b)
            if g:
                k=tuple(R);r=t.channels.scale(g);D[k]=D.get(k,Channels()).plus(r)
        z=reduce(gcd,(v for r in D.values()for v in(r.old,r.reserve,*(v for i,v in r.extra))),0)or 1
        self.terms=tuple(Term(k,D[k].div(z))for k in sorted(D,key=lambda A:tuple(a.wire()for a in A)))
    @classmethod
    def neutral(cls,arity):return cls(arity,(Term((ONE,)*arity,Channels(old=1)),))
    def without_head(self):return Bank(self.arity,tuple(Term(t.axes,t.channels.without_head())for t in self.terms))
    def wire(self):
        T=self.terms;n=u(len(T));A=[b'\0'+n+b''.join(b''.join(a.wire()for a in t.axes)+t.channels.wire()for t in T)]
        D=tuple(sorted({a for t in T for a in t.axes},key=lambda a:a.wire()));I={a:i for i,a in enumerate(D)}
        A.append(b'\1'+u(len(D))+b''.join(a.wire()for a in D)+n+b''.join(b''.join(u(I[a])for a in t.axes)+t.channels.wire()for t in T))
        Z=[];neutral=Channels();ok=True
        for t in T:
            if t.axes==(ONE,)*self.arity:neutral=t.channels;continue
            k=tuple(singleton(a)for a in t.axes)
            if any(v is None for v in k):ok=False;break
            Z.append((k,t.channels))
        if ok:
            R=tuple(tuple(sorted({k[j]for k,r in Z}))for j in range(self.arity));I=tuple({v:i for i,v in enumerate(T)}for T in R)
            def rank(k):
                z=0
                for v,T,J in zip(k,R,I):z=z*len(T)+J[v]
                return z
            B=sorted((rank(k),r)for k,r in Z);p=-1;w=b'\2'+neutral.wire()+b''.join(u(len(T))+b''.join(blob(v)for v in T)for T in R)+u(len(B))
            for j,r in B:w+=u(j-p-1)+r.wire();p=j
            A.append(w)
        return min(A,key=lambda w:(len(w),w))
    @classmethod
    def read(cls,R,arity):
        t=R.raw(1)[0];Z=[]
        if t==2:
            n=Channels.read(R)
            if n.total:Z.append(Term((ONE,)*arity,n))
            D=tuple(tuple(R.blob()for _ in range(R.uint()))for _ in range(arity));p=-1;size=prod(map(len,D))
            for _ in range(R.uint()):
                p+=R.uint()+1;r=Channels.read(R)
                if not 0<=p<size:raise ValueError('actual tuple block index')
                x=p;A=[]
                for T in reversed(D):x,j=divmod(x,len(T));A.append(Axis.table(0,((T[j],1),)))
                Z.append(Term(tuple(reversed(A)),r))
        elif t in (0,1):
            D=tuple(Axis.read(R)for _ in range(R.uint()))if t else ()
            for _ in range(R.uint()):
                A=tuple(D[index(R.uint(),len(D))]for _ in range(arity))if t else tuple(Axis.read(R)for _ in range(arity));Z.append(Term(A,Channels.read(R)))
        else:raise ValueError('actual adaptive compatibility channel code')
        return cls(arity,Z)


class Model:
    def __init__(self,base,K,R,bank,empty_rate=F(0),mode=0):
        self.base=bytes(base);self.old,self.rawbank,self.G,self.D,self.weights=decode_query(self.base);self.K=normalize_groups(K,R);self.R=R;self.B=bank;self.empty=F(empty_rate);self.mode=mode;self.X=Actual(R,self.K)
        if not 0<=self.empty<1 or mode not in(0,1)or R.mode!=0 or bank.arity!=len(R.base.atoms)or K.schema.G.wire()!=self.G.wire()or K.schema.bank.wire()!=self.rawbank.wire()or K.schema.target_field!=1:raise ValueError('actual same complete adaptive contextual law')
        if not any(t.axes==(ONE,)*bank.arity and t.channels.old>0 for t in bank.terms):raise ValueError('actual strict neutral old channel reserve')
        if mode and (not self.X.separable or any(t.channels.extra for t in bank.terms)):raise ValueError('actual detached query-only separable law')
        _,A=read_local(self.old);self.answers=tuple(A[-1].answers if isinstance(A,tuple)else A.answers);self.I={w:i for i,w in enumerate(self.answers)}
        for t in bank.terms:
            if any(i>=len(self.answers)for i,v in t.channels.extra)or any(a.tag and a.coordinate>=n for a,n in zip(t.axes,self.X.shape)):raise ValueError('actual typed channel/axis extent')
    def wire(self):
        K=self.K;P=K.program;S=P.schema
        z=shared_schema(S)+u(P.modulus)+u(len(P.steps))+b''.join(s.wire(S)for s in P.steps)+u(len(P.outputs))+b''.join(map(u,P.outputs))
        z+=u(len(K.groups))+b''.join(u(g)+u(len(I))+b''.join(map(u,I))for g,I in K.groups)
        z+=recipe_body(self.R,S,self.D)+u(self.empty.numerator)+u(self.empty.denominator)+bytes((self.mode,))+self.B.wire()
        return b'JCT2'+self.base[4:]+z
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'JCT2':raise ValueError('actual adaptive gate checkpoint')
        base=query_prefix(R);old,bank,G,D,t=decode_query(base);S=read_schema(R,G,bank);q=R.uint();T=tuple(Step.read(R,S)for _ in range(R.uint()));O=tuple(R.uint()for _ in range(R.uint()));P=Program(S,q,T,O)
        K=Keys(P,tuple((R.uint(),tuple(R.uint()for _ in range(R.uint())))for _ in range(R.uint())));J=read_recipe(R,S,D);a=F(R.uint(),R.uint());mode=R.raw(1)[0];B=Bank.read(R,len(J.base.atoms));M=cls(base,K,J,B,a,mode);finish(R,M.wire());return M
    def without_head(self):return Model(self.base,self.K,self.R,self.B.without_head(),self.empty,self.mode)
    def detached(self):return Model(self.base,self.K,self.R,self.B.without_head(),self.empty,1)
    def ratio(self,V,target,y,bx,current,by,*,W=None,cache_cells=0):
        b=tuple(map(F,bx));p=tuple(map(F,current));B=(F(by),F(by))if isinstance(by,(F,int))else tuple(map(F,by))
        if any(len(z)!=2 or not 0<z[0]<=z[1]<=1 for z in(b,p,B)):raise ValueError('actual positive complete old targets')
        D=O=Q=0;lo=hi=F(0);L=V.L;j=self.I.get(y,-1);T=[];A=[]
        with ContextView(V,self.K,W=W,cache_cells=cache_cells)as C:
            S,k=self.X.term_stats(C,target,self.B)
            for t,(n,h,R)in zip(self.B.terms,S):
                r=t.channels;D=add(D,mul(n,r.total,L),L);O=add(O,mul(n,r.old,L),L);Q=add(Q,mul(h,r.dynamic,L),L)
                lo+=h*(r.reserve+F(dict(r.extra).get(j,0),B[1]));hi+=h*(r.reserve+F(dict(r.extra).get(j,0),B[0]))
                if r.dynamic:T.append(WTerm(r.dynamic,t.axes));A.append((mul(n,r.dynamic,L),mul(h,r.dynamic,L),R))
            if self.mode and D>O and k is not None:
                n,H=detached_counts(SimpleNamespace(arity=self.B.arity,terms=tuple(T)),tuple(A),k,L)
                if n!=D-O:raise AssertionError('actual conditional dynamic donor normalization')
                q=F(D-O,D)*H;z=(F(O,D)+q/p[1],F(O,D)+q/p[0]);return z,z
        if not D:
            a=self.empty;z=(1-a+a*b[0]/p[1],1-a+a*b[1]/p[0]);return z,z
        if self.mode:
            if D==O:return (F(1),F(1)),(F(1),F(1))
            # General arbitrary-render actual positive fallback from
            # existing complete dynamic marginal executor. Unit old
            # target/current gives exact detached render probability.
            M=WModel(self.base,self.K,self.R,WBank(self.B.arity,T),F(1,2),1);z,_=M.ratio(V,target,y,(F(1),F(1)),(F(1),F(1)),F(1),W=W,cache_cells=cache_cells);H=2*z[0]-1
            if z[0]!=z[1]:raise AssertionError('actual exact detached render fallback')
            q=F(D-O,D)*H;r=(F(O,D)+q/p[1],F(O,D)+q/p[0]);return r,r
        return (F(O,D)+lo/(D*p[1]),F(O,D)+hi/(D*p[0])),(F(O,D)+F(Q,D)/p[1],F(O,D)+F(Q,D)/p[0])
