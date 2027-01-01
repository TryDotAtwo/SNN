"""Learn latent equality keys from raw donor demand and full background.

This is not exact raw-byte equality or an imposed ontology. Actual
physical classifiers map source-derived role values to shared finite
latent classes. For a separable k-ary donor join, sufficient counts per
raw feature atom and every compatible rendered-target inverse give
exact all-use changed denominator/numerator after arbitrary linked
class edits. Existing general Recipe.count is semantic fallback for
nonseparable/cyclic structure. Full portable class code and independent
decoded source score decide; no query gold answer in profile acquisition.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from itertools import product
from functools import reduce
from math import gcd,floor,ceil
from types import MappingProxyType
from causal_native_package import u
from causal_join_emitter import Recipe,Atom,Render,View,ref_validate,mul,add
from dynamic_clause_memory import Ref
from learned_span_operations import SpanBank,Operation,Expr,Machine,Row,Transition
from latent_rule_provenance import Arena
from predictive_state_operations import ticks,Refused as WorkRefused
from joint_latent_parse import Refused,Arithmetic


def vadd(a,b,sign=1):
    if len(a)!=len(b):raise AssertionError('actual same complete inverse extent')
    C=tuple(x+sign*y for x,y in zip(a,b))
    if min(C,default=0)<0:raise AssertionError('actual subset sufficient counts')
    return C


def product_int(X,L):
    z=1
    for x in X:z=mul(z,x,L)
    return z


def products(rows,c,k,L):
    return tuple(product_int((D.get(c,(0,)*k)[j]for D in rows),L)for j in range(k))


def counts(rows,k,L):
    C=set().union(*(set(D)for D in rows));z=(0,)*k
    for c in C:z=vadd(z,products(rows,c,k,L))
    n=z[0];h=sum(z[1:])
    if not 0<=h<=n:raise AssertionError('actual distinct inverse maps partition rendered hits')
    return n,h


@dataclass(frozen=True)
class Feature:
    group:int # one actual shared classifier physical cell
    ref:Ref
    def __post_init__(self):
        if type(self.group)is not int or self.group<0 or not isinstance(self.ref,Ref):raise ValueError('actual latent key feature')


class Problem:
    """Base independent donor components (arbitrary role arity and
    arbitrary local same-row aliases). Private raw feature is retained
    as a true witness variable: class merging does not silently dedup
    distinct raw feature bindings. Matched direct control retains the
    SAME raw feature variables, but omits latent equality.
    """
    def __init__(self,G,bank,recipe,features,target_field=1):
        self.G=G;self.bank=bank;self.base=recipe;self.features=tuple(features);self.target_field=target_field
        if not isinstance(recipe,Recipe)or len(recipe.atoms)<2 or len(self.features)!=len(recipe.atoms)or any(not isinstance(x,Feature)for x in self.features):
            raise Refused('actual variable-arity separable latent equality carrier')
        recipe.validate(G,bank,target_field)
        if recipe.render.op is not None:raise Refused('arbitrary renderer requires actual source join replay')
        S=set()
        for a,f in zip(recipe.atoms,self.features):
            Q={v for r,v in a.columns}
            if S&Q:raise Refused('already linked donor scopes require general exact join compiler')
            S.update(Q);ref_validate(f.ref,a.field,bank)
        self.groups=tuple(sorted({f.group for f in self.features}));self.arity=len(recipe.atoms)
    def direct(self):
        A=[];k=self.base.arity
        for a,f in zip(self.base.atoms,self.features):
            R=list(a.columns)
            if not any(r==f.ref for r,v in R):R.append((f.ref,k));k+=1
            A.append(Atom(a.field,a.template,tuple(R)))
        return Recipe(tuple(A),self.base.render)
    def materialize(self,labels,*,offers=None,L=None):
        B,R,I=materialize_many((self,),labels,offers=offers)
        return B,R[0]
    def with_keys(self,I):
        A=[];k=self.base.arity;latent=k;k+=1
        for a,f in zip(self.base.atoms,self.features):
            R=list(a.columns)
            if not any(r==f.ref for r,v in R):R.append((f.ref,k));k+=1
            R.append((Ref.call(I[f.group],f.ref),latent))
            A.append(Atom(a.field,a.template,tuple(R)))
        return Recipe(tuple(A),self.base.render)


def materialize_many(problems,labels,*,offers=None):
    """One actual shared latent classifier bank for ALL causal source
    and query uses. Global label gauge and shared op dedup only once.
    Alternate pure transforms must be checked on actual complete source
    cells (verify above the materialized full CP); unseen law explicit.
    """
    P=tuple(problems)
    if not P:raise ValueError('actual nonempty physical use bank')
    G=P[0].G;bank=P[0].bank
    if any(q.G.wire()!=G.wire()or q.bank.wire()!=bank.wire()for q in P):raise ValueError('actual same shared feature operation library')
    groups=tuple(sorted({g for q in P for g in q.groups}));D={g:{}for g in groups}
    for (g,w),c in labels.items():
        if g not in D or type(w)is not bytes or type(c)is not int or c<0:raise ValueError('actual finite shared key label')
        if c:D[g][w]=c
    C=tuple(sorted({0}|{v for H in D.values()for v in H.values()}));J={x:i for i,x in enumerate(C)}
    O=[];I={}
    for g in groups:
        E={w:J[c]for w,c in D[g].items()}
        o=Operation(1,Expr.lit(u(0)))if not E else Operation(1,Expr.trans(Expr.arg(),classifier_machine(E)))
        if offers is not None and g in offers:
            o=offers[g]
            if not isinstance(o,Operation)or o.arity!=1:raise ValueError('actual unary latent classifier offer')
        if o in bank.ops:I[g]=bank.ops.index(o)
        else:
            if o not in O:O.append(o)
            I[g]=len(bank.ops)+O.index(o)
    B=SpanBank(G,bank.ops+tuple(O),bank.routes)
    return B,tuple(q.with_keys(I)for q in P),I


def classifier_machine(extras):
    """Exact finite raw value -> latent class map, default0.
    Bottom-up suffix-equivalent trie state minimization, then canonical
    root-first numbering. No hidden value dictionary in execution.
    """
    T=[{}];F0=[0]
    for w,c in sorted(extras.items()):
        if type(w)is not bytes or type(c)is not int or c<=0:raise ValueError('actual nondefault key class')
        p=0
        for b in w:
            j=T[p].get(b)
            if j is None:j=len(T);T[p][b]=j;T.append({});F0.append(0)
            p=j
        F0[p]=c
    # Sink: all future input bytes ignored, default class0.
    S=[(0,())];I={(0,()):0};J={}
    for p in range(len(T)-1,-1,-1):
        K=(F0[p],tuple((b,J[j])for b,j in sorted(T[p].items())if J[j]))
        j=I.get(K)
        if j is None:j=len(S);I[K]=j;S.append(K)
        J[p]=j
    root=J[0];Q=[root];K={root:0}
    for p in Q:
        for j in (0,*(q for b,q in S[p][1])):
            if j not in K:K[j]=len(Q);Q.append(j)
    R=[]
    for p in Q:
        c,E=S[p];R.append(Row(Transition(K[0],b''),tuple((b,Transition(K[j],b''))for b,j in E),u(c)))
    return Machine(tuple(R))


@dataclass(frozen=True)
class Frame:
    token:object
    old:tuple # original old JML query mass (empty new expert fallback)
    current:tuple # actual strongest accepted direct JQG2 query mass
    roles:tuple # tuple maps physical raw-feature cell -> (N,H_E1,...)
    k:int # 1+number of exact compatible target inverse maps
    count:int=1


class Panel:
    """One all-use immutable observed-input chart for a fixed actual
    donor/feature program. The same raw feature variable can be tied
    across arbitrary role occurrences through Feature.group.
    """
    def __init__(self,P,L,W,bits,source_token,old_token):
        self.P=P;self.L=L;self.W=W;self.bits=bits;self.S=1<<bits;self.source_token=source_token;self.old_token=old_token
        if source_token is None or old_token is None:raise ValueError('actual immutable source/old law identity')
        self.A=Arena(L);self.frames=[];self.post=defaultdict(list);self.sealed=False
    def close(self):self.frames.clear();self.post.clear();self.A.close()
    def add(self,V,target,old,current,token,count=1):
        if self.sealed or token is None or V.G.wire()!=self.P.G.wire()or V.bank.wire()!=self.P.bank.wire()or V.target_field!=self.P.target_field or type(count)is not int or count<1:
            raise ValueError('actual fixed donor/source view')
        o=tuple(map(F,old));p=tuple(map(F,current))
        if len(o)!=2 or len(p)!=2 or not 0<o[0]<=o[1]<=1 or not 0<p[0]<=p[1]<=1:raise ValueError('actual old and current stopped query target intervals')
        X=[];A=[];fidx=len(self.frames);H=Arena(self.L)
        try:
            for E in self.P.base.render.inverse(target,self.L):H.add(2+len(E)+sum(len(w)for w in E.values()));X.append(E)
            k=1+len(X)
            for j,(atom,feature)in enumerate(zip(self.P.base.atoms,self.P.features)):
                R=tuple(r for r,v in atom.columns)+(feature.ref,);S=tuple(v for r,v in atom.columns);D={}
                with V.projected(atom.route,R)as rows:
                    for row in rows:
                        E={};ok=True;self.W.charge(1+len(row)+k,kind='actual raw latent-key sufficient counts')
                        for v,w in zip(S,row):
                            if v in E and E[v]!=w:ok=False;break
                            E[v]=w
                        if not ok:continue
                        cell=(feature.group,row[-1]);z=D.get(cell)
                        if z is None:self.A.add(3+len(cell[1])+k);z=[0]*k;D[cell]=z
                        z[0]+=1
                        for h,Q in enumerate(X,1):
                            if all(v not in Q or Q[v]==w for v,w in E.items()):z[h]+=1
                U={c:tuple(z)for c,z in D.items()}
                for c,z in U.items():
                    self.A.add(3);self.post[c].append((fidx,j,z))
                A.append(MappingProxyType(U))
            self.A.add(5+len(A));self.frames.append(Frame(token,o,p,tuple(A),k,count))
        except BaseException:self.close();raise
        finally:H.close()
    def seal(self,n):
        if self.sealed or len(self.frames)!=n or not self.frames:raise ValueError('actual complete source latent-key profile')
        self.sealed=True;return self
    def ratio(self,f,n,h,*,fallback='original'):
        if not 0<=h<=n:raise ValueError('actual normalized complete witness law')
        a,b=f.current
        if not n:
            if fallback=='current':return F(1),F(1)
            if fallback!='original':raise ValueError('actual declared empty recipe law')
            return f.old[0]/b,f.old[1]/a # JQG2 original old fallback
        return F(h,n)/b,F(h,n)/a
    def gain(self,f,n,h,alpha,fallback):
        l,r=self.ratio(f,n,h,fallback=fallback);a=F(alpha)
        p=1-a+a*l;q=1-a+a*r
        if p<=0:raise Refused('actual positive joined query reserve')
        return f.count*ticks(p,self.bits)[0],f.count*ticks(q,self.bits)[1]
    def all_class_upper(self,*,fallback='original'):
        """Every deterministic common-key assignment, any number of
        classes, arbitrary positive shared outer mixture rate. Each
        feature-cell tuple has full product-witness block. Hit fraction
        <= sum over inverse maps of product role-wise max hit/total.
        Relax independently per frame and role; clamp total to1. Empty
        actual join fallback included. Full physical minimum separate.
        """
        if not self.sealed or fallback not in ('original','current'):
            raise ValueError('actual sealed complete source and declared empty recipe law')
        z=0
        for f in self.frames:
            p=F(0)
            for j in range(1,f.k):
                q=F(1)
                for D in f.roles:
                    self.W.charge(1+len(D),kind='actual all-class latent key ratio bound')
                    q*=max((F(v[j],v[0])for v in D.values()),default=F(0))
                p+=q
            a=f.current[0];r=min(F(1),p)/a
            # Can always choose no join under free map, original old
            # fallback in actual shared JQG2 (current only nested mode).
            r=max(F(1),r,(f.old[1]/a if fallback=='original'else F(1)))
            z+=f.count*ticks(r,self.bits)[1]
        return z
    def demands(self):
        """Actual source positive demand hyperedges; arbitrary arity,
        all compatible raw feature cells. This finite proposal stream
        can be resource-partial; no pairwise-only exclusion.
        """
        seen=set();H=Arena(self.L)
        try:
            for f in self.frames:
                for h in range(1,f.k):
                    A=tuple(tuple(c for c,z in D.items()if z[h])for D in f.roles)
                    for P in product(*A):
                        self.W.charge(1+len(P),kind='actual variable-arity latent demand hyperedge')
                        c=frozenset(P)
                        if c not in seen:H.add(1+len(c));seen.add(c);yield c
        finally:H.close()


@dataclass(frozen=True)
class Trial:
    owner:object
    epoch:int
    edits:tuple
    changed:tuple # (frame, role class maps, n,h, raw score)
    raw:tuple


class State:
    """Exact sparse simultaneous all-use key edits; physical labels
    arbitrary finite ints, default0. State epoch protects stale trials.
    Source score uses actual fixed positive gate; reoptimize common
    JQG2 mixture from trial ratios without source/graph replay.
    """
    def __init__(self,P,alpha,labels=(),*,fallback='original'):
        if not P.sealed or not 0<F(alpha)<1:raise ValueError('actual sealed source and positive old reserve')
        self.P=P;self.L=P.L;self.alpha=F(alpha);self.fallback=fallback;self.labels=dict(labels);self.epoch=0
        if any(c not in P.post or type(k)is not int or k<0 for c,k in self.labels.items()):raise ValueError('actual observed physical key assignment')
        self.labels=MappingProxyType({c:k for c,k in self.labels.items()if k})
        self.A=Arena(self.L);self.rows=[];self.nh=[];self.scores=[];self.raw=(0,0)
        try:
            for f in P.frames:
                R=[]
                for D in f.roles:
                    T={}
                    for c,v in D.items():
                        j=self.labels.get(c,0);z=T.get(j)
                        if z is None:self.A.add(f.k+2);z=(0,)*f.k
                        T[j]=vadd(z,v)
                    R.append(MappingProxyType(T))
                R=tuple(R);n,h=counts(R,f.k,self.L);q=P.gain(f,n,h,self.alpha,self.fallback)
                self.A.add(4+len(R));self.rows.append(R);self.nh.append((n,h));self.scores.append(q);self.raw=(self.raw[0]+q[0],self.raw[1]+q[1])
        except BaseException:self.close();raise
    def close(self):self.rows.clear();self.nh.clear();self.scores.clear();self.A.close()
    def trial(self,edits):
        E=dict(edits);P=self.P;J=defaultdict(list);A=Arena(self.L)
        try:
            for c,b in E.items():
                if c not in P.post or type(b)is not int or b<0:raise ValueError('actual physical key cell edit')
                a=self.labels.get(c,0)
                if a==b:continue
                for i,r,z in P.post[c]:A.add(4+len(z));J[i].append((r,a,b,z))
            out=[];lo,hi=self.raw
            for i,U in sorted(J.items()):
                f=P.frames[i];old=self.rows[i];R=list(old);C=set();D={}
                for r,a,b,z in U:
                    if r not in D:
                        A.add(len(old[r])+1);D[r]=dict(old[r]);R[r]=D[r]
                    T=D[r];C.update((a,b));x=vadd(T[a],z,-1);y=vadd(T.get(b,(0,)*f.k),z)
                    if not any(x):T.pop(a)
                    else:T[a]=x
                    T[b]=y
                n,h=self.nh[i]
                for c in C:
                    x=products(old,c,f.k,self.L);y=products(R,c,f.k,self.L)
                    n+=y[0]-x[0];h+=sum(y[1:])-sum(x[1:])
                if not 0<=h<=n:raise AssertionError('actual changed full latent witness counts')
                q=P.gain(f,n,h,self.alpha,self.fallback);l,u=self.scores[i]
                lo+=q[0]-l;hi+=q[1]-u;A.add(4+len(R));out.append((i,tuple(MappingProxyType(x)if isinstance(x,dict)else x for x in R),n,h,q))
            return Trial(self,self.epoch,tuple(sorted(E.items())),tuple(out),(lo,hi))
        finally:A.close() # returned trial payload is caller-owned/hard AS external
    def mapping(self,Z=None):
        D=dict(self.labels)
        if Z is not None:
            self.check(Z)
            for c,b in Z.edits:
                if b:D[c]=b
                else:D.pop(c,None)
        return D
    def check(self,Z):
        if Z.owner is not self or Z.epoch!=self.epoch:raise ValueError('actual same immutable key epoch')
    def ratios(self,Z=None):
        D={}
        if Z is not None:self.check(Z);D={i:(n,h)for i,R,n,h,q in Z.changed}
        return tuple(self.P.ratio(f,*D.get(i,self.nh[i]),fallback=self.fallback)for i,f in enumerate(self.P.frames))
    def commit(self,Z):
        """Commit only after caller actual full decoded CP authority.
        Re-admit retained trial class maps, then atomically replace.
        """
        self.check(Z);D=self.mapping(Z);delta=0
        for i,R,n,h,q in Z.changed:
            f=self.P.frames[i];delta+=(sum(map(len,R))-sum(map(len,self.rows[i])))*(f.k+2)
        if delta>0:self.A.add(delta)
        for i,R,n,h,q in Z.changed:self.rows[i]=R;self.nh[i]=(n,h);self.scores[i]=q
        if delta<0:self.A.drop(-delta)
        self.labels=MappingProxyType(D);self.raw=Z.raw;self.epoch+=1
    def births(self):
        """Actual positive demand hyperedge class birth and linked
        merge. Single negative coordinate is never a global exclusion.
        """
        k=max(self.labels.values(),default=0)+1
        for C in self.P.demands():
            yield {c:k for c in C}
            J={self.labels.get(c,0)for c in C}
            if len(J)>1:
                d=min(J);yield {c:d for c in self.P.post if self.labels.get(c,0)in J and self.labels.get(c,0)!=d}
    def moves(self):
        K=tuple(sorted({0,*self.labels.values(),max(self.labels.values(),default=0)+1}))
        for c in self.P.post:
            a=self.labels.get(c,0)
            for b in K:
                if a!=b:yield {c:b}



@dataclass(frozen=True)
class JointTrial:
    owner:object
    epoch:int
    edits:tuple
    trials:tuple
    raw:tuple


class JointState:
    """One physical label map affects ALL supplied source/next field
    panels. Their provider/observed causal state must remain unchanged
    by the probability edit (actual public shadow law), not a hidden
    sampled branch. State-dependent support change uses full replay.
    """
    def __init__(self,panels,alphas,labels=(),*,fallbacks=None,complete_partition=False):
        P=tuple(panels);A=tuple(alphas);F0=('original',)*len(P)if fallbacks is None else tuple(fallbacks)
        if complete_partition is not True or not P or len(P)!=len(A)or len(P)!=len(F0)or any(p.bits!=P[0].bits or not p.sealed for p in P):raise ValueError('actual disjoint complete fixed-provider event partition and common log grid')
        self.cells=frozenset(c for p in P for c in p.post);self.labels=MappingProxyType(dict(labels));self.epoch=0
        if any(c not in self.cells or type(k)is not int or k<0 for c,k in self.labels.items()):raise ValueError('actual shared feature cell bank')
        self.states=[]
        try:
            for p,a,f in zip(P,A,F0):self.states.append(State(p,a,((c,k)for c,k in self.labels.items()if c in p.post),fallback=f))
        except BaseException:self.close();raise
        self.raw=tuple(sum(s.raw[j]for s in self.states)for j in (0,1))
    def close(self):
        for s in self.states:s.close()
        self.states.clear()
    def trial(self,edits):
        D=dict(edits)
        if any(c not in self.cells or type(k)is not int or k<0 for c,k in D.items()):raise ValueError('actual shared physical edit')
        Z=tuple(s.trial((c,k)for c,k in D.items()if c in s.P.post)for s in self.states)
        return JointTrial(self,self.epoch,tuple(sorted(D.items())),Z,tuple(sum(t.raw[j]for t in Z)for j in (0,1)))
    def check(self,T):
        if T.owner is not self or T.epoch!=self.epoch or len(T.trials)!=len(self.states):raise ValueError('actual same joint epoch')
        for s,t in zip(self.states,T.trials):s.check(t)
    def mapping(self,T=None):
        D=dict(self.labels)
        if T is not None:
            self.check(T)
            for c,k in T.edits:
                if k:D[c]=k
                else:D.pop(c,None)
        return D
    def materialize(self,T=None,*,offers=None):
        return materialize_many(tuple(s.P.P for s in self.states),self.mapping(T),offers=offers)
    def commit(self,T):
        """After independent full decoded joint authority only. Prepare
        immutable labels and all named positive reserve before mutation
        of ANY participating state; no partial named commit.
        """
        self.check(T);D=MappingProxyType(self.mapping(T));Z=[];R=defaultdict(int)
        for s,t in zip(self.states,T.trials):
            d=0;M=MappingProxyType(s.mapping(t))
            for i,V,n,h,q in t.changed:d+=(sum(map(len,V))-sum(map(len,s.rows[i])))*(s.P.frames[i].k+2)
            Z.append((s,t,M,d))
            if d>0:R[s.L]+=d
        held=[]
        try:
            for L,n in R.items():L.take(n);held.append((L,n))
        except BaseException:
            for L,n in held:L.release(n)
            raise
        for s,t,M,d in Z:
            if d>0:s.A.n+=d
            for i,V,n,h,q in t.changed:s.rows[i]=V;s.nh[i]=(n,h);s.scores[i]=q
            if d<0:s.A.drop(-d)
            s.labels=M;s.raw=t.raw;s.epoch+=1
        self.labels=D;self.raw=T.raw;self.epoch+=1
