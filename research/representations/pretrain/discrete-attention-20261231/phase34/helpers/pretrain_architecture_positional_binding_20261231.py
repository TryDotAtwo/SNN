"""Exact occurrence-position terminal law for asynchronous raw value binding.
Endpoint interval forests compile by exact prefix-sum messages; arbitrary finite
graphs have a complete direct fallback. Literal length tracked only if needed.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
from heapq import merge
from itertools import product
from math import prod
from pretrain_architecture_span_compiler_20261231 import Archive
from pretrain_architecture_variable_binding_20261231 import Bindings,Source,add,mul,scale,combine_restrictions
from pretrain_architecture_async_factor_20261231 import FactorCompiler,concatfactor,prefixfactor,source_map

@dataclass(frozen=True)
class Affine:
    c:int=0
    coef:tuple=()
    def __call__(self,L):return self.c+sum(a*L[j]for j,a in self.coef)
    @property
    def uses_length(self):return any(a for j,a in self.coef)
@dataclass(frozen=True)
class Interval:
    i:int
    j:int
    lower:object=None
    upper:object=None  # lower<=end_j-end_i<=upper
@dataclass(frozen=True)
class Unary:
    f:object      # (exclusive endpoint, literal length)->(mass,weighted moments)
    uses_length:bool=False

def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def neg(x):return None if x is None else -x
def evalbound(x,L):return x(L)if isinstance(x,Affine)else x

class PositionLaw:
    def __init__(self,C,intervals=(),unary=None):
        self.C=C;self.n=C.n;self.I=tuple(intervals);self.U=dict(unary or {})
        self.zero=C.zero;self.one=C.one
        assert all(0<=x.i<self.n and 0<=x.j<self.n for x in self.I)
        for x in self.I:
            for b in (x.lower,x.upper):
                assert b is None or isinstance(b,int)or isinstance(b,Affine)
                if isinstance(b,Affine):assert isinstance(b.c,int) and all(0<=j<self.n and isinstance(a,int)for j,a in b.coef)
        assert all(0<=j<self.n and isinstance(u,Unary)for j,u in self.U.items())
        self.needs_length=any(isinstance(b,Affine)and b.uses_length for x in self.I for b in (x.lower,x.upper))or any(u.uses_length for u in self.U.values())
        # Reuse the existing exact chronological end-position index, explicitly
        # verify state IDs against the current common SAM.
        self.A=Archive(C.raw)
        assert (self.A.to,self.A.link,self.A.length,self.A.pref)==(C.A.to,C.A.link,C.A.l,C.A.pref)
        self.cache={};self.dom={}
        self.stats={'terminal_queries':0,'cache_hits':0,'forest_calls':0,'fallback_calls':0,'range_queries':0,'enumeration_steps':0}
    def domain(self,j,a):
        key=(j,a)
        if key not in self.dom:
            t=self.C.src[j].cut
            self.dom[key]=tuple(merge(*(self.A.A[p][i:k]for p,i,k in self.A.windows(a,1,t)))) if a else ()
            assert len(self.dom[key])==self.C.count[t][a] if a else not self.dom[key]
        return self.dom[key]
    def bounds(self,L):
        B={}
        for f in self.I:
            i,j=f.i,f.j;l,u=evalbound(f.lower,L),evalbound(f.upper,L)
            if i==j:
                if l is not None and l>0 or u is not None and u<0:return None
                continue
            if i>j:i,j=j,i;l,u=neg(u),neg(l)
            if (i,j)in B:
                a,b=B[i,j]
                l=a if l is None else l if a is None else max(l,a)
                u=b if u is None else u if b is None else min(u,b)
            if l is not None and u is not None and l>u:return None
            B[i,j]=l,u
        return B
    def mass(self,S,L,force=None):
        S=tuple(S);L=tuple(L)if self.needs_length else (0,)*self.n
        assert force in (None,'enumerate','dense_tree')
        key=(S,L,force);self.stats['terminal_queries']+=1
        if key in self.cache:self.stats['cache_hits']+=1;return self.cache[key]
        D=[self.domain(j,a)for j,a in enumerate(S)]
        B=self.bounds(L)
        if B is None or any(not d for d in D):val=self.zero
        else:
            V=[]
            for j,d in enumerate(D):
                if j in self.U:
                    v=[tuple(map(F,self.U[j].f(e,L[j])))for e in d]
                    assert all(len(w)==len(self.one)and w[0]>=0 for w in v)
                else:v=[self.one]*len(d)
                V.append(v)
            # Merge parallel intervals, orient both ways, identify actual forest.
            A=[{}for _ in D];P=list(range(self.n));forest=True
            def find(i):
                while P[i]!=i:i=P[i]
                return i
            for (i,j),(l,u)in B.items():
                A[i][j]=l,u;A[j][i]=neg(u),neg(l)
                a,b=find(i),find(j)
                if a==b:forest=False
                else:P[a]=b
            if forest and force!='enumerate':
                self.stats['forest_calls']+=1
                val=self.forest(D,V,A,force=='dense_tree')
            else:
                self.stats['fallback_calls']+=1
                val=self.enumerate(D,V,A)
        self.cache[key]=val
        return val
    def forest(self,D,V,A,dense=False):
        seen=set();val=self.one
        for root in range(self.n):
            if root in seen:continue
            O=[root];parent={root:-1};seen.add(root)
            for j in O:
                for k in A[j]:
                    if k==parent[j]:continue
                    assert k not in seen;seen.add(k);O.append(k);parent[k]=j
            for j in reversed(O):
                p=parent[j]
                if p<0:
                    s=self.zero
                    for w in V[j]:s=add(s,w)
                    val=mul(val,s);continue
                l,u=A[p][j];c=D[j];d=D[p]
                Q=[self.zero]
                if not dense:
                    for w in V[j]:Q.append(add(Q[-1],w))
                for k,e in enumerate(d):
                    self.stats['range_queries']+=1
                    if dense:
                        z=self.zero
                        for q,f in enumerate(c):
                            if (l is None or f-e>=l)and(u is None or f-e<=u):z=add(z,V[j][q])
                    else:
                        a=0 if l is None else bisect_left(c,e+l)
                        b=len(c)if u is None else bisect_right(c,e+u)
                        z=sub(Q[b],Q[a])if b>=a else self.zero
                    V[p][k]=mul(V[p][k],z)
        return val
    def enumerate(self,D,V,A):
        # Complete exact finite fallback; order by actual domain sizes and
        # prune relations to earlier chosen endpoints, no fixed arity cap.
        O=sorted(range(self.n),key=lambda j:(len(D[j]),-len(A[j]),j));val=self.zero
        def go(i,X,w):
            nonlocal val
            if i==len(O):val=add(val,w);return
            j=O[i]
            for k,e in enumerate(D[j]):
                self.stats['enumeration_steps']+=1
                if any(f in X and ((l is not None and X[f]-e<l)or(u is not None and X[f]-e>u))for f,(l,u)in A[j].items()):continue
                X[j]=e;go(i+1,X,mul(w,V[j][k]));del X[j]
        go(0,{},self.one)
        return val

class PositionedFactorCompiler(FactorCompiler):
    def __init__(self,C,relations,positions,restrict=None,schedule='lag',representation='implicit'):
        super().__init__(C,relations,restrict,schedule,representation)
        assert positions.C is C
        self.positions=positions
    def initial(self):
        # Use existing cursor slot as (restriction cursor, generated length).
        return {(cs,tuple(t[:5]+((t[5],0),)for t in ts)):w for (cs,ts),w in super().initial().items()}
    def take(self,j,i,t,x):
        p,l=t[5]
        out=super().take(j,i,t[:5]+(p,),x)
        return [(u[:5]+((u[5],l+int(e is not None)if self.positions.needs_length else 0),),w,e)for u,w,e in out]
    def end(self,st):
        cs,ts=st
        if any(c is not None for c in cs):return self.zero
        a=F(1);S=[];L=[]
        for j,(s,q,b,off,cl,(z,l))in enumerate(ts):
            if not s or j in self.fix and z<len(self.fix[j][0]):return self.zero
            a*=F(self.C.src[j].u[q]);S.append(s);L.append(l)
        return scale(self.positions.mass(S,L),a)
    def output(self,j,prefix=b''):
        if self.graph is not None:return super().output(j,prefix)
        # Position-aware exact replay fallback, using same terminal law.
        def event(r,e):
            rr=combine_restrictions([self.fix[j],(r,e)]if j in self.fix else [(r,e)])
            if rr is None:return self.zero
            C=PositionedFactorCompiler(self.C,self.R,self.positions,{**self.fix,j:rr},self.schedule,self.representation)
            val=C.stream()
            for k in ('successor_edges','stream_paths'):self.stats[k]+=C.stats[k]
            return val
        d=event(prefix,False)[0]
        if not d:return None
        a=self.C.A.walk(prefix);assert a>=0
        z={None:event(prefix,True)[0]/d}
        for x in self.C.A.to[a]:
            m=event(prefix+bytes([x]),False)[0]
            if m:z[x]=m/d
        assert sum(z.values())==1
        return z

def poscheck():
    import random,time,json
    from pretrain_architecture_allspan_snapshot_20261231 import Weighted
    R=random.Random(93);ncheck=0
    for a in range(6):
        raw=bytes(R.randrange(3)for _ in range(8));A=sorted(set(raw));src=[]
        for j in range(3):
            E={x:[(p,(p+x)%2,F(1+(x%2)),(p+x,))for p in range(2)]for x in A}
            src.append(Source(Weighted(E,2,[0]),(F(1),F(0)),(F(1),F(1)),len(raw)-j))
        C=Bindings(raw,src)
        # X,Y,Z same contiguous occurrence of Z=X||Y: e_Z−e_X=|Y| and e_Z−e_Y=0.
        I=[Interval(0,2,Affine(0,((1,1),)),Affine(0,((1,1),))),Interval(1,2,0,0)]
        U={0:Unary(lambda e,l:(F(1+e+l),F((1+e+l)*l)),True),1:Unary(lambda e,l:(F(1+e%2),F(0)))}
        for cyclic in [False,True]:
            L=PositionLaw(C,I+([Interval(0,1,1,None)]if cyclic else []),U)
            W=[source_map(raw,s)for s in src];P=[]
            for j,s in enumerate(src):
                D={}
                for p in range(s.cut):
                    for e in range(p+1,s.cut+1):D.setdefault(raw[p:e],[]).append(e)
                P.append(D)
            for fix in [{},{0:(raw[:1],False)},{2:(raw[:2],True)},{2:(b'\xff',False)}]:
                H=[];total=C.zero
                for word in W[2]:
                    for k in range(1,len(word)):
                        y=(word[:k],word[k:],word)
                        if not all(v in D for v,D in zip(y,W))or not all(y[j]==r if e else y[j].startswith(r)for j,(r,e)in fix.items()):continue
                        l=tuple(map(len,y))
                        w=C.one
                        for j,yy in enumerate(y):w=mul(w,scale(W[j][yy],F(1,len(P[j][yy]))))
                        for e in product(*(P[j][yy]for j,yy in enumerate(y))):
                            if e[2]-e[0]!=l[1] or e[2]!=e[1] or cyclic and e[1]-e[0]<1:continue
                            v=w
                            for j,u in U.items():v=mul(v,u.f(e[j],l[j]))
                            total=add(total,v);H.append((y,v))
                Q=PositionedFactorCompiler(C,[concatfactor(A,1)],L,fix)
                assert Q.build();assert Q.mass()==total,(raw,Q.mass(),total);ncheck+=1
                for j in range(3):
                    for r in [b'',raw[:1],b'\xff']:
                        compare_laws(Q,H,j,r);ncheck+=1
            # Explicit direct occurrence law crosscheck for selected actual spellings.
            for y in product(*[list(D)[:3]for D in P]):
                S=tuple(C.A.walk(yy)for yy in y);l=tuple(map(len,y))
                assert L.mass(S,l)==L.mass(S,l,'enumerate');ncheck+=1
            if not cyclic:
                Q=PositionedFactorCompiler(C,[concatfactor(A,1)],L);Q.build(max_states=0)
                assert Q.mass()==PositionedFactorCompiler(C,[concatfactor(A,1)],L).stream();ncheck+=1
    # Positive repeated occurrence domains, compare optimized forest vs
    # strong direct dense tree messages rather than Cartesian triples.
    raw=b'a'*512;M=Weighted({97:[(0,0,F(1),(1,))]},1,[0])
    src=[Source(M,(F(1),),(F(1),),512-j*17)for j in range(3)]
    C=Bindings(raw,src);I=[Interval(0,2,Affine(0,((1,1),)),Affine(0,((1,1),))),Interval(1,2,-5,7)]
    U={j:Unary(lambda e,l:(F(e+l),F((e+l)*(e%7))),True)for j in range(3)}
    st=time.perf_counter();L=PositionLaw(C,I,U);setup=time.perf_counter()-st
    y=(b'a',b'a'*5,b'a'*6);S=tuple(C.A.walk(v)for v in y);d=tuple(map(len,y))
    st=time.perf_counter();x=L.mass(S,d);t=time.perf_counter()-st
    st=time.perf_counter();q=L.mass(S,d,'dense_tree');dt=time.perf_counter()-st
    assert q==x
    return {'exact_checks':ncheck,'bench':{'domain_sizes':[len(L.domain(j,a))for j,a in enumerate(S)],'setup_seconds':setup,'range_seconds':t,'strong_dense_tree_seconds':dt,'mass':str(x[0]),'moment':str(x[1]),'stats':L.stats}}
if __name__=='__main__':
    import json
    print(json.dumps(poscheck(),sort_keys=True))
