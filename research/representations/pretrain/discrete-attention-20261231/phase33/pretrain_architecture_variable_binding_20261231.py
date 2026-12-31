"""Exact equality/inequality binding across nonempty raw prior substrings.
No delimiter or gold name grammar. All masses and additive moments use Fraction.
Dependencies are project-native finite weighted span source and suffix automaton.
"""
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from math import prod,factorial
from dataclasses import dataclass
from functools import lru_cache
from pretrain_architecture_allspan_snapshot_20261231 import SAM,Weighted
from pretrain_architecture_dyadic_span_20261231 import pow2

def add(x,y):return tuple(a+b for a,b in zip(x,y))
def scale(x,a):return tuple(a*b for b in x)
def mul(x,y):
    return (x[0]*y[0],)+tuple(x[0]*b+a*y[0]for a,b in zip(x[1:],y[1:]))
def accum(d,key,val):
    if not any(val):return
    if key in d:d[key]=add(d[key],val)
    else:d[key]=val

@dataclass(frozen=True)
class Source:
    M:object
    v:tuple
    u:tuple
    cut:int
    def __post_init__(self):
        assert len(self.v)==len(self.u)==self.M.n
        assert all(x>=0 for x in self.v+self.u)

def normalize_partition(blocks):
    return tuple(sorted((tuple(sorted(b))for b in blocks if b),key=lambda x:x[0]))
def merge_partition(P,i,j):
    a=next(b for b in P if i in b);b=next(b for b in P if j in b)
    if a==b:return P
    return normalize_partition([c for c in P if c!=a and c!=b]+[a+b])
def combine_restrictions(rs):
    # Return (raw prefix, complete flag), or None for inconsistent equal spellings.
    r=b'';complete=False
    for p,c in rs:
        if c:
            if (complete and p!=r)or not p.startswith(r):return None
            r=p;complete=True
        elif complete:
            if not r.startswith(p):return None
        elif len(p)>len(r):
            if not p.startswith(r):return None
            r=p
        elif not r.startswith(p):return None
    return r,complete

class Bindings:
    def __init__(self,raw,sources,max_tensor_cells=None,query_budget=1):
        self.raw=bytes(raw);self.src=tuple(sources);self.A=SAM(self.raw)
        self.n=len(self.src);assert self.n>0
        self.k=self.src[0].M.k
        assert all(s.M.k==self.k and 0<=s.cut<=len(raw)for s in self.src)
        assert isinstance(query_budget,int) and query_budget>0
        assert max_tensor_cells is None or isinstance(max_tensor_cells,int) and max_tensor_cells>=0
        self.maxcells=max_tensor_cells;self.qbudget=query_budget
        self.zero=(F(0),)*(self.k+1);self.one=(F(1),)+(F(0),)*self.k
        self.order=sorted(range(len(self.A.l)),key=self.A.l.__getitem__)
        self.count={}
        for cut in sorted({s.cut for s in self.src}):
            c=[0]*len(self.order)
            for a in self.A.pref[1:cut+1]:c[a]+=1
            for a in reversed(self.order[1:]):c[self.A.link[a]]+=c[a]
            self.count[cut]=c
        self.paths=[0]*len(self.order);self.paths[0]=1
        for a in self.order:
            for b in self.A.to[a].values():self.paths[b]+=self.paths[a]
        self.cache={};self.plans={};self.back={};self.stats={'mode_arc_visits':0,'direct_path_edges':0,'compiled_tensor_cells':0}
        self.edge={}
        for j,s in enumerate(self.src):
            for x,es in s.M.E.items():
                f=defaultdict(list);b=defaultdict(list)
                for a,c,w,m in es:
                    w=F(w);m=tuple(m)
                    assert w>=0
                    val=(w,)+tuple(w*t for t in m)
                    if w:f[a].append((c,val));b[c].append((a,val))
                self.edge[j,x,False]=f;self.edge[j,x,True]=b
    def _occ(self,B,s):
        if s==0:return 0
        return prod(self.count[self.src[j].cut][s]for j in B)
    def _tensor_init(self,B,end=False):
        vs=[self.src[j].u if end else self.src[j].v for j in B]
        d={}
        for es in product(*(list((i,F(w))for i,w in enumerate(v)if w)for v in vs)):
            d[tuple(i for i,w in es)]=scale(self.one,prod(w for i,w in es))
        return d
    def _advance(self,B,d,x,back=False):
        # Apply Kronecker factors one mode at a time, no expanded Kronecker matrix.
        for mode,j in enumerate(B):
            out={};e=self.edge.get((j,x,back),{})
            for a,w in d.items():
                for b,v in e.get(a[mode],()):
                    self.stats['mode_arc_visits']+=1
                    c=a[:mode]+(b,)+a[mode+1:]
                    accum(out,c,mul(w,v))
            d=out
            if not d:break
        return d
    def _dot(self,a,b):
        if len(a)>len(b):a,b=b,a
        val=self.zero
        for i,w in a.items():
            if i in b:val=add(val,mul(w,b[i]))
        return val
    def _choose(self,B):
        if B in self.plans:return self.plans[B]['route']
        # Dense structural coordinate/edge-visit proxies, not measured time.
        n=prod(self.src[j].M.n for j in B);states=len(self.order)
        cells=states*n*(self.k+1)
        cT=0;cD=0
        for a in self.order:
            for x in self.A.to[a]:
                c=sum(len(self.src[j].M.E.get(x,()))for j in B)
                cD+=self.paths[a]*c
                cT+=sum((n//self.src[j].M.n)*len(self.src[j].M.E.get(x,()))for j in B)
        # Charge dot/terminal construction per state vs per literal, plus a
        # conservative direct-prefix traversal for each expected query.
        cT+=states*n
        cD+=sum(self.paths[1:])*sum(self.src[j].M.n for j in B)
        route='tensor' if cT<=self.qbudget*cD and (self.maxcells is None or self.stats['compiled_tensor_cells']+cells<=self.maxcells)else 'direct'
        self.plans[B]={'route':route,'tensor_cells':cells,'tensor_proxy':cT,'direct_proxy':cD,'expected_queries':self.qbudget}
        return route
    def _compile(self,B):
        if B in self.back:return self.back[B]
        fin=self._tensor_init(B,True);D=[None]*len(self.order)
        for a in reversed(self.order):
            d={i:scale(v,self._occ(B,a))for i,v in fin.items()if self._occ(B,a)}
            for x,b in self.A.to[a].items():
                for i,v in self._advance(B,D[b],x,True).items():accum(d,i,v)
            D[a]=d
        self.back[B]=D;self.stats['compiled_tensor_cells']+=self.plans[B]['tensor_cells']
        return D
    def _rvector(self,B,r):
        d=self._tensor_init(B)
        for x in r:d=self._advance(B,d,x)
        return d
    def _direct(self,B,r,exact):
        a=self.A.walk(r)
        if a<0:return self.zero
        single=[self._rvector((j,),r)for j in B];end=[self._tensor_init((j,),True)for j in B]
        val=self.zero
        stack=[(a,single)]
        while stack:
            s,vs=stack.pop()
            occ=self._occ(B,s)
            if occ:
                z=scale(self.one,occ)
                for v,u in zip(vs,end):z=mul(z,self._dot(v,u))
                val=add(val,z)
            if not exact:
                for x,b in self.A.to[s].items():
                    vv=[self._advance((j,),v,x)for j,v in zip(B,vs)]
                    self.stats['direct_path_edges']+=1
                    if all(vv):stack.append((b,vv))
        return val
    def moment(self,B,r=b'',exact=False):
        B=tuple(sorted(B));r=bytes(r);assert B
        key=(B,r,bool(exact))
        if key in self.cache:return self.cache[key]
        a=self.A.walk(r)
        if a<0 or exact and not r:val=self.zero
        elif self._choose(B)=='direct':val=self._direct(B,r,exact)
        else:
            if exact:
                val=scale(self._dot(self._rvector(B,r),self._tensor_init(B,True)),self._occ(B,a))
            else:
                val=self._dot(self._rvector(B,r),self._compile(B)[a])
        self.cache[key]=val
        return val
    def program(self,eq=(),neq=()):
        return BindingProgram(self,eq,neq)

class BindingProgram:
    def __init__(self,C,eq,neq):
        self.C=C;self.P=tuple((i,)for i in range(C.n))
        for i,j in eq:
            assert 0<=i<C.n and 0<=j<C.n
            self.P=merge_partition(self.P,i,j)
        p={i:b[0]for b in self.P for i in b}
        self.edges=sorted({tuple(sorted((p[i],p[j])))for i,j in neq})
        self.impossible=any(i==j for i,j in self.edges)
        self.partition_count=0
        self.clique=len(self.edges)==len(self.P)*(len(self.P)-1)//2
        # For a general sparse inequality graph, combine identical partitions
        # as edges are expanded; complete graph uses subset recurrence.
        self.coeff={}
        if not self.impossible and not self.clique:
            d={self.P:1}
            for i,j in self.edges:
                a=defaultdict(int)
                for P,c in d.items():
                    a[P]+=c;a[merge_partition(P,i,j)]-=c
                d={P:c for P,c in a.items()if c}
            self.coeff=d;self.partition_count=len(d)
    def mass(self,restrict=None):
        if self.impossible:return self.C.zero
        R=restrict or {};assert all(0<=j<self.C.n for j in R)
        def term(B):
            rr=combine_restrictions([R[j]for j in B if j in R])
            return self.C.zero if rr is None else self.C.moment(B,*rr)
        T=self.C.zero
        if self.clique:
            # Möbius inversion, choose the unique block containing the first
            # remaining original equality class. O(3^k) subset operations.
            @lru_cache(None)
            def go(S):
                if S==0:return self.C.one
                b=S&-S;rest=S^b;U=rest;v=self.C.zero
                while True:
                    bset=b|U
                    C=tuple(j for i,B in enumerate(self.P)if bset>>i&1 for j in B)
                    w=scale(mul(term(C),go(S^bset)),(-1)**U.bit_count()*factorial(U.bit_count()))
                    v=add(v,w)
                    if U==0:break
                    U=(U-1)&rest
                return v
            T=go((1<<len(self.P))-1)
        else:
            for P,c in self.coeff.items():
                v=scale(self.C.one,c)
                for B in P:v=mul(v,term(B))
                T=add(T,v)
        assert T[0]>=0
        return T
    def next(self,j,prefix=b'',fixed=None):
        # Fixed variables already emitted complete values, or constrained
        # by admissible external choices; current j not yet fixed.
        fixed=dict(fixed or {});assert j not in fixed
        r=bytes(prefix);d=self.mass({**fixed,j:(r,False)})[0]
        if not d:return None  # unavailable/unsupported: caller's declared fallback
        a=self.C.A.walk(r);assert a>=0
        z={None:self.mass({**fixed,j:(r,True)})[0]/d}
        for x in self.C.A.to[a]:
            z[x]=self.mass({**fixed,j:(r+bytes([x]),False)})[0]/d
        assert sum(z.values())==1
        return z

def selftest():
    import random,itertools,json,time
    R=random.Random(842)
    def make(raw,cut,n=2,k=2):
        A=sorted(set(raw)); E={}
        for x in A:
            E[x]=[(i,j,F(R.randrange(1,4),4),tuple(R.randrange(3)for _ in range(k)))for i in range(n)for j in range(n)if R.randrange(3)>0]
        return Source(Weighted(E,n,[0]*k),tuple(F(R.randrange(1,3))for _ in range(n)),tuple(F(R.randrange(1,3))for _ in range(n)),cut)
    def srcweights(raw,s):
        D={};z=(F(0),)*(s.M.k+1)
        for j in range(s.cut):
            for k in range(j+1,s.cut+1):
                y=raw[j:k];M,N=s.M.product(y)
                a=(sum(s.v[i]*M[i][l]*s.u[l]for i in range(s.M.n)for l in range(s.M.n)),)+tuple(sum(s.v[i]*N[b][i][l]*s.u[l]for i in range(s.M.n)for l in range(s.M.n))for b in range(s.M.k))
                D[y]=add(D.get(y,z),a)
        return D
    ncheck=0
    for _ in range(12):
        raw=bytes(R.randrange(3)for i in range(6));src=[make(raw,R.randrange(3,7))for _ in range(3)]
        D=[srcweights(raw,s)for s in src]
        C=Bindings(raw,src,query_budget=100);B=Bindings(raw,src,max_tensor_cells=0)
        for masks in range(1,8):
            ids=tuple(i for i in range(3)if masks>>i&1)
            for r in [b'',raw[:1],raw[1:3],b'\xff']:
                for exact in [False,True]:
                    val=C.zero
                    for y in D[ids[0]]:
                        if (y==r if exact else y.startswith(r)):
                            a=C.one
                            for i in ids:a=mul(a,D[i].get(y,C.zero))
                            val=add(val,a)
                    assert C.moment(ids,r,exact)==B.moment(ids,r,exact)==val,('moment',raw,ids,r,exact)
                    ncheck+=2
        for eq,neq in [((),()), ([(0,1)],[(1,2)]),((),[(0,1),(1,2)]),((),[(0,1),(1,2),(0,2)]), ([(0,1)],[(0,1)])]:
            P=C.program(eq,neq);Q=B.program(eq,neq)
            H=[]
            for y in itertools.product(*D):
                if any(y[i]!=y[j]for i,j in eq)or any(y[i]==y[j]for i,j in neq):continue
                a=C.one
                for j,v in enumerate(y):a=mul(a,D[j][v])
                H.append((y,a))
            for rs in [{},{0:(raw[:1],False)},{1:(raw[:2],True)},{0:(raw[:1],True),2:(raw[:2],False)},{0:(b'\xff',False)}]:
                a=C.zero
                for y,v in H:
                    if all(y[i]==r if e else y[i].startswith(r)for i,(r,e)in rs.items()):a=add(a,v)
                assert P.mass(rs)==Q.mass(rs)==a,('program',raw,eq,neq,rs,P.mass(rs),a)
                ncheck+=2
            for j in range(3):
                for r in [b'',raw[:1],b'\xff']:
                    z=P.next(j,r);q=Q.next(j,r)
                    assert z==q
                    ncheck+=1
    # Fresh deterministic synthetic structural control; no corpus or quality claim.
    raw=bytes(R.randrange(12)for _ in range(384));src=[make(raw,len(raw)-x,n=2,k=1)for x in [0,17,39]]
    st=time.perf_counter();C=Bindings(raw,src,query_budget=8);P=C.program(eq=[(0,1),(1,2)])
    val=P.mass();prep=time.perf_counter()-st
    assert val[0]>0
    st=time.perf_counter();D=Bindings(raw,src,max_tensor_cells=0);Q=D.program(eq=[(0,1),(1,2)]);assert Q.mass()==val
    direct=time.perf_counter()-st
    st=time.perf_counter()
    for r in [b'',raw[20:22],raw[10:13]]:
        assert P.next(0,r)==Q.next(0,r)
    query=time.perf_counter()-st
    return {'exact_comparisons':ncheck,'archive_bytes':len(raw),'SAM_states':len(C.order),'distinct_spans':sum(C.paths[1:]),'root_mass_num_bits':val[0].numerator.bit_length(),'den_bits':val[0].denominator.bit_length(),'tensor_seconds':prep,'direct_seconds':direct,'combined_prefix_control_seconds':query,'compiled_stats':C.stats,'direct_stats':D.stats,'plans':[{**v,'B':k}for k,v in C.plans.items()]}

def detbench():
    import random,itertools,time,json
    R=random.Random(20261231)
    # Deterministic positive total transitions, representative native
    # low-bit maps: no structural zero can prune direct literal paths.
    raw=bytes(R.randrange(16)for _ in range(384))
    src=[]
    for j in range(3):
        n=2;E={x:[(i,R.randrange(n),F(1<<R.randrange(2)),(R.randrange(2),))for i in range(n)]for x in range(16)}
        src.append(Source(Weighted(E,n,[0]),tuple(F(i==0)for i in range(n)),(F(1),)*n,len(raw)-j*17))
    out={}
    for name,cap in [('adaptive',None),('direct',0)]:
        st=time.perf_counter();A=Bindings(raw,src,max_tensor_cells=cap,query_budget=4);P=A.program(eq=[(0,1),(1,2)])
        y=P.mass();prep=time.perf_counter()-st;st=time.perf_counter()
        Z=[P.next(0,r)for r in [b'',raw[10:13],raw[20:22]]];qtime=time.perf_counter()-st
        if name=='adaptive':ref=(y,Z)
        else:assert ref==(y,Z)
        out[name]={'prep':prep,'query':qtime,'stats':A.stats,'plans':list(A.plans.values()),'distinct_literals':sum(A.paths[1:]),'num_bits':y[0].numerator.bit_length(),'den_bits':y[0].denominator.bit_length()}
    return out

if __name__=='__main__':
    import json
    print(json.dumps({'tests':selftest(),'deterministic':detbench()},sort_keys=True))
