"""General ordered finite-state variable-span attention via unique midpoint split.
Deterministic weighted map specialization (no matrix multiply); stochastic expectation-semiring positive path score.
Exact raw relation masses and matched moments; no corpus.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from time import perf_counter
from math import prod
import random,json,bisect
from pretrain_architecture_span_compiler_20261231 import Archive
from pretrain_architecture_relational_interval_20261231 import IntervalRelation
from pretrain_architecture_dyadic_span_20261231 import raw_batch,pow2,exactint
def plus(a,b):return tuple(x+y for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def split_levels(n):
    # Ordered raw boundary endpoints 0..n inclusive.
    R=[(0,n+1)];out=[]
    while R:
        L=[];next=[]
        for a,b in R:
            if b-a<2:continue
            m=(a+b)//2;L.append((a,m,b));next.extend(((a,m),(m,b)))
        if L:out.append(L)
        R=next
    return out
class DetMachine:
    def __init__(self,T,C):
        self.T=T;self.C=C;self.n=len(next(iter(T.values())));self.d=len(next(iter(C.values()))[0])
        assert all(len(x)==self.n and all(0<=v<self.n for v in x)for x in T.values())
        assert all(len(x)==self.n and all(len(v)==self.d and all(k>=0 for k in v)for v in x)for x in C.values())
    def identity(self):return tuple(range(self.n)),tuple((0,)*self.d for _ in range(self.n))
    def at(self,x):return tuple(self.T[x]),tuple(tuple(a)for a in self.C[x])
    @staticmethod
    def combine(A,B):
        a,x=A;b,y=B;return tuple(b[k]for k in a),tuple(plus(x[i],y[k])for i,k in enumerate(a))
    def run(self,raw,p,c,r):
        z=(0,)*self.d
        for x in raw[p:c]:z=plus(z,self.C[x][r]);r=self.T[x][r]
        return r,z
class Segment:
    def __init__(self,raw,M):
        self.M=M;n=len(raw);P=1<<(n-1).bit_length();self.P=P;A=[M.identity()for _ in range(2*P)]
        for p,x in enumerate(raw):A[P+p]=M.at(x)
        for p in range(P-1,0,-1):A[p]=M.combine(A[p*2],A[p*2+1])
        self.A=A
    def run(self,raw,p,c,r):
        P=self.P;L=p+P;H=c+P;A=[];B=[]
        while L<H:
            if L&1:A.append(L);L+=1
            if H&1:H-=1;B.append(H)
            L//=2;H//=2
        score=(0,)*self.M.d
        for i in A+B[::-1]:
            m,s=self.A[i];score=plus(score,s[r]);r=m[r]
        return r,score
class DetSplit:
    def __init__(self,raw,M):
        st=perf_counter();self.n=len(raw);self.M=M;self.levels=[];self.coords=0
        for G in split_levels(len(raw)):
            L={};R={};bounds={}
            for a,m,b in G:
                z=M.identity()
                for p in range(m-1,a-1,-1):
                    z=M.combine(M.at(raw[p]),z);L[p]=z;bounds[p]=(m,b-1);self.coords+=M.n
                z=M.identity()
                for c in range(m,b):
                    if c>m:z=M.combine(z,M.at(raw[c-1]))
                    R[c]=z;self.coords+=M.n
            self.levels.append((L,R,bounds))
        self.prep=perf_counter()-st
    def effects(self,p,c,r):
        seen=0;out=None
        for L,R,B in self.levels:
            if p in B and B[p][0]<=c<=B[p][1]:
                m,s=L[p];n,t=R[c];q=m[r];out=n[q],plus(s[r],t[q]);seen+=1
        assert seen==1;return out
    def factorize(self,initial,coeff,terminal,gamma,mom):
        for L,R,B in self.levels:
            U=defaultdict(dict);LC=defaultdict(dict)
            for p,(m,s)in L.items():
                if p<1:continue
                j=m[initial];z=s[initial];U[j][p]=pow2(dot(coeff,z)-gamma*p);LC[j][p]=z
            V={j:{}for j in U};RC={j:{}for j in U}
            for c,(m,s)in R.items():
                for j in U:
                    z=s[j];V[j][c]=pow2(dot(coeff,z)+gamma*c+terminal[m[j]]);RC[j][c]=z
            mass=[];moment={i:[]for i in mom}
            for j,z in U.items():
                y=V[j];l=LC[j];r=RC[j];u=lambda p,z=z:z.get(p,0);v=lambda c,y=y:y.get(c,0);mass.append((u,v))
                for k in mom:
                    f=lambda p,z=z,l=l,k=k:z[p]*l[p][k] if p in z else 0
                    g=lambda c,y=y,r=r,k=k:y[c]*r[c][k] if c in y else 0
                    moment[k].extend(((f,v),(u,g)))
            if mass:yield B,mass,moment
def combine_components(I,A,B,C,bounds,components,req,mom):
    D=[F(0)]*len(req);N=D.copy();M={i:D.copy()for i in mom};cost=Counter();n=len(I.h);st=perf_counter()
    for b,fs,ms in components:
        def lim(p,b=b):
            if p not in b:return n+1,n
            l,h=bounds(p);a,z=b[p];return max(l,a),min(h,z)
        A0=IntervalRelation(I,A,B,C,fs,lim);dd,nn,z=raw_batch(A0,req);cost.update(z);cost['components']+=1;cost['factors']+=len(fs)
        for i in range(len(req)):D[i]+=dd[i];N[i]+=nn[i]
        for j,F0 in ms.items():
            if not F0:continue
            A1=IntervalRelation(I,A,B,C,F0,lim);_,m,z=raw_batch(A1,req);cost.update(z);cost['moment_factors']+=len(F0)
            for i in range(len(req)):M[j][i]+=m[i]
    assert all(0<=n<=d for n,d in zip(N,D))
    return D,N,M,dict(**cost,query_s=perf_counter()-st)
def raw_pair_enum(I,A,B,C,bounds,req,mom,score):
    n=len(I.h);cc=sorted(pos for pos in __import__('itertools').takewhile(lambda x:x<=n,starts_local(I.h,C)));raw=I.h;G=defaultdict(list);work=0;span_bytes=0;st=perf_counter()
    for i,(x,r,t,co)in enumerate(req):G[x,t].append((i,r,co))
    D=[F(0)]*len(req);N=D.copy();M={j:D.copy()for j in mom}
    for (x,t),Q in G.items():
        k=I.walk(A+x+B);U=t-len(C);d=F(0)
        for z,a,b in I.windows(k,1,U-1):
            for p in I.A[z][a:b]:
                l,h=bounds(p);lo=max(l,p+1);hi=min(h,U)
                for c in cc[bisect.bisect_left(cc,lo):bisect.bisect_right(cc,hi)]:
                    w,m=score(p,c);d+=w;work+=1;span_bytes+=c-p
                    for i,r,co in Q:
                        match=c-p==len(r)and raw[p:c]==r if co else c-p>=len(r)and raw[p:p+len(r)]==r
                        if match:
                            N[i]+=w
                            for j in mom:M[j][i]+=m[j]
        for i,r,co in Q:D[i]=d
    return D,N,M,dict(actual_pairs=work,actual_span_bytes=span_bytes,query_s=perf_counter()-st)
def starts_local(raw,v):
    p=raw.find(v)
    while p>=0:yield p;p=raw.find(v,p+1)
class DetRelation:
    def __init__(self,I,A,B,C,bounds,M):
        self.I=I;self.A=A;self.B=B;self.C=C;self.bounds=bounds;self.M=M
    def endpoint(self,req,initial,coeff,terminal,gamma,mom):
        st=perf_counter();S=DetSplit(self.I.h,self.M);p=S.prep
        o=combine_components(self.I,self.A,self.B,self.C,self.bounds,S.factorize(initial,coeff,terminal,gamma,mom),req,mom);o[-1].update(mode='split_endpoint',summary_prep_s=p,total_s=perf_counter()-st,summary_map_coordinates=S.coords);return o
    def direct(self,req,initial,coeff,terminal,gamma,mom,mode):
        st=perf_counter();M=self.M;R=M if mode=='raw' else Segment(self.I.h,M);prep=perf_counter()-st
        def score(p,c):
            f,z=R.run(self.I.h,p,c,initial);w=pow2(dot(coeff,z)+terminal[f]+gamma*(c-p));return w,{i:w*z[i]for i in mom}
        a=raw_pair_enum(self.I,self.A,self.B,self.C,self.bounds,req,mom,score);a[-1].update(mode=mode,summary_prep_s=prep,total_s=perf_counter()-st);return a
    def select(self,req,initial,coeff,terminal,gamma,mom):
        st=perf_counter();n=len(self.I.h);G=sorted(set((x,b'',t,False)for x,r,t,c in req))
        # Actual pair and length-sum shape, using interval compiler before choosing representation.
        def count(u,v):
            A=IntervalRelation(self.I,self.A,self.B,self.C,[(u,v)],self.bounds);return raw_batch(A,G)[0]
        D=count(lambda p:1,lambda c:1);L=count(lambda p:1,lambda c:c);K=count(lambda p:p,lambda c:1);p=int(sum(D));s=int(sum(L)-sum(K))
        q=len(req);m=self.M.n;d=self.M.d;l=n.bit_length()
        a=s*(d+1);b=m*n*(d+1)+p*2*l*(d+1);c=m*n*l*(d+1)+m*l*(n+q*l*l)*(1+2*len(mom))
        mode=min((a,'raw'),(b,'segment'),(c,'split_endpoint'))[1];shape=perf_counter()-st
        if mode=='split_endpoint':z=self.endpoint(req,initial,coeff,terminal,gamma,mom)
        else:z=self.direct(req,initial,coeff,terminal,gamma,mom,mode)
        z[-1].update(actual_eligible_pairs=p,actual_eligible_span_bytes=s,shape_prep_s=shape,work_proxy=[a,b,c]);return z
def matmul(A,B):
    return tuple(tuple(sum((a*b for a,b in zip(row,col)),F(0))for col in zip(*B))for row in A)
def matadd(A,B):return tuple(tuple(a+b for a,b in zip(r,s))for r,s in zip(A,B))
def semiring(A,B):
    M,N=A;P,Q=B;return matmul(M,P),tuple(matadd(matmul(x,P),matmul(M,y))for x,y in zip(N,Q))
def matvec(A,v):return tuple(sum((a*b for a,b in zip(row,v)),F(0))for row in A)
def rowmat(v,A):return tuple(sum((a*b for a,b in zip(v,col)),F(0))for col in zip(*A))
class Stoch:
    def __init__(self,arcs,n,coeff):
        # arcs x→list (source,target,base rational positive,integer nonnegative feature tuple). Unnormalized score.
        self.arcs=arcs;self.n=n;self.coeff=coeff;self.f=len(coeff);self.M={}
        for x,ls in arcs.items():
            Z=[[F(0)]*n for _ in range(n)];N=[[[F(0)]*n for _ in range(n)]for _ in coeff]
            for i,j,a,e in ls:
                assert a>=0 and all(k>=0 for k in e)
                w=F(a)*pow2(dot(coeff,e));Z[i][j]+=w
                for k,v in enumerate(e):N[k][i][j]+=w*v
            self.M[x]=(tuple(map(tuple,Z)),tuple(tuple(map(tuple,v))for v in N))
    def identity(self):
        I=tuple(tuple(F(i==j)for j in range(self.n))for i in range(self.n));Z=tuple((F(0),)*self.n for _ in I);return I,(Z,)*self.f
    def factorize(self,raw,left,right,mom):
        n=len(raw);v=list(map(F,left));u=list(map(F,right))
        for G in split_levels(n):
            L={};LC={};R={};RC={};bounds={}
            for a,m,b in G:
                z=self.identity()
                for p in range(m-1,a-1,-1):
                    z=semiring(self.M[raw[p]],z)
                    if p<1:continue
                    L[p]=rowmat(v,z[0]);LC[p]=tuple(rowmat(v,x)for x in z[1]);bounds[p]=(m,b-1)
                z=self.identity()
                for c in range(m,b):
                    if c>m:z=semiring(z,self.M[raw[c-1]])
                    R[c]=matvec(z[0],u);RC[c]=tuple(matvec(x,u)for x in z[1])
            fs=[];ms={j:[]for j in mom}
            for i in range(self.n):
                l=lambda p,L=L,i=i:L[p][i]if p in L else 0;r=lambda c,R=R,i=i:R[c][i]if c in R else 0;fs.append((l,r))
                for k in mom:
                    a=lambda p,X=LC,k=k,i=i:X[p][k][i]if p in X else 0;b=lambda c,X=RC,k=k,i=i:X[c][k][i]if c in X else 0
                    ms[k].extend(((a,r),(l,b)))
            yield bounds,fs,ms
    def brute_span(self,raw,p,c,left,right):
        # Independent sparse dynamic explicit weighted path moment scan (not split factorization).
        A=[(F(x),(F(0),)*self.f)for x in left]
        for x in raw[p:c]:
            N=[(F(0),(F(0),)*self.f)for _ in A]
            for i,j,b,feat in self.arcs[x]:
                w=F(b)*pow2(dot(self.coeff,feat));a,m=A[i];d,z=N[j];N[j]=(d+w*a,tuple(v+w*(u+a*k)for v,u,k in zip(z,m,feat)))
            A=N
        D=sum((w*v for (w,m),v in zip(A,right)),F(0));T=[sum((m[i]*v for (_,m),v in zip(A,right)),F(0))for i in range(self.f)]
        return D,T
def tests():
    s=perf_counter();rg=random.Random(3);cnt=0;controls=Counter();T={x:[rg.randrange(3)for _ in range(3)]for x in (97,98,99,124,33)};C={x:[tuple(rg.randrange(3)for _ in range(2))for i in range(3)]for x in T};T[33]=[0,0,0]
    M=DetMachine(T,C);coeff=(1,-1);term=(2,0,-1)
    for raw in (b'a|aba!a|bca!a|c!',b'aaabaaab',b'abcabcacbb',b'abc!abc!abc'):
        I=Archive(raw,0);S=DetSplit(raw,M);Seg=Segment(raw,M)
        for p in range(len(raw)):
            for c in range(p+1,len(raw)+1):
                for r in range(M.n):
                    z=M.run(raw,p,c,r);assert z==S.effects(p,c,r)==Seg.run(raw,p,c,r);controls['span_maps']+=1
        B=b'|'if b'|'in raw else b'a';C0=b'!'if b'!'in raw else b'b';A=DetRelation(I,b'',B,C0,lambda p:(p+1,len(raw)-1),M);keys=[b'a',b'ab',b'unknown'];Q=[(k,r,t,c)for k in keys for r in (b'',b'a',b'ab',b'c')for t in range(2,len(raw)+1,2)for c in (False,True)]
        for initial in range(M.n):
            a=A.direct(Q,initial,coeff,term,-1,(0,1),'raw');b=A.endpoint(Q,initial,coeff,term,-1,(0,1));assert a[:3]==b[:3];controls['raw_mass_moments']+=len(Q)*4
    raw=b'a|ab!a|ba!a|aa!';I=Archive(raw,0);arcs={}
    for x in sorted(set(raw)):
        arcs[x]=[(i,j,F(1+(i+j+x)%3,4),(int(i==j),int(x==97)))for i in range(2)for j in range(2)]
    M=Stoch(arcs,2,(1,-1));req=[(x,r,t,c)for x in (b'a',b'unknown')for r in (b'',b'a',b'ba',b'aa')for t in range(2,len(raw)+1,2)for c in (False,True)];left=[F(1,2)]*2;right=[F(1),F(1,2)];B=lambda p:(p+1,len(raw)-1)
    a=raw_pair_enum(I,b'',b'|',b'!',B,req,(0,1),lambda p,c:(lambda z:(z[0],dict(enumerate(z[1]))))(M.brute_span(raw,p,c,left,right)));z=combine_components(I,b'',b'|',b'!',B,M.factorize(raw,left,right,(0,1)),req,(0,1));assert a[:3]==z[:3];controls['stochastic_moment_controls']+=len(req)*4
    return dict(**controls,wall_s=perf_counter()-s)
def bench():
    raw=b'aaab'*64;I=Archive(raw,0);T={97:[1,2,0],98:[0,0,0]};C={97:[(1,),(0,),(2,)],98:[(0,),(1,),(1,)]};M=DetMachine(T,C);A=DetRelation(I,b'',b'a',b'b',lambda p:(p+1,len(raw)-1),M);Q=[]
    for t in range(16,len(raw)+1,8):Q.extend(((b'a',b'a',t,False),(b'a',b'aa',t,True)))
    z=A.select(Q,0,(1,),(0,-1,1),0,(0,));y=A.direct(Q,0,(1,),(0,-1,1),0,(0,),'segment');assert z[:3]==y[:3]
    rare=A.select([(b'unknown',b'a',len(raw),False)],0,(1,),(0,-1,1),0,())
    return dict(selected=z[-1],segment_reference=y[-1],rare=rare[-1],scope='synthetic ordered span compiler exact timing, no language quality')
if __name__=='__main__':print(json.dumps(dict(tests=tests(),bench=bench()),sort_keys=True))
