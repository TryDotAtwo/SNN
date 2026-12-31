"""Exact all-old-nonempty-span weighted native source at a fixed causal raw snapshot.
Stationary positive raw-symbol transducer shared by query initial/final vectors; all prefix and complete raw probabilities and moments.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from time import perf_counter
import json,random
from pretrain_architecture_transducer_span_20261231 import Stoch,DetMachine
from pretrain_architecture_dyadic_span_20261231 import pow2
class SAM:
    def __init__(self,raw):
        self.to=[{}];self.link=[-1];self.l=[0];self.pref=[0]
        def add(l,link,trans):self.to.append(trans);self.link.append(link);self.l.append(l);return len(self.to)-1
        for x in raw:
            p=self.pref[-1];s=add(self.l[p]+1,0,{})
            while p>=0 and x not in self.to[p]:self.to[p][x]=s;p=self.link[p]
            if p>=0:
                q=self.to[p][x]
                if self.l[p]+1==self.l[q]:self.link[s]=q
                else:
                    c=add(self.l[p]+1,self.link[q],self.to[q].copy())
                    while p>=0 and self.to[p].get(x)==q:self.to[p][x]=c;p=self.link[p]
                    self.link[s]=self.link[q]=c
            self.pref.append(s)
    def walk(self,r,s=0):
        for x in r:
            s=self.to[s].get(x,-1)
            if s<0:break
        return s
def matplus(A,B):return tuple(tuple(x+y for x,y in zip(a,b))for a,b in zip(A,B))
def matminus(A,B):return tuple(tuple(x-y for x,y in zip(a,b))for a,b in zip(A,B))
def ssplus(A,B):return matplus(A[0],B[0]),tuple(matplus(x,y)for x,y in zip(A[1],B[1]))
class Weighted:
    def __init__(self,arcs,states,coeff):
        self.n=states;self.k=len(coeff);self.E={}
        for x,ls in arcs.items():
            self.E[x]=[(i,j,F(w)*pow2(sum(a*b for a,b in zip(coeff,m))),tuple(m))for i,j,w,m in ls]
            assert all(w>=0 and len(m)==self.k and min(m,default=0)>=0 for i,j,w,m in self.E[x])
        self.ops=0
    def zero(self):
        Z=tuple((F(0),)*self.n for i in range(self.n));return Z,(Z,)*self.k
    def identity(self):
        Z=self.zero();return tuple(tuple(F(i==j)for j in range(self.n))for i in range(self.n)),Z[1]
    def _mult(self,A,E,left=True):
        # Multiply by one raw-symbol sparse weighted edge kernel; deterministic rows use gather+scale.
        M,N=A;n=self.n;k=self.k;B=[[F(0)]*n for _ in range(n)];Q=[[[F(0)]*n for _ in range(n)]for _ in range(k)]
        for i,j,w,f in E:
            if not w:continue
            for a in range(n):
                if left:s,t=i,a;v=M[j][a];g=[x[j][a]for x in N]
                else:s,t=a,j;v=M[a][i];g=[x[a][i]for x in N]
                B[s][t]+=w*v
                for b in range(k):Q[b][s][t]+=w*(g[b]+v*f[b])
                self.ops+=1
        return tuple(map(tuple,B)),tuple(tuple(map(tuple,u))for u in Q)
    def left(self,x,A):return self._mult(A,self.E[x],True)
    def right(self,A,x):return self._mult(A,self.E[x],False)
    def product(self,r):
        a=self.identity()
        for x in r:
            if x not in self.E:return self.zero()
            a=self.right(a,x)
        return a
def ssproduct(A,B):
    # Generic positive product using actual nonzero mass support (moment support is within it for tested nonnegative features).
    M,N=A;R,S=B;n=len(M);k=len(N);Z=[[F(0)]*n for _ in range(n)];Q=[[[F(0)]*n for _ in range(n)]for _ in N]
    for i in range(n):
        for j,a in enumerate(M[i]):
            if not a:continue
            for c,b in enumerate(R[j]):
                if not b:continue
                Z[i][c]+=a*b
                for f in range(k):Q[f][i][c]+=N[f][i][j]*b+a*S[f][j][c]
    return tuple(map(tuple,Z)),tuple(tuple(map(tuple,m))for m in Q)
def bilinear(A,v,u):
    x,m=A
    def f(T):return sum((a*b*T[i][j]for i,a in enumerate(v)for j,b in enumerate(u)),F(0))
    return f(x),tuple(f(y)for y in m)
class AllSpan:
    def __init__(self,raw,M,keep_start=False):
        st=perf_counter();self.raw=raw;self.M=M;self.I=SAM(raw);n=len(raw);A=[M.zero()for _ in self.I.to];count=[0]*len(A);t=M.identity();D=M.zero();ids=M.identity();self.starts=None if not keep_start else [None]*n;o=M.ops
        for e in range(n,-1,-1):
            if e:
                s=self.I.pref[e];A[s]=ssplus(A[s],t);count[s]+=1
            if e<n:
                z=(matminus(t[0],ids[0]),t[1]);D=ssplus(D,z)
                if keep_start:self.starts[e]=z
            if e:t=ssplus(ids,M.left(raw[e-1],t))
        for i in sorted(range(1,len(A)),key=self.I.l.__getitem__,reverse=True):
            x=self.I.link[i];A[x]=ssplus(A[x],A[i]);count[x]+=count[i]
        self.A=A;self.D=D;self.count=count;self.prep=perf_counter()-st;self.op_count=M.ops-o
    def weights(self,r,v,u,complete=False):
        if not r:return bilinear(self.M.zero()if complete else self.D,v,u)
        s=self.I.walk(r)
        if s<0:return bilinear(self.M.zero(),v,u)
        P=self.M.product(r)
        if complete:
            a,b=bilinear(P,v,u);return a*self.count[s],tuple(x*self.count[s]for x in b)
        return bilinear(ssproduct(P,self.A[s]),v,u)
    def law(self,r,v,u,complete=False):
        d,_=bilinear(self.D,v,u)
        if not d:return None
        n,T=self.weights(r,v,u,complete);return n/d,tuple(x/n for x in T)if n else None
    def next(self,r,v,u):
        s=self.I.walk(r);a=self.weights(r,v,u)[0]
        if s<0 or not a:return None
        P=self.M.product(r);stop=self.weights(r,v,u,True)[0];out={None:stop/a}
        for x,q in self.I.to[s].items():
            R=self.M.right(P,x);w=bilinear(ssproduct(R,self.A[q]),v,u)[0]
            if w:out[x]=w/a
        assert sum(out.values())==1
        return out
def brute(raw,M,r,v,u,co=False):
    tot=F(0);mom=[F(0)]*M.k
    for p in range(len(raw)):
        for c in range(p+1,len(raw)+1):
            Y=raw[p:c]
            if (Y==r if co else Y.startswith(r)):
                # Explicit independent internal-state path scan.
                s=[(F(x),(F(0),)*M.k)for x in v]
                for x in Y:
                    t=[(F(0),(F(0),)*M.k)for y in s]
                    for i,j,w,k in M.E[x]:
                        z,a=s[i];h,b=t[j];t[j]=(h+w*z,tuple(c+w*(d+e*z)for c,d,e in zip(b,a,k)))
                    s=t
                tot+=sum(w*b for (w,s0),b in zip(s,u))
                for i in range(M.k):mom[i]+=sum(s0[i]*b for (w,s0),b in zip(s,u))
    return tot,tuple(mom)
def checks():
    cnt=0;rg=random.Random(0)
    for raw in [b'ababa',b'aaaaaa',b'abcabcac',bytes([0,1,0,255,0,1])]:
        X=set(raw);M=Weighted({x:[(i,j,F(1+(i+j+x)%3,4),(int(i==j),int(x%2)))for i in range(2)for j in range(2)]for x in X},2,(1,-1));A=AllSpan(raw,M,True)
        rset={raw[p:c]for p in range(len(raw))for c in range(p+1,len(raw)+1)}|{b'',b'impossible'}
        for v,u in (([F(1,2),F(1,2)],[1,1]),([1,0],[F(1,3),1])):
            for r in rset:
                for c in (False,True):
                    z=A.weights(r,v,u,c);y=brute(raw,M,r,v,u,c);assert z==y;cnt+=1
                d=A.weights(r,v,u)[0];p=A.next(r,v,u)
                if d:
                    assert p is not None
                    assert p.get(None,0)==A.weights(r,v,u,True)[0]/d
                    for x in X:assert p.get(x,0)==A.weights(r+bytes([x]),v,u)[0]/d
                    cnt+=len(X)+1
    return cnt
def bench():
    raw=b'aaab'*256;n=len(raw);T={97:[1,2,0],98:[0,0,0]};C={97:[(1,),(0,),(2,)],98:[(0,),(1,),(1,)]};M=Weighted({x:[(i,j,F(1),C[x][i])for i,j in enumerate(T[x])]for x in T},3,(1,));A=AllSpan(raw,M,False);r=b'aaab';st=perf_counter();k=0
    for a in range(128):
        # Same archive/transducer and distinct nonnegative query boundaries, all supported raw-prefix next laws.
        for s in (b'',r,r*2):
            p=A.next(s,[1,0,0],[1,F(a+1,128),1]);assert p;k+=len(p)
    return dict(raw_bytes=n,all_span_pairs=n*(n+1)//2,SAM_states=len(A.I.to),shared_suffix_moment_scalar_row_ops=A.op_count,prefix_query_output_events=k,prep_s=A.prep,query_s=perf_counter()-st,scope='synthetic fixed snapshot/all query vectors with common M; no dynamic pretrain throughput')
if __name__=='__main__':print(json.dumps(dict(exact_controls=checks(),bench=bench()),sort_keys=True))
