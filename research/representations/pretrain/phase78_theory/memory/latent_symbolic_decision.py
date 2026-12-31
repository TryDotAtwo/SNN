"""Canonical ordered finite decision functions of globally tied
discrete parameter choices. Exact nonnegative rational terminals,
shared apply cache; no full assignment enumeration required.
"""
from fractions import Fraction as F
from collections import Counter
from math import prod
from stack_condition_core import uv,pq,frac,Refused
from latent_capture_factor import cap
class Arena:
    def __init__(self,domains,max_nodes=None,max_apply=None,max_hist_entries=None):
        self.D=tuple(domains);self.n=len(self.D)
        if any(type(x)!=int or x<1 for x in self.D):raise ValueError("parameter choice domain")
        self.ncap=cap(max_nodes);self.acap=cap(max_apply);self.hcap=cap(max_hist_entries)
        self.N=[];self.I={};self.cache={};self.H={};self.care_cache={};self.apply_records=self.apply_hits=self.hist_entries=self.hist_lane_ops=self.care_records=self.care_hits=0
        self.zero=self.const(0);self.one=self.const(1)
        self.suffix=[1]*(self.n+1)
        for j in range(self.n-1,-1,-1):self.suffix[j]=self.D[j]*self.suffix[j+1]
    def intern(self,k):
        if k not in self.I:
            if self.ncap is not None and len(self.N)>=self.ncap:raise Refused("decision node cap")
            self.I[k]=len(self.N);self.N.append(k)
        return self.I[k]
    def const(self,x):
        x=frac(x)
        if x<0:raise ValueError("nonnegative decision value")
        return self.intern((self.n,x))
    def head(self,i):return self.N[i][0]
    def node(self,g,children):
        C=tuple(children)
        if type(g)!=int or not 0<=g<self.n or len(C)!=self.D[g]or any(type(i)!=int or not 0<=i<len(self.N)or self.head(i)<=g for i in C):raise ValueError("ordered decision node")
        if all(i==C[0]for i in C):return C[0]
        return self.intern((g,C))
    def leaf(self,g,values):return self.node(g,tuple(self.const(v)for v in values))
    def key(self,op,a,b):return(op,min(a,b),max(a,b))if op in('+','*','=')else(op,a,b)
    def simplify(self,k):
        op,a,b=k
        if op=='+':
            if a==self.zero:return b
            if b==self.zero:return a
        elif op=='*':
            if a==self.zero or b==self.zero:return self.zero
            if a==self.one:return b
            if b==self.one:return a
        elif op=='/':
            if a==self.zero:return self.zero # convention0/0=0 (absent event)
            if b==self.one:return a
        elif op=='=':
            if a==b:return self.one
        else:raise ValueError("decision op")
        x,y=self.N[a],self.N[b]
        if x[0]==y[0]==self.n:
            p,q=x[1],y[1]
            if op=='+':v=p+q
            elif op=='*':v=p*q
            elif op=='=':v=F(p==q)
            elif q:v=p/q
            else:raise ValueError("positive divided by absent event")
            return self.const(v)
        return None
    def apply(self,op,a,b):
        """Iterative ordered decision apply. Every terminal operation
        exact; division allows 0/0→0 ONLY, not positive/0."""
        root=self.key(op,a,b)
        S=[(root,None)]
        while S:
            k,C=S.pop()
            if k in self.cache:self.apply_hits+=1;continue
            if self.acap is not None and self.apply_records+self.care_records>=self.acap:raise Refused("decision apply cap")
            if C is None:
                z=self.simplify(k)
                if z is not None:self.cache[k]=z;self.apply_records+=1;continue
                t,a,b=k;g=min(self.head(a),self.head(b));u=self.N[a][1]if self.head(a)==g else(a,)*self.D[g];v=self.N[b][1]if self.head(b)==g else(b,)*self.D[g]
                C=tuple(self.key(t,i,j)for i,j in zip(u,v));S.append((k,(g,C)))
                S.extend((x,None)for x in reversed(tuple(dict.fromkeys(C)))if x not in self.cache)
            else:
                g,A=C
                self.cache[k]=self.node(g,tuple(self.cache[x]for x in A));self.apply_records+=1
        return self.cache[root]
    def add(self,a,b):return self.apply('+',a,b)
    def mul(self,a,b):return self.apply('*',a,b)
    def div(self,a,b):return self.apply('/',a,b)
    def eq(self,a,b):return self.apply('=',a,b)
    def sum(self,V):
        z=self.zero
        for v in V:z=self.add(z,v)
        return z
    def eval(self,i,d,cache=None):
        if len(d)!=self.n or any(type(x)!=int or not 0<=x<n for x,n in zip(d,self.D)):raise ValueError("complete parameter assignment")
        C={}if cache is None else cache;path=[]
        while i not in C and self.head(i)<self.n:
            path.append(i);g,T=self.N[i];i=T[d[g]]
        p=C.get(i,self.N[i][1]if self.head(i)==self.n else None)
        if p is None:raise RuntimeError("eval cache")
        for j in path:C[j]=p
        C[i]=p;return p
    def witness(self,a,b):
        if a==b:return None
        d=[0]*self.n
        while self.head(a)<self.n or self.head(b)<self.n:
            g=min(self.head(a),self.head(b));u=self.N[a][1]if self.head(a)==g else(a,)*self.D[g];v=self.N[b][1]if self.head(b)==g else(b,)*self.D[g]
            j=next(i for i,(x,y)in enumerate(zip(u,v))if x!=y);d[g]=j;a,b=u[j],v[j]
        if self.N[a][1]==self.N[b][1]:raise RuntimeError("canonical decision equality")
        return tuple(d)
    def histogram(self,root):
        """Terminal rational value multiplicity over every complete
        assignment, including skipped domains. No path duplication
        of shared variables. Cache each intrinsic suffix histogram."""
        todo=[(root,False)]
        while todo:
            i,ready=todo.pop()
            if i in self.H:continue
            g,V=self.N[i]
            if g==self.n:D={V:1}
            elif not ready:
                todo.append((i,True));todo.extend((j,False)for j in reversed(tuple(dict.fromkeys(V)))if j not in self.H);continue
            else:
                D=Counter()
                for j,k in Counter(V).items():
                    z=self.suffix[g+1]//self.suffix[self.head(j)]
                    for p,c in self.H[j].items():
                        self.hist_lane_ops+=1;D[p]+=k*z*c
                D=dict(D)
            if self.hcap is not None and self.hist_entries+len(D)>self.hcap:raise Refused("terminal histogram entry cap")
            self.H[i]=D;self.hist_entries+=len(D)
        z=self.suffix[0]//self.suffix[self.head(root)]
        return {p:z*c for p,c in self.H[root].items()}
    def care_fill(self,root,care):
        """Exact on Boolean care set, arbitrary NONNEGATIVE values
        elsewhere. Fill inactive child by existing active cofactor
        (no random choice). No claim globally minimum DD completion."""
        k0=(root,care);S=[(k0,None)]
        while S:
            k,C=S.pop()
            if k in self.care_cache:self.care_hits+=1;continue
            if self.acap is not None and self.apply_records+self.care_records>=self.acap:raise Refused("decision care/apply cap")
            f,c=k
            if c==self.zero:self.care_cache[k]=None;self.care_records+=1;continue
            if c==self.one:self.care_cache[k]=f;self.care_records+=1;continue
            if self.head(c)==self.n:raise ValueError("Boolean care indicator")
            if C is None:
                g=min(self.head(f),self.head(c));u=self.N[f][1]if self.head(f)==g else(f,)*self.D[g];v=self.N[c][1]if self.head(c)==g else(c,)*self.D[g]
                C=tuple(zip(u,v));S.append((k,(g,C)));S.extend((x,None)for x in reversed(tuple(dict.fromkeys(C)))if x not in self.care_cache)
            else:
                g,L=C;V=tuple(self.care_cache[x]for x in L);live=tuple(v for v in V if v is not None)
                self.care_cache[k]=None if not live else self.node(g,tuple(min(live)if v is None else v for v in V));self.care_records+=1
        x=self.care_cache[k0];return self.zero if x is None else x
    def reachable(self,roots):
        live={self.zero,self.one};Q=list(roots)
        while Q:
            i=Q.pop()
            if i in live:continue
            live.add(i);g,V=self.N[i]
            if g<self.n:Q.extend(V)
        return tuple(sorted(live))
    def arena_wire(self,roots):
        live=self.reachable(roots);at={i:j for j,i in enumerate(live)};w=bytearray(uv(len(self.D))+b''.join(map(uv,self.D))+uv(len(live)))
        for i in live:
            g,V=self.N[i]
            if g==self.n:w+=b'\0'+pq(V)
            else:w+=b'\1'+uv(g)+b''.join(uv(at[j])for j in V)
        return bytes(w),at,len(live)
    def report(self):return dict(arena_nodes=len(self.N),apply_records=self.apply_records,apply_cache_hits=self.apply_hits,hist_entries=self.hist_entries,hist_lane_ops=self.hist_lane_ops,care_records=self.care_records,care_cache_hits=self.care_hits,domain_assignments=self.suffix[0])
def lift_positive(C,A,primitive):
    """Lift an existing positive arithmetic circuit to exact finite
    decision functions (primitive key→decision root). Zero-support
    births retained; no differentiation through model choice."""
    V=[]
    for k in C.nodes:
        if k[0]=='c':z=A.const(k[1])
        elif k[0]=='v':z=primitive[k[1]]
        else:z=A.apply(k[0],V[k[1]],V[k[2]])
        V.append(z)
    return tuple(V)
