"""QCG1 context-dependent proper query literal/COPY gate.
Frozen QCT1 topology and counts; source-conditioned raw segmentation.
Source query only, no answer/graph/semantic parsing.
"""
from collections import Counter
from fractions import Fraction as F
from math import gcd,log,log1p,exp,isfinite
from raw_query_copy import Frame,put,get
from raw_query_context import decode
from raw_query_context_copy import Model as Global

OFF=(1,0)
def tickets(row):
    a,b=row
    if type(a)is not int or type(b)is not int or a<=0 or b<0:raise ValueError('positive literal/nonnegative copy tickets')
    g=gcd(a,b);return a//g,b//g
def gatewire(r):return put(r[0])+put(r[1])
def rate(r):return r[1]/sum(r)

class Index:
    """Canonical QCT preorder row IDs, same raw routing as QCT1.
    Frozen tree itself is the source of the hierarchy."""
    def __init__(self,base):
        self.base=bytes(base);self.root=decode(self.base);self.rows=[];self.parents=[];self.children=[];self.at={};self.depth=[]
        def walk(T,parent,dep):
            i=len(self.rows);self.rows.append(T[0]);self.parents.append(parent);self.children.append({});self.at[id(T)]=i;self.depth.append(dep)
            for c,U in sorted(T[1].items()):self.children[i][c]=walk(U,i,dep+1)
            return i
        assert walk(self.root,-1,0)==0
        self.n=len(self.rows);self.den=tuple(sum(c.values())+257 for c in self.rows);self.stop=tuple(c.get(256,0)+1 for c in self.rows)
    def route(self,w):
        i=0
        for c in reversed(w):
            if c not in self.children[i]:break
            i=self.children[i][c]
        return i
    def tape(self,w):
        return tuple(self.route(w[:i]) for i in range(len(w)+1))

def dense(ref,n):
    b=(n-1).bit_length();z=sum(a<<(b*j) for j,a in enumerate(ref))
    return b'\0'+z.to_bytes((len(ref)*b+7)//8,'little')
def sparse(ref,parents,tree):
    n=len(ref)
    if tree:
        r=ref[0];d=tuple((i,a) for i,a in enumerate(ref) if i and ref[parents[i]]!=a)
        return b'\2'+put(r)+put(len(d))+b''.join(put(i)+put(a) for i,a in d)
    counts=Counter(ref);total=sum(len(put(i))+len(put(a)) for i,a in enumerate(ref));omit=Counter()
    for i,a in enumerate(ref):omit[a]+=len(put(i))+len(put(a))
    # Choose shortest actual default by exact byte count, canonical
    # tie by its encoded ID (first differing bytes after tag).
    r=min(counts,key=lambda a:(len(put(a))+len(put(n-counts[a]))+total-omit[a],put(a)))
    d=tuple((i,a) for i,a in enumerate(ref) if a!=r)
    return b'\1'+put(r)+put(len(d))+b''.join(put(i)+put(a) for i,a in d)

class Model:
    def __init__(self,I,K,rows):
        self.I=I;self.base=I.base
        if type(K)is not int or K<0:raise ValueError('finite interval maximum')
        self.rows=tuple(map(tickets,rows))
        if len(self.rows)!=I.n:raise ValueError('QCT row gate count')
        self.K=K if any(b for a,b in self.rows) else 0
    @classmethod
    def global_model(cls,I,K,row):return cls(I,K,(tickets(row),)*I.n)
    def change(self,*,K=None,rows=None):
        return Model(self.I,self.K if K is None else K,self.rows if rows is None else rows)
    def pack(self):
        P=tuple(sorted(set(self.rows),key=lambda a:(gatewire(a),a)))
        if len(P)==1:
            a,b=P[0];return Global(self.base,self.K,a,b).pack()
        at={a:i for i,a in enumerate(P)};ids=tuple(at[a] for a in self.rows)
        maps=(dense(ids,len(P)),sparse(ids,self.I.parents,False),sparse(ids,self.I.parents,True))
        return b'QCG1'+put(len(self.base))+self.base+put(self.K)+put(len(P))+b''.join(map(gatewire,P))+min(maps,key=lambda w:(len(w),w))
    @classmethod
    def read(cls,w):
        w=bytes(w)
        if w[:4] in (b'QCT1',b'QCC1'):
            z=Global.read(w);I=Index(z.base);X=cls.global_model(I,z.K,(z.a,z.b))
        elif w[:4]==b'QCG1':
            n,p=get(w,4);base=w[p:p+n];p+=n
            if len(base)!=n:raise ValueError('truncated base')
            I=Index(base);K,p=get(w,p);m,p=get(w,p)
            if m<2:raise ValueError('nonshared gate code')
            P=[]
            for _ in range(m):
                a,p=get(w,p);b,p=get(w,p);P.append(tickets((a,b)))
            if p>=len(w):raise ValueError('gate map')
            tag=w[p];p+=1
            if tag==0:
                b=(m-1).bit_length();n=(I.n*b+7)//8
                if len(w)-p!=n:raise ValueError('dense map size')
                z=int.from_bytes(w[p:p+n],'little');p+=n
                if z>>(I.n*b):raise ValueError('dense map padding')
                ids=tuple((z>>(i*b))&((1<<b)-1) for i in range(I.n))
            elif tag in (1,2):
                r,p=get(w,p);n,p=get(w,p);old=-1;d={}
                for _ in range(n):
                    i,p=get(w,p);a,p=get(w,p)
                    if not old<i<I.n or tag==2 and i==0:raise ValueError('ordered gate override')
                    d[i]=a;old=i
                if tag==1:ids=tuple(d.get(i,r) for i in range(I.n))
                else:
                    ids=[r]
                    for i in range(1,I.n):ids.append(d.get(i,ids[I.parents[i]]))
                ids=tuple(ids)
            else:raise ValueError('gate map tag')
            if p!=len(w) or any(not 0<=a<m for a in ids):raise ValueError('bad gate references')
            X=cls(I,K,tuple(P[a] for a in ids))
        else:raise ValueError('QCT/QCC/QCG wire')
        if X.pack()!=w:raise ValueError('noncanonical gate checkpoint')
        return X

def reduce(n,d):
    g=gcd(n,d);return n//g,d//g

NEG=float('-inf')
def lsum(a,b):
    if a<b:a,b=b,a
    if b==NEG:return a
    return a+log1p(exp(b-a))
def logs(xs):
    z=NEG
    for a in xs:z=lsum(z,a)
    return z
def ll(a):return log(a) if a>0 else NEG

class GateFrame:
    def __init__(self,I,x,q,prepared=None):
        self.I=I;self.q=bytes(q);self.L=len(q)
        self.f=Frame(bytes(x),self.q) if prepared is None else prepared.f
        if self.f.x!=bytes(x) or self.f.q!=self.q:raise ValueError('frozen frame mismatch')
        self.ids=I.tape(self.q)
        self.rows=tuple((I.den[u],I.stop[u],I.rows[u].get(q[i],0)+1 if i<self.L else 0) for i,u in enumerate(self.ids))
        if prepared is not None and tuple(prepared.rows)!=self.rows:raise ValueError('frozen row replay mismatch')
        self.out=[[] for _ in range(self.L)]
        neglog=[0.]
        self.base_num=[1];self.base_den=[1]
        for d,s,l in self.rows[:-1]:
            neglog.append(neglog[-1]+log(d)-log(l));self.base_num.append(self.base_num[-1]*l);self.base_den.append(self.base_den[-1]*d)
        for j,edges in enumerate(self.f.hits):
            for k,n in edges:
                i=j-k;d,s,l=self.rows[i]
                # COPY edge ratio against literal product, FP ranking only.
                self.out[i].append((j,k,n,log(n)+log(d-s)-log(d)+neglog[j]-neglog[i]))
        d,s,l=self.rows[-1];self.base=reduce(self.base_num[-1]*s,self.base_den[-1]*d)
    def check(self,M):
        if M.base!=self.I.base:raise ValueError('different frozen QCT')
    def plan(self,M,relax=frozenset()):
        self.check(M);N=self.f.count_intervals(M.K);P=[1];rows=[]
        for i,(d,s,l) in enumerate(self.rows[:-1]):
            a,b=M.rows[self.ids[i]]
            if N and self.ids[i] in relax:D=d*N;x=l*N;y=d-s;z=True
            elif N and b:D=d*(a+b)*N;x=a*l*N;y=b*(d-s);z=False
            else:D=d;x=l;y=0;z=False
            P.append(P[-1]*D);rows.append((x,y,z))
        return P,rows
    def forward(self,M):
        P,R=self.plan(M);A=[0]*(self.L+1);A[0]=1
        for i,(x,y,z) in enumerate(R):
            A[i+1]+=A[i]*x
            if y:
                for j,k,n,_ in self.out[i]:
                    if not M.K or k<=M.K:A[j]+=A[i]*y*n*(P[j]//P[i+1])
        return A,P
    def exact(self,M):
        self.check(M)
        if not self.f.N or not any(M.rows[u][1] for u in self.ids[:-1]):return self.base
        A,P=self.forward(M);d,s,_=self.rows[-1];return reduce(A[-1]*s,P[-1]*d)
    def upper(self,M,relax):
        """Allow each observed prefix position of selected QCT IDs
        to independently choose gate 0 or 1, optimistically with target.
        Backward max is a safe upper on every tied joint gate edit
        (same K and same frozen outside gate rows). No candidate law."""
        P,R=self.plan(M,frozenset(relax));B=[0]*(self.L+1);B[-1]=1
        for i in range(self.L-1,-1,-1):
            x,y,z=R[i];a=x*B[i+1]
            b=sum(y*n*B[j]*(P[j]//P[i+1]) for j,k,n,_ in self.out[i] if not M.K or k<=M.K) if y else 0
            B[i]=max(a,b) if z else a+b
        d,s,_=self.rows[-1];return reduce(B[0]*s,P[-1]*d)
    def profile(self,M):
        """Stable log relative likelihood, expected counts and
        exact one-position affine sensitivity *formula*, evaluated in
        FP solely for proposals. Skipped paths leave that gate unused."""
        self.check(M);N=self.f.count_intervals(M.K)
        if not N:return 0.,(),{}
        r=tuple(rate(M.rows[u]) for u in self.ids[:-1]);ln=log(N)
        A=[NEG]*(self.L+1);A[0]=0.;Edges=[]
        for i,g in enumerate(r):
            E=tuple((j,c-ln) for j,k,n,c in self.out[i] if not M.K or k<=M.K);Edges.append(E)
            A[i+1]=lsum(A[i+1],A[i]+log1p(-g))
            if g:
                b=log(g)
                for j,c in E:A[j]=lsum(A[j],A[i]+b+c)
        B=[NEG]*(self.L+1);B[-1]=0.
        for i in range(self.L-1,-1,-1):
            g=r[i];B[i]=A0=log1p(-g)+B[i+1]
            if g:B[i]=lsum(A0,log(g)+logs(c+B[j] for j,c in Edges[i]))
        Z=A[-1]
        if not isfinite(Z) or not isfinite(B[0]):raise ArithmeticError('FP proposal range')
        S=[];C={}
        for i,g in enumerate(r):
            a=A[i]+B[i+1]-Z;c=A[i]+logs(w+B[j] for j,w in Edges[i])-Z
            aa=log1p(-g)+a;bb=ll(g)+c
            # P(use position) <=1 in exact law. Clamp only float
            # proposal cancellation; every accepted law exact below.
            use=min(0.,lsum(aa,bb));skip=ll(-__import__('math').expm1(use))
            S.append((self.ids[i],a,c,skip))
            x,y=C.get(self.ids[i],(0.,0.));C[self.ids[i]]=(x+exp(min(0.,aa)),y+(exp(min(0.,bb)) if bb!=NEG else 0.))
        return Z/log(2),tuple(S),C
    def next_law(self,M):
        """Exact conditional STOP/next-byte law for the raw prefix
        self.q, including latent copy intervals still emitting.
        Each source interval counted with its own multiplicity."""
        self.check(M);A,P=self.forward(M);N=self.f.count_intervals(M.K);t=self.L
        at=F(A[-1],P[-1]);u=self.ids[-1];d,s,_=self.rows[-1];a,b=M.rows[u]
        stop=at*F(s,d);Q=[at*(F(a,a+b) if N else 1)*F(self.I.rows[u].get(y,0)+1,d) for y in range(256)]
        if N:
            x=self.f.x;L=min(self.f.N,M.K or self.f.N)
            for i in range(max(0,t-L+1),t+1):
                a,b=M.rows[self.ids[i]]
                if not b:continue
                d,s,_=self.rows[i];k=t-i;w=self.q[i:t]
                v=F(A[i],P[i])*F(b,a+b)*F(d-s,d*N)
                if not v:continue
                # Starts with len>k: the next byte exists. For k=0
                # every source position is a matching empty prefix.
                j=x.find(w)
                while 0<=j<len(x):
                    m=min(L,len(x)-j)-k
                    if m>0:Q[x[j+k]]+=v*m
                    j=x.find(w,j+1)
        mass=stop+sum(Q,F(0))
        if mass<=0:raise ArithmeticError('positive literal support')
        return mass,tuple(y/mass for y in Q)+(stop/mass,)
