"""History-adapted cone-positive signed class instrument, raw causal
base refinement, proper shared STOP/horizon. The rounded head is an
exact declared finite-state architecture when trained as such."""
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_signed_cone_deploy_20261231 as D
import pretrain_native_signed_grid_20261231 as G

def add(A,B):return tuple(C.add(a,b) for a,b in zip(A,B))
def zero(d):return tuple((F(0),)*d for _ in range(d))
def canonical(p):
    ids={};o=[]
    for x in p:
        if x not in ids:ids[x]=len(ids)
        o.append(ids[x])
    return tuple(o)
def mix(m):
    z=defaultdict(F)
    for i,v in m:
        v=C.f(v)
        if type(i)is not int or i<0 or v<0:raise ValueError('positive atom coefficient')
        if v:z[i]+=v
    return tuple(sorted(z.items()))
def scaled(m,s):return mix((i,w*s) for i,w in m)
def joined(a,b):return mix(tuple(a)+tuple(b))

def rankone(A,cone):
    c=C.mv(A,cone.xi);i=next((i for i,x in enumerate(c) if x),None)
    if i is None:return None
    r=tuple(v/c[i] for v in A[i])
    if tuple(C.scale(r,x) for x in c)==A and r[0]==1 and cone.contains(r) and cone.dual(c):return c,r
    return None

def dominance(A,cone):
    # Direct exact enclosing-ball sufficient certificate; no SDP
    # or multiplier wire when actual matrix satisfies it.
    d=cone.d;a=A[0][0];b=C.mv(A,cone.xi)[1:];c=A[0][1:];T=tuple(r[1:] for r in A[1:])
    u=G.sqrt_up(cone.H*C.qform(cone.GI,b));v=G.sqrt_up(C.qform(cone.G,c)/cone.H)
    D=C.mm(C.mm(C.mm(cone.GI,T),cone.G),C.tr(T));z=G.sqrt_up(sum((D[i][i] for i in range(d-1)),F(0)))
    return a>=u+v+z

class Atoms:
    """Positive map dictionary. Identity and rank-one read/reset
    certificates direct; arbitrary signed atoms use proved rational or
    algebraic Lorentz positivity. Subsequent nonnegative sums are
    positive by convexity, no repeated SDP."""
    def __init__(self,cone,*,max_checks=None,algebraic=False,max_degree=None,max_refinements=None):
        self.C=cone;self.matrices=[];self.at={};self.proofs=[];self.compiles=0;self.seconds=0
        self.options=dict(max_checks=max_checks,algebraic=algebraic,max_degree=max_degree,max_refinements=max_refinements)
        self.identity=self.add(C.eye(cone.d))
    def add(self,A,certificate=None):
        t=perf_counter();A=self.C.matrix(A)
        if A in self.at:return self.at[A]
        if not any(x for r in A for x in r):raise ValueError('zero atom is empty mixture')
        q=rankone(A,self.C)
        if A==C.eye(self.C.d):z=('identity',)
        elif q is not None:z=('rankone',q)
        elif dominance(A,self.C):z=('dominance',)
        else:
            if certificate is not None:
                if isinstance(certificate,(tuple,list)):
                    from pretrain_native_signed_cone_algebraic_20261231 import Algebraic
                    p=Algebraic(self.C,A,verify_interval=certificate,max_degree=self.options['max_degree'])
                else:p=C.Invariance(self.C,A,lambda0=certificate,max_checks=1)
            else:
                p=C.Invariance(self.C,A,max_checks=self.options['max_checks'])
                if p.ok is None and self.options['algebraic']:
                    from pretrain_native_signed_cone_algebraic_20261231 import Algebraic
                    p=Algebraic(self.C,A,max_degree=self.options['max_degree'],max_refinements=self.options['max_refinements'])
            if p.ok is not True:raise C.Limit('atom positivity not certified: '+str(p.reason))
            z=('general',p)
        i=len(self.matrices);self.at[A]=i;self.matrices.append(A);self.proofs.append(z);self.compiles+=1;self.seconds+=perf_counter()-t
        return i
    def readreset(self,c,u):
        c,u=C.vec(c),C.vec(u)
        if len(c)!=self.C.d or len(u)!=self.C.d or not self.C.dual(c) or u[0]!=1 or not self.C.contains(u):raise ValueError('positive read/reset')
        return self.add(tuple(C.scale(u,x) for x in c))
    def matrix(self,m):
        m=mix(m);A=zero(self.C.d)
        for i,w in m:
            if i>=len(self.matrices):raise ValueError('atom id')
            A=add(A,C.mscale(self.matrices[i],w))
        return A

class Gate:
    """Finite learned causal suffix dictionary. Default + longest
    matching raw suffix. No target symbol or latent path used."""
    def __init__(self,default=F(0),rows=()):
        self.default=C.f(default);z={}
        for w,g in rows:
            w=tuple(w);g=C.f(g)
            if not w or w in z or any(type(x)is not int or x<0 for x in w):raise ValueError('gate key')
            z[w]=g
        if not 0<=self.default<=1 or any(not 0<=g<=1 for g in z.values()):raise ValueError('gate')
        self.rows=tuple(sorted(z.items(),key=lambda x:(len(x[0]),x[0])));self.D=dict(self.rows);self.maxlen=max(map(len,z),default=0)
    def value(self,h):
        for n in range(min(len(h),self.maxlen),0,-1):
            q=tuple(h[-n:])
            if q in self.D:return self.D[q]
        return self.default

class BitGate:
    """Causal suffix of actual preceding raw *bits* at byte boundaries.
    Output alphabet grouping remains arbitrary bytes. Context length
    and packed bit key learned from a declared source, not byte mask."""
    unit='bit'
    def __init__(self,default=F(0),rows=()):
        self.default=C.f(default);z={}
        for w,g in rows:
            w=tuple(w);g=C.f(g)
            if not w or w in z or any(x not in (0,1) for x in w):raise ValueError('bit suffix key')
            z[w]=g
        if not 0<=self.default<=1 or any(not 0<=g<=1 for g in z.values()):raise ValueError('gate')
        self.rows=tuple(sorted(z.items(),key=lambda x:(len(x[0]),x[0])))
        self.maxbits=max(map(len,z),default=0);self.maxlen=(self.maxbits+7)//8
        self._keys={}
        for w,g in self.rows:
            v=0
            for b in w:v=(v<<1)|b
            self._keys[len(w),v]=g
        self._lengths=tuple(sorted({len(w) for w,g in self.rows},reverse=True))
    def value(self,h):
        if not self._lengths:return self.default
        h=h[-self.maxlen:];v=int.from_bytes(bytes(h),'big');n=8*len(h)
        for d in self._lengths:
            if d<=n:
                q=(d,v&((1<<d)-1))
                if q in self._keys:return self._keys[q]
        return self.default

class Head:
    """Emission-only signed instrument K_a sums exactly to mass ξ.
    Base row B is conditional on continuation. External STOP hazard
    can be common to all heads; fixed externally declared lengths also
    give proper normalized conditional raw laws. No implicit STOP claim.
    """
    def __init__(self,bank,alphabet,partition,K,R=None,alpha=None,gate=None,delta=None):
        self.bank=bank;self.C=bank.C;self.A=tuple(alphabet);self.at={a:i for i,a in enumerate(self.A)}
        if not self.A or len(self.at)!=len(self.A) or any(type(a)is not int or a<0 for a in self.A):raise ValueError('alphabet')
        p=tuple(partition)
        if len(p)!=len(self.A) or p!=canonical(p):raise ValueError('canonical partition')
        self.partition=p;self.nclass=max(p)+1;self.members=tuple(tuple(i for i,a in enumerate(p) if a==j) for j in range(self.nclass))
        self.masks=tuple(sum(1<<i for i in q) for q in self.members)
        self.K=tuple(map(mix,K));self.R=tuple(map(mix,R)) if R is not None else (((bank.identity,F(1)),),)*self.nclass
        if len(self.K)!=self.nclass or len(self.R)!=self.nclass:raise ValueError('one operator per class')
        self.k=tuple(bank.matrix(v) for v in self.K);self.r=tuple(bank.matrix(v) for v in self.R)
        if C.mv(C.sumop(self.k,self.C.d),self.C.xi)!=self.C.xi:raise ValueError('native emission mass must normalize')
        if any(C.mv(A,self.C.xi)!=self.C.xi for A in self.r):raise ValueError('base update mass-preserving')
        self.alpha=self.C.xi if alpha is None else C.vec(alpha)
        if self.alpha[0]!=1 or not self.C.contains(self.alpha):raise ValueError('normalized initial state')
        self.gate=Gate() if gate is None else gate
        if isinstance(self.gate,BitGate):
            if any(not 0<=a<256 for a in self.A):raise ValueError('bit gate requires raw byte alphabet')
        elif any(a not in self.at for w,g in self.gate.rows for a in w):raise ValueError('gate alphabet')
        self.delta=None if delta is None else C.f(delta)
        # Geometry only; these dummy h arguments are NOT a stopped-law
        # approximation certificate. Train exact rounded architecture
        # directly. Full properness is from external hazard/horizon.
        self.geometry=None if self.delta is None else G.Profile(self.C,self.delta,self.alpha,F(1),F(0))
        self.state0=self.make(self.alpha)
    def make(self,y):
        if y[0]<=0:raise ValueError('zero observed mass')
        return C.primitive(y)[0] if self.geometry is None else self.geometry.encode(self.geometry.quantize(tuple(v/y[0] for v in y[1:])))
    def coords(self,s):
        if self.geometry is None:return s
        q=self.geometry.q;v=self.geometry.decode(s);return (q.denominator,)+tuple(x*q.numerator for x in v)
    def signature(self):
        c=self.C;return c.G,c.H,self.delta,self.alpha
    def classof(self,b):return self.partition[self.at[b]]
    def step(self,s,a,B,g):
        B,g=C.f(B),C.f(g)
        if not 0<=B<=1 or not 0<=g<=1 or not 0<=a<self.nclass:raise ValueError('causal class factor')
        x=self.coords(s);u=C.rm(x,self.k[a]) if g else C.zero(self.C.d);v=C.rm(x,self.r[a]) if (1-g)*B else C.zero(self.C.d)
        y=C.add(C.scale(u,g),C.scale(v,(1-g)*B));p=y[0]/x[0]
        if not 0<=p<=1:raise ArithmeticError('proper class mass')
        return p,None if not p else self.make(y)
    def classlaw(self,s,M,g):
        x=self.coords(s);g=C.f(g)
        if len(M)!=self.nclass or sum(M,F(0))!=1 or any(v<0 for v in M) or not 0<=g<=1:raise ValueError('base class row')
        q=tuple(g*C.dot(x,C.mv(A,self.C.xi))/x[0]+(1-g)*m for A,m in zip(self.k,M))
        if any(v<0 for v in q) or sum(q,F(0))!=1:raise ArithmeticError('proper class law')
        return q
    def rawlaw(self,s,B,g,hazard=F(0)):
        B=tuple(map(C.f,B));h=C.f(hazard)
        if len(B)!=len(self.A) or any(v<0 for v in B) or sum(B,F(0))!=1 or not 0<=h<=1:raise ValueError('base+shared hazard')
        M=tuple(sum((B[i] for i in q),F(0)) for q in self.members);q=self.classlaw(s,M,g)
        p=tuple((1-h)*q[a]*(B[i]/M[a] if M[a] else F(1,len(self.members[a]))) for i,a in enumerate(self.partition))
        if sum(p,F(0))+h!=1:raise ArithmeticError('proper raw law')
        return p+(h,)
    def mass_bounds(self,a):
        c=C.mv(self.k[a],self.C.xi);r=G.sqrt_up(self.C.H*C.qform(self.C.GI,c[1:]))
        return max(F(0),c[0]-r),min(F(1),c[0]+r)
    def edit(self,*,partition=None,K=None,R=None,alpha=None,gate=None,delta='same'):
        return Head(self.bank,self.A,self.partition if partition is None else partition,self.K if K is None else K,self.R if R is None else R,
            self.alpha if alpha is None else alpha,self.gate if gate is None else gate,self.delta if delta=='same' else delta)
    def regroup(self,groups,K,R):
        # Arbitrary global partition change; caller supplies actual
        # learned operation mixtures for its canonical class order.
        return self.edit(partition=groups,K=K,R=R)
    def transfer(self,src,dst,s):
        s=C.f(s)
        if src==dst or not 0<=s<=1:raise ValueError('positive operation transfer')
        K=list(self.K);z=scaled(K[src],s);K[src]=scaled(K[src],1-s);K[dst]=joined(K[dst],z)
        return self.edit(K=K)
    def split(self,src,subset,s):
        """Actual raw class split with static native mass allocation.
        Base class probabilities re-aggregate; not equivalent by fiat."""
        s=C.f(s);U=set(subset);V=set(self.members[src])
        if not U or U>=V or not U<=V or not 0<=s<=1:raise ValueError('strict subset split')
        old=list(self.partition);tag=self.nclass
        for i in U:old[i]=tag
        p=canonical(old);K=list(self.K)+[scaled(self.K[src],s)];K[src]=scaled(K[src],1-s);R=list(self.R)+[self.R[src]]
        at={old[i]:p[i] for i in range(len(p))};X=[None]*(self.nclass+1);Y=list(X)
        for i,a in at.items():X[a]=K[i];Y[a]=R[i]
        return self.edit(partition=p,K=X,R=Y)
    def merge(self,a,b,base_update=None):
        if a==b:raise ValueError('distinct classes')
        old=tuple(a if x==b else x for x in self.partition);p=canonical(old);K=list(self.K);K[a]=joined(K[a],K[b]);R=list(self.R)
        R[a]=self.R[a] if base_update is None else mix(base_update)
        at={old[i]:p[i] for i in range(len(p))};X=[None]*(self.nclass-1);Y=list(X)
        for i,j in at.items():X[j]=K[i];Y[j]=R[i]
        return self.edit(partition=p,K=X,R=Y)

class Reader:
    """Base state lives in caller; provide exact pre-observation base
    conditional row, then update base on same raw symbol. Gate tail
    bounded by learned key length, charged separately."""
    def __init__(self,H):
        self.H=H;self.reset();self.steps=0
    def reset(self):self.state=self.H.state0;self.tail=()
    def gate(self):return self.H.gate.value(self.tail)
    def law(self,row,hazard=F(0)):return self.H.rawlaw(self.state,row,self.gate(),hazard)
    def observe(self,b,row):
        H=self.H;a=H.classof(b);i=H.at[b];B=tuple(map(C.f,row))
        if len(B)!=len(H.A) or any(v<0 for v in B) or sum(B,F(0))!=1:raise ValueError('base row')
        q=sum((B[j] for j in H.members[a]),F(0));p,s=H.step(self.state,a,q,self.gate())
        if s is None:raise ValueError('raw observation has zero model mass')
        r=B[i]/q if q else F(1,len(H.members[a]))
        if not r:raise ValueError('raw refinement gives zero observed mass')
        self.state=s;self.tail=(self.tail+(b,))[-H.gate.maxlen:] if H.gate.maxlen else ();self.steps+=1
        return p*r
