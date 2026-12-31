"""Exact projective rational signed byte/token model with a Lorentz-cone
certificate. No hidden finite positive-state realization required."""
from fractions import Fraction as F
from time import perf_counter
from math import gcd,lcm
from functools import reduce

class Limit(RuntimeError):pass
def f(x):
    if isinstance(x,F):return x
    if type(x)is int:return F(x)
    raise ValueError('explicit rational')
def vec(x):return tuple(map(f,x))
def mat(A):
    A=tuple(map(vec,A));n=len(A)
    if any(len(r)!=n for r in A):raise ValueError('square matrix')
    return A
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def tr(A):return tuple(zip(*A))
def mm(A,B):return tuple(tuple(dot(a,b) for b in tr(B)) for a in A)
def mv(A,x):return tuple(dot(a,x) for a in A)
def rm(x,A):return mv(tr(A),x)
def eye(n):return tuple(tuple(F(i==j) for j in range(n)) for i in range(n))
def zero(n):return (F(0),)*n
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def scale(a,c):return tuple(c*x for x in a)
def qform(A,x):return dot(x,mv(A,x))
def msub(A,B):return tuple(sub(a,b) for a,b in zip(A,B))
def mscale(A,c):return tuple(scale(a,c) for a in A)
def inv(A):
    A=mat(A);n=len(A);I=eye(n);X=[list(a+b) for a,b in zip(A,I)]
    for i in range(n):
        k=next((k for k in range(i,n) if X[k][i]),None)
        if k is None:raise ArithmeticError('singular')
        X[i],X[k]=X[k],X[i];c=X[i][i];X[i]=[x/c for x in X[i]]
        for j in range(n):
            if i!=j and X[j][i]:
                c=X[j][i];X[j]=[x-c*y for x,y in zip(X[j],X[i])]
    return tuple(tuple(x[n:]) for x in X)

def psd(A):
    """Exact rational PSD, rank, and negative quadratic witness.
    On zero diagonal with nonzero off-diagonal a small signed step
    gives an exact witness. Lift Schur witness through actual pivots."""
    A=mat(A);n=len(A)
    if A!=tr(A):raise ValueError('symmetric matrix')
    if not n:return True,0,None
    d=next((i for i in range(n) if A[i][i]<0),None)
    if d is not None:return False,None,eye(n)[d]
    for i in range(n):
        if A[i][i]:continue
        j=next((j for j in range(n) if A[i][j]),None)
        if j is not None:
            a=A[i][j];w=abs(a)/(abs(a)+abs(A[j][j]));v=list(eye(n)[i]);v[j]=-w if a>0 else w
            if qform(A,v)>=0:raise ArithmeticError('zero diagonal witness')
            return False,None,tuple(v)
    p=next((i for i in range(n) if A[i][i]>0),None)
    if p is None:return True,0,None
    I=tuple(i for i in range(n) if i!=p);a=A[p][p];b=tuple(A[p][i] for i in I)
    S=tuple(tuple(A[i][j]-x*y/a for j,y in zip(I,b)) for i,x in zip(I,b));ok,r,v=psd(S)
    if ok:return True,r+1,None
    x=[F(0)]*n;x[p]=-dot(b,v)/a
    for i,q in zip(I,v):x[i]=q
    if qform(A,x)>=0:raise ArithmeticError('lifted negative witness')
    return False,None,tuple(x)

class Cone:
    """Centered mass chart x=(m,z), z^T G z <= H m^2, m>=0.
    G positive definite; H strictly positive. General signed matrices T
    act on row states xT. No assumption of affine normalized dynamics."""
    def __init__(self,G,H):
        self.G=mat(G);self.H=f(H);self.d=len(G)+1
        if self.H<=0 or psd(self.G)[:2]!=(True,len(self.G)):raise ValueError('full-dimensional ellipsoid')
        self.GI=inv(self.G);self.xi=eye(self.d)[0]
        self.J=((self.H,)+(F(0),)*(self.d-1),)+tuple((F(0),)+tuple(-x for x in a) for a in self.G)
    def contains(self,x):
        x=vec(x)
        return len(x)==self.d and x[0]>=0 and qform(self.J,x)>=0
    def dual(self,c):
        c=vec(c)
        if len(c)!=self.d:raise ValueError('linear functional')
        return c[0]>=0 and c[0]*c[0]>=self.H*qform(self.GI,c[1:])
    def margin(self,c,gap):
        return self.dual(sub(c,scale(self.xi,f(gap))))
    def matrix(self,T):
        T=mat(T)
        if len(T)!=self.d:raise ValueError('operator dimension')
        return T
    def certificate(self,T,lam):
        T=self.matrix(T);lam=f(lam)
        if lam<0 or not self.dual(mv(T,self.xi)):return False,None
        A=msub(mm(mm(T,self.J),tr(T)),mscale(self.J,lam));ok,r,_=psd(A)
        return ok,r

class Invariance:
    """Rational S-lemma certificate proposal with exact separating cuts.
    Complete rejection only when dual mass fails or lambda interval
    provably empty; rational search cap returns unknown. Optional exact
    algebraic backend may decide unresolved pencils."""
    def __init__(self,C,T,*,lambda0=None,max_checks=None):
        t=perf_counter();self.C=C;self.T=C.matrix(T);self.ok=None;self.lam=None;self.rank=None;self.reason=None;self.cuts=[];self.checks=0;self.bounds=None
        if max_checks is not None and (type(max_checks)is not int or max_checks<0):raise ValueError('PSD check cap')
        if not C.dual(mv(self.T,C.xi)):
            self.ok=False;self.reason='mass not dual-positive';self.seconds=perf_counter()-t;return
        J=C.J;M=mm(mm(self.T,J),tr(self.T));self.M=M
        lo=F(0);hi=M[0][0]/J[0][0]
        for i in range(1,C.d):lo=max(lo,M[i][i]/J[i][i])
        self.bounds=(lo,hi);tested=set()
        menu=([f(lambda0)] if lambda0 is not None else [])+[lo,hi,(lo+hi)/2]
        while lo<=hi:
            x=next((v for v in menu if lo<=v<=hi and v not in tested),None)
            if x is None:
                if max_checks is None:break # finite direct screen by default
                x=(lo+hi)/2
                if x in tested:raise ArithmeticError('uncut infeasible lambda')
            if max_checks is not None and self.checks>=max_checks:break
            tested.add(x);self.checks+=1;ok,r,v=psd(msub(M,mscale(J,x)))
            if ok:self.ok=True;self.lam=x;self.rank=r;break
            p=qform(M,v);q=qform(J,v)
            if p-x*q>=0:raise ArithmeticError('invalid PSD separator')
            self.cuts.append((p,q))
            if q>0:hi=min(hi,p/q)
            elif q<0:lo=max(lo,p/q)
            else:self.ok=False;self.reason='lambda-independent negative witness';break
            self.bounds=lo,hi
        if self.ok is None and lo>hi:self.ok=False;self.reason='empty exact multiplier interval'
        if self.ok is None:self.reason='no rational certificate within offered search'
        self.seconds=perf_counter()-t
    def report(self):return dict(positive=self.ok,multiplier=self.lam,PSD_rank=self.rank,checks=self.checks,
        exact_cuts=tuple(self.cuts),bounds=self.bounds,reason=self.reason,seconds=self.seconds)
def sumop(T,d):
    return tuple(tuple(sum((A[i][j] for A in T),F(0)) for j in range(d)) for i in range(d))
def primitive(x):
    x=vec(x);D=lcm(*(v.denominator for v in x));a=tuple(int(v*D) for v in x);g=gcd(*a)
    return tuple(v//g for v in a) if g else a,F(g,D)

class Model:
    """Signed rational operators and exact cone certificates. Stop is
    derived from normalization; potential or uniform margin certifies
    proper complete output. Zero-probability prefix undefined."""
    def __init__(self,C,alphabet,alpha,T):
        self.C=C;self.A=tuple(alphabet);self.alpha=vec(alpha);self.T=tuple(C.matrix(x) for x in T)
        if len(set(self.A))!=len(self.A) or len(self.A)!=len(self.T) or any(type(a)is not int or a<0 for a in self.A):raise ValueError('alphabet')
        if len(self.alpha)!=C.d or self.alpha[0]!=1 or not C.contains(self.alpha):raise ValueError('normalized cone initial')
        self.S=sumop(self.T,C.d);self.stop=sub(C.xi,mv(self.S,C.xi));self.at={a:i for i,a in enumerate(self.A)}
    def edit(self,changes):
        T=list(self.T)
        for a,M in changes.items():T[self.at[a]]=M
        return Model(self.C,self.A,self.alpha,T)
    def law(self,x):
        if not x[0]:return None
        P=tuple(dot(x,mv(T,self.C.xi))/x[0] for T in self.T)+(dot(x,self.stop)/x[0],)
        if any(v<0 for v in P) or sum(P,F(0))!=1:raise ArithmeticError('uncertified predictive row')
        return P
    def raw(self,w,complete=False):
        x=self.alpha
        for a in w:x=rm(x,self.T[self.at[a]])
        return dot(x,self.stop) if complete else x[0]
    def potential(self):
        try:h=mv(inv(msub(eye(self.C.d),self.S)),self.C.xi)
        except ArithmeticError:return None
        return h if self.validate_potential(h) else None
    def validate_potential(self,h):
        h=vec(h);C=self.C
        return len(h)==C.d and C.dual(sub(h,C.xi)) and C.dual(sub(sub(h,mv(self.S,h)),C.xi))
class ScaledCertificate:
    def __init__(self,old,multiplier):
        self.ok=True;self.lam=old.lam*multiplier*multiplier;self.rank=old.rank
        self.multiplier=multiplier;self.reason=None
    def report(self):return dict(positive=True,multiplier=self.lam,PSD_rank=self.rank,scaled_from_checked=self.multiplier,checks=0,reason=None,seconds=0)

class Certificate:
    def __init__(self,M,*,old=None,lambda0=None,max_checks=None,h=None,stop_margin=None,algebraic=False,max_degree=None,max_refinements=None,algebraic_intervals=None):
        t=perf_counter();self.M=M;C=M.C;self.results={};self.reused=0;self.scaled=0;self.reused_potential=False;self.ok=False;self.reason=None;self.h=None;self.margin=None
        if not C.dual(M.stop):self.reason='STOP not dual positive';self.seconds=perf_counter()-t;return
        old0={} if old is None or old.M.C.G!=C.G or old.M.C.H!=C.H else old.results
        shape={}
        for T,q in old0.items():
            if q.ok is True and q.lam is not None:
                v,c=primitive(tuple(x for r in T for x in r))
                if c:shape[v]=(q,c)
        for i,T in enumerate(M.T):
            if T in self.results:continue
            if T in old0 and old0[T].ok is True:self.results[T]=old0[T];self.reused+=1
            else:
                v,c=primitive(tuple(x for r in T for x in r))
                if c and v in shape:
                    q0,c0=shape[v];q=ScaledCertificate(q0,c/c0);self.results[T]=q;self.scaled+=1;continue
                key=M.A[i]
                if algebraic_intervals is not None and key in algebraic_intervals:
                    from pretrain_native_signed_cone_algebraic_20261231 import Algebraic
                    q=Algebraic(C,T,max_degree=max_degree,verify_interval=algebraic_intervals[key])
                else:
                    q=Invariance(C,T,lambda0=None if lambda0 is None else lambda0.get(key),max_checks=max_checks)
                    if q.ok is None and algebraic:
                        from pretrain_native_signed_cone_algebraic_20261231 import Algebraic
                        rational=q;q=Algebraic(C,T,max_degree=max_degree,max_refinements=max_refinements)
                        q.prior_rational=rational.report()
                self.results[T]=q
                if q.ok is not True:self.reason=q.reason;self.seconds=perf_counter()-t;return
        if stop_margin is not None:
            e=f(stop_margin)
            if e<=0 or not C.margin(M.stop,e):raise ValueError('claimed positive STOP margin')
            self.margin=e
        elif old is not None and old.margin is not None and C.margin(M.stop,old.margin):
            self.margin=old.margin;self.reused_potential=True
        else:
            if h is None and old is not None and old.h is not None and M.validate_potential(old.h):h=old.h;self.reused_potential=True
            h=M.potential() if h is None else vec(h)
            if h is None or not M.validate_potential(h):self.reason='properness potential unresolved';self.seconds=perf_counter()-t;return
            self.h=h
        self.ok=True;self.seconds=perf_counter()-t
    def report(self):
        return dict(proper_cone=self.ok,reason=self.reason,unique_operators=len(self.results),reused=self.reused,scaled_certificates=self.scaled,reused_potential=self.reused_potential,
            certificates=tuple(q.report() for q in self.results.values()),potential=self.h,uniform_STOP_margin=self.margin,seconds=self.seconds)
