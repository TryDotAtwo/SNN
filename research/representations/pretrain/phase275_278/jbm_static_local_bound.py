"""Certified whole-source all-static upper for positive local factor tape.

Automatically separate an actually affine block (joint degree <=1 in
chosen rows) from nonlinear simplex coordinates. For one actual binary
nonlinear row use compact exact Bernstein coefficients; otherwise a
general positive stick-coordinate term envelope. On each nonlinear box,
coefficientwise upper gives a concave log-affine head objective. Exact
directed tangent dual bounds all head values; rational Frank-Wolfe
steps use actual curvature, not a rate menu. Split only unresolved boxes.
Any fixed-prior Bayesian marginal of SAME proper local law is <= this
pointwise supremum. No prior approximations or posterior expansion.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb
from heapq import heappush,heappop
from bayesian_marked_forest import Refused,guard,rpow,pbytes
from predictive_state_operations import ticks,Refused as WorkRefused

def _ceil(x):return -((-x.numerator)//x.denominator)
def _floor(x):return x.numerator//x.denominator
def _sum(v,L):
    z=F(0)
    for x in v:L.charge();z+=x;guard(L,z)
    return z
def _prod(v,L):
    z=F(1)
    for x in v:L.charge();z*=x;guard(L,z)
    return z
def _ln2lower(bits,L):
    S=1<<bits;z=F(0);v=F(1,3);j=0
    # atanh series, omitted tail <= 2*v/(1-1/9) after increment
    while 1:
        L.charge();z+=2*v/(2*j+1);guard(L,z);j+=1;v/=9
        if F(9,4)*v<=F(1,S):return z

def _degrees(Fs,ar,L):
    R=len(ar);d=[0]*R;present=set();conf=set()
    for f in Fs:
        if not f.terms or not f.floor>0:raise ValueError("actual positive local frame factor")
        for e,p in f.terms:
            L.charge(len(e)+1)
            if not 0<=p[0]<=p[1]or any(type(r)is not int or not 0<=r<R or len(c)!=ar[r]or any(type(v)is not int or v<0 for v in c)for r,c in e)or len({r for r,c in e})!=len(e):raise ValueError("actual positive typed monomial")
            A=[]
            for r,c in e:
                k=sum(c);d[r]=max(d[r],k)
                if k:A.append(r);present.add(r)
            for i,r in enumerate(A):
                for s in A[:i]:conf.add((min(r,s),max(r,s)))
    # Greedy actual feasible affine block. No claim optimal split.
    H=[]
    for r in sorted(present,key=lambda r:(-ar[r],r)):
        if d[r]<=1 and all((min(r,s),max(r,s))not in conf for s in H):H.append(r)
    return tuple(sorted(H)),tuple(sorted(present)),tuple(d)

@dataclass(frozen=True)
class RowPoly:
    degree:int
    coeff:tuple # positive upper Bernstein coefficients per active affine slot
@dataclass(frozen=True)
class TermPoly:
    terms:tuple # (affine slot, actual stick exponents, upper coefficient)

class Compiled:
    def __init__(self,T,L,affine_rows=None):
        T.check(whole=True);self.T=T;self.L=L;self.held=0;self.rows=()
        self.F=tuple(f.joint for f in T.frames)
        self.floors=sum(ticks(f.floor,T.bits)[0]for f in self.F)
        self.ar=tuple(len(a)for k,a in T.priors)
        if any(not a or min(a)<=0 for k,a in T.priors):raise ValueError("actual proper independent simplex prior")
        try:
            H,P,self.degrees=_degrees(self.F,self.ar,L)
            if affine_rows is not None:
                H=tuple(sorted(set(affine_rows)))
                if any(r not in P for r in H):raise ValueError("actual used affine row set")
            self.H=H;self.N=tuple(r for r in P if r not in H)
            self.slots=((None,None),)+tuple((r,j)for r in self.H for j in range(self.ar[r]))
            self.index={v:i for i,v in enumerate(self.slots)}
            self.groups=tuple(tuple(self.index[r,j]for j in range(self.ar[r]))for r in self.H)
            self.sticks=tuple((r,j)for r in self.N for j in range(self.ar[r]-1))
            self.binary=len(self.N)==1 and self.ar[self.N[0]]==2 or not self.N
            self.h0=tuple(tuple(a/sum(T.priors[r][1])for a in T.priors[r][1])for r in self.H)
            v=[]
            for f in self.F:
                if self.binary:x=self._binary(f)
                else:x=self._general(f)
                v.append(x)
            self.rows=tuple(v)
        except BaseException:self.close();raise
    def _slot(self,e):
        x=[]
        for r,c in e:
            if r in self.H:
                for j,n in enumerate(c):
                    if n!=0:
                        if n!=1:raise ValueError("actual jointly affine block requires total head degree <=1")
                        x.append((r,j))
        if len(x)>1:raise ValueError("actual head block has nonlinear interaction")
        return self.index[x[0]]if x else 0
    def _binary(self,f):
        L=self.L;r=self.N[0]if self.N else None
        d=max((sum(dict(e).get(r,(0,0)))for e,p in f.terms),default=0)if r is not None else 0
        W={};scratch=3+len(self.slots)*(d+1);L.take(scratch)
        try:
            for e,p in f.terms:
                if not p[1]:continue
                j=self._slot(e);n,m=dict(e).get(r,(0,0))if r is not None else(0,0)
                a=W.setdefault(j,[F(0)]*(d+1));z=d-n-m
                for k in range(z+1):
                    L.charge();q=p[1]*F(comb(z,k),comb(d,n+k));old=a[n+k];x=old+q;guard(L,q,x)
                    v=pbytes((x,x))-pbytes((old,old))
                    if v>0:L.take(v);scratch+=v
                    elif v<0:L.release(-v);scratch+=v
                    a[n+k]=x
            C=tuple((j,tuple(a))for j,a in sorted(W.items()))
            u=4+sum(2+sum(pbytes((x,x))for x in a)for j,a in C);L.take(u);self.held+=u
            return RowPoly(d,C)
        finally:L.release(scratch)
    def _general(self,f):
        L=self.L;T=[]
        for e,p in f.terms:
            if not p[1]:continue
            E=dict(e);g=[]
            for r,j in self.sticks:
                c=E.get(r,(0,)*self.ar[r]);g.append((c[j],sum(c[j+1:])))
            a=(self._slot(e),tuple(g),p[1]);n=4+2*len(g)+pbytes((p[1],p[1]));L.take(n);self.held+=n;T.append(a)
        return TermPoly(tuple(T))
    def close(self):
        self.L.release(self.held);self.held=0;self.rows=()
    def theta(self,h,box):
        """Complete actual point from chosen head values and midpoint
        of nonlinear stick box. Inactive rows use actual prior mean."""
        X=[tuple(v/sum(a)for v in a)for k,a in self.T.priors]
        for r,v in zip(self.H,h):X[r]=v
        i=0
        for r in self.N:
            rem=F(1);v=[]
            for j in range(self.ar[r]-1):
                l,u=box[i];i+=1;t=(l+u)/2;v.append(rem*t);rem*=1-t
            X[r]=tuple(v)+(rem,)
        return X
    def _split(self,a,t):
        L=self.L;d=len(a)-1;X=list(a);lo=[X[0]];hi=[X[-1]]
        for j in range(d):
            Y=[]
            for x,y in zip(X,X[1:]):
                L.charge();v=x*(1-t)+y*t;guard(L,v);Y.append(v)
            X=Y;lo.append(X[0]);hi.append(X[-1])
        return tuple(lo),tuple(reversed(hi))
    def _restrict(self,a,box):
        if not box:return a
        l,u=box[0];L=self.L
        if l:
            _,a=self._split(a,l)
        if u<1:
            a,_=self._split(a,(u-l)/(1-l))
        return a
    def _beta_max(self,a,b,l,u):
        t=F(a,a+b)if a+b else l;t=max(l,min(u,t))
        return rpow(t,a,self.L)*rpow(1-t,b,self.L)
    def tangent_cut(self,h,box,bits,ln2):
        """One global log tangent. Aggregate actual per-frame
        coefficient polynomials BEFORE nonlinear Bernstein bounding.
        All coefficient accumulations are upward dyadic, no giant
        sum of unrelated rational old-mass denominators.
        """
        if not self.binary:return None
        L=self.L;S=1<<bits;d=max((f.degree for f in self.rows),default=0)
        p=(box[0][0]+box[0][1])/2 if box else F(0);x=(F(1),)+_flat(h)
        held=2+len(self.slots)*(d+1);L.take(held);C=[[0]*(d+1)for _ in self.slots];base=0
        try:
            for f in self.rows:
                n=f.degree
                W=tuple(F(comb(n,k))*rpow(p,k,L)*rpow(1-p,n-k,L)for k in range(n+1))
                b=_sum((x[j]*_sum((a*w for a,w in zip(A,W)),L)for j,A in f.coeff),L)
                if b<=0:raise ArithmeticError("actual positive tangent anchor")
                base+=ticks(b,bits)[1]
                for j,A in f.coeff:
                    for k in range(d+1):
                        l=max(0,k-(d-n));u=min(n,k)
                        # Exact degree elevation, common convex weights.
                        a=_sum((A[i]*F(comb(n,i)*comb(d-n,k-i),comb(d,k))for i in range(l,u+1)),L)
                        z=a/b;guard(L,z);C[j][k]+=_ceil(z*S)
            V=tuple(tuple(F(x,S)for x in r)for r in C)
            n=3+sum(pbytes((x,x))for r in V for x in r);L.take(n)
            try:return Tangent(self,base,V,n,bits,ln2)
            except BaseException:L.release(n);raise
        finally:L.release(held)
    def envelope(self,box):
        """Return actual coefficient upper vectors on nonlinear box.
        Resource refusal releases temporary arrays, keeps compiled tape.
        """
        L=self.L;C=[];held=0
        try:
            for f in self.rows:
                v=[F(0)]*len(self.slots)
                if isinstance(f,RowPoly):
                    for j,a in f.coeff:
                        L.charge();v[j]=max(self._restrict(a,box))
                else:
                    for j,e,p in f.terms:
                        q=p
                        for (a,b),(l,u)in zip(e,box):q*=self._beta_max(a,b,l,u);guard(L,q)
                        v[j]+=q;guard(L,v[j])
                n=2+sum(pbytes((x,x))for x in v);L.take(n);held+=n;C.append(tuple(v))
            return tuple(C),held
        except BaseException:L.release(held);raise

@dataclass
class Tangent:
    owner:object
    base:int
    coeff:tuple
    held:int
    bits:int
    ln2:F
    def close(self):
        if self.held:self.owner.L.release(self.held);self.held=0
    def upper(self,box):
        C=self.owner;L=C.L;S=1<<self.bits
        A=tuple(C._restrict(a,box)for a in self.coeff)
        # The same Bernstein k is used by all row slots. Maximise
        # affine part exactly over each simplex for that coefficient.
        u=max(_sum((A[0][k],*(max(A[j][k]for j in g)for g in C.groups)),L)for k in range(len(A[0])))
        a=u-len(C.F)
        # For boxes not containing the anchor, a can be negative.
        # Dropping negative correction is valid (we need an upper).
        return self.base+_ceil(max(F(0),a)*S/self.ln2)

def _flat(h):return tuple(x for r in h for x in r)
def _unflat(x,C):
    a=0;R=[]
    for g in C.groups:n=len(g);R.append(tuple(x[a:a+n]));a+=n
    return tuple(R)
def _head_eval(R,x,C,bits,ln2):
    L=C.L;S=1<<bits;lo=hi=0;v=[];G0=[0]*len(x);G1=[0]*len(x);held=0
    try:
        for a in R:
            p=a[0]+_sum((u*z for u,z in zip(a[1:],x)),L);guard(L,p)
            if p<=0:raise ArithmeticError("actual positive old-reserve affine envelope")
            z=ticks(p,bits);lo+=z[0];hi+=z[1]
            n=2+pbytes((p,p));L.take(n);held+=n;v.append(p)
            for j,b in enumerate(a[1:]):
                if b:
                    q=b/p;guard(L,q);G0[j]+=_floor(q*S);G1[j]+=_ceil(q*S)
        # Directed tangent max over each independent actual simplex row.
        nat=F(0)
        for g in C.groups:
            I=tuple(j-1 for j in g)
            nat+=max(G1[j]for j in I)-sum(x[j]*G0[j]for j in I)
        nat=max(F(0),nat/S);gap=_ceil(nat*S/ln2)
        return (lo,hi),hi+gap,tuple(v),tuple(G0),tuple(G1),held
    except BaseException:L.release(held);raise

def _fw(R,x,v,g0,g1,C,bits):
    """Actual directed Frank-Wolfe ascent with curvature certificate.
    No assumed exact optimal head fit, every tangent bound independent.
    """
    L=C.L;S=1<<bits;y=list(x);s=F(0)
    for g in C.groups:
        I=tuple(j-1 for j in g);j=max(I,key=lambda j:(g0[j],-j))
        for k in I:y[k]=F(int(k==j))
        # lower directional derivative: use signs, not upper endpoint
        s+=sum((y[k]-x[k])*(g0[k]if y[k]>=x[k]else g1[k])for k in I)
    s/=S
    if s<=0:return None
    c=0
    for a,p in zip(R,v):
        b=_sum((u*z for u,z in zip(a[1:],y)),L)+a[0]-p
        t=min(p,p+b)
        if t<=0:raise ArithmeticError("actual whole simplex reserve")
        z=(b/t)**2;guard(L,z);c+=_ceil(z*S)
    c=F(c,S);t=min(F(1),s/c)if c else F(1)
    if t<=0:return None
    z=tuple(a+t*(b-a)for a,b in zip(x,y));guard(L,*z)
    return z if z!=x else None

def _point_lower(C,h,box,bits):
    L=C.L;X=C.theta(h,box);z=0
    for f in C.F:
        p=F(0)
        for e,v in f.terms:
            if not v[0]:continue
            a=v[0]
            for r,c in e:
                for j,n in enumerate(c):
                    if n:a*=rpow(X[r][j],n,L);guard(L,a)
            p+=a;guard(L,p)
        # Certified actual old-reserve lower is independent of
        # coefficient interval width, valid at every simplex point.
        z+=ticks(max(p,f.floor),bits)[0]
    return z

@dataclass(frozen=True)
class Region:
    box:tuple
    upper:int
    point_lower:int
    h:tuple
    tangent_steps:int
    envelope_lower:int
    refusal:object=None

def _region(C,box,h,bits,ln2,threshold,cuts=()):
    L=C.L;G=min((T.upper(box)for T in cuts),default=None)
    if G is not None and G<=threshold:
        return Region(box,G,C.floors,h,0,C.floors,None)
    R,held=C.envelope(box);x=_flat(h);best=None;n=0;refusal=None;last=None
    try:
        # Named evaluation vectors and active gradients. Rational
        # limb/storage costs of the coefficient tape are separate.
        scratch=4*len(R)+8*len(x);L.take(scratch);held+=scratch
        while True:
            try:
                obj,U,v,g0,g1,hv=_head_eval(R,x,C,bits,ln2)
                try:
                    n+=1
                    if best is None or U<best[0]:best=(U,x,obj[0])
                    # If feasible envelope point already beats target,
                    # head optimization cannot exclude this box.
                    if U<=threshold or obj[0]>threshold or U-obj[0]<=1:break
                    y=_fw(R,x,v,g0,g1,C,bits)
                    if y is None:break
                    if last is not None and U>=last[0]and obj[0]<=last[1]:break
                    last=U,obj[0];x=y
                finally:L.release(hv)
            except (Refused,WorkRefused,MemoryError)as e:
                if best is None:raise
                refusal=str(e);break
        h=_unflat(best[1],C)
        try:p=_point_lower(C,h,box,bits)
        except (Refused,WorkRefused,MemoryError)as e:
            # Valid universal source floor, not an actual point fit.
            p=C.floors;refusal=str(e)
        u=best[0] if G is None else min(best[0],G)
        return Region(box,u,p,h,n,best[2],refusal)
    finally:L.release(held)

def _region_cost(R):
    return 8+sum(pbytes((a,b))for a,b in R.box)+sum(pbytes((x,x))for g in R.h for x in g)

def _split_box(B,j):
    l,u=B[j];m=(l+u)/2
    return B[:j]+((l,m),)+B[j+1:],B[:j]+((m,u),)+B[j+1:]

def bound(T,M,*,source_token,old_token,reference,owner_certified=False,
          incumbent_paid_lower=0,previous_upper=None,upper_certified=False,
          affine_rows=None,region_cap=None,stop_on_point=True):
    """Whole source exact *pointwise* upper; hence upper for SAME
    proper fixed-prior Bayesian product. No prior-specific lower
    claimed by a static point. Resource partial retains every open
    region's certified upper and actual full CP fee.
    previous_upper must be a SAME-MODEL UNIVERSAL STATIC upper, NOT
    a tighter Bayesian prefix/cumulative evidence cap.
    region_cap optional actual owner admitted evaluated-region count.
    """
    if not owner_certified or not M.local or type(incumbent_paid_lower)is not int or previous_upper is not None and(not upper_certified or type(previous_upper)is not int)or region_cap is not None and(type(region_cap)is not int or region_cap<1):
        raise ValueError("actual whole-source local likelihood and physical threshold")
    T.bind(M,source_token,old_token,reference);T.check(whole=True)
    L=T.L;bits=T.bits;fee=8*(len(M.wire())-len(M.base))*(1<<bits);tau=fee+incumbent_paid_lower
    # Independent exact full source envelope, may be loose. Previous
    # owner same-law all-map cap can only tighten it.
    if previous_upper is not None:U=previous_upper
    else:
        U=0
        try:
            for f in T.frames:
                p=_sum((v[1]for e,v in f.joint.terms),L);U+=ticks(p,bits)[1]
        except (Refused,WorkRefused,MemoryError)as e:
            return dict(excluded=False,point_open=False,complete=False,upper=None,paid_upper=None,fee=fee,regions=0,open_regions=None,refusal=str(e))
    if U<=tau:return dict(excluded=True,point_open=False,complete=True,upper=U,paid_upper=U-fee,fee=fee,regions=0,open_regions=0,refusal=None)
    C=None;Q=[];cuts=[];qh=0;n=steps=0;point=None;closed_upper=None;refusal=None;open_point=False;initial_U=U;rollback_U=None
    try:
        C=Compiled(T,L,affine_rows);ln2=_ln2lower(bits,L)
        box=((F(0),F(1)),)*len(C.sticks)
        R=_region(C,box,C.h0,bits,ln2,tau);n=1;steps=R.tangent_steps;point=R.point_lower;refusal=R.refusal
        U=min(U,R.upper)
        if R.upper>tau and point<=tau and refusal is None and C.binary:
            t=C.tangent_cut(R.h,box,bits,ln2)
            if t is not None:
                try:cuts.append(t)
                except BaseException:t.close();raise
                a=min(R.upper,t.upper(box))
                R=Region(R.box,a,R.point_lower,R.h,R.tangent_steps,R.envelope_lower,R.refusal)
                U=min(U,a)
        if R.upper<=tau:closed_upper=R.upper
        else:
            a=_region_cost(R);L.take(a);qh+=a;heappush(Q,(-R.upper,n,R))
        if stop_on_point and point>tau:open_point=True
        while Q and not open_point and min(initial_U,-Q[0][0])>tau:
            if refusal is not None:break
            if not C.sticks:refusal="affine head dual not separated";break
            if region_cap is not None and n+2>region_cap:refusal="actual evaluated-region cap";break
            _,_,A=Q[0]
            # Largest actual unresolved stick interval; no bound or
            # exclusion depends on this scheduling heuristic.
            j=max(range(len(A.box)),key=lambda j:A.box[j][1]-A.box[j][0])
            X,Y=_split_box(A.box,j)
            # Parent retained until both child bounds safely completed.
            B=_region(C,X,A.h,bits,ln2,tau,cuts);D=_region(C,Y,A.h,bits,ln2,tau,cuts)
            # Pre-admit both child records even if one later prunes.
            # If any allocation/queue mutation fails, retain previous
            # WHOLE cover upper, never recompute from a partial heap.
            a=_region_cost(B)+_region_cost(D);L.take(a);qh+=a
            rollback_U=U
            heappop(Q);n0=n;n+=2;steps+=B.tangent_steps+D.tangent_steps
            for k,R in enumerate((B,D)):
                p=R.point_lower;point=max(point,p)
                # Parent upper also applies individually to children.
                if R.upper>A.upper:R=Region(R.box,A.upper,R.point_lower,R.h,R.tangent_steps,R.envelope_lower,R.refusal)
                if R.upper<=tau:
                    closed_upper=R.upper if closed_upper is None else max(closed_upper,R.upper)
                    a=_region_cost(R);L.release(a);qh-=a
                else:heappush(Q,(-R.upper,n0+k+1,R))
                if R.refusal is not None:refusal=R.refusal
            a=_region_cost(A);L.release(a);qh-=a
            rollback_U=None
            V=[]
            if closed_upper is not None:V.append(closed_upper)
            if Q:V.append(-Q[0][0])
            if V:U=min(initial_U,max(V))
            if stop_on_point and point>tau:open_point=True
        # Entire disjoint cover: pruned regions + current open regions.
        V=[]
        if closed_upper is not None:V.append(closed_upper)
        if Q:V.append(-Q[0][0])
        if V:U=min(initial_U,max(V))
        if point is not None and point>U:raise ArithmeticError("actual point lower exceeds certified all-static upper")
    except (Refused,WorkRefused,MemoryError)as e:refusal=str(e)
    finally:
        V=[]
        if closed_upper is not None:V.append(closed_upper)
        if Q:V.append(-Q[0][0])
        if rollback_U is not None:U=rollback_U
        elif V:U=min(initial_U,max(V))
        L.release(qh)
        info=None if C is None else dict(affine_rows=C.H,nonlinear_rows=C.N,stick_dimensions=len(C.sticks),binary_bernstein=C.binary,actual_row_degrees=C.degrees,compiled_named=C.held)
        for t in cuts:t.close()
        if C is not None:C.close()
    open_point=point is not None and point>tau
    return dict(excluded=U<=tau,point_open=open_point,complete=U<=tau or open_point,
                upper=U,paid_upper=U-fee,fee=fee,point_lower=point,
                point_paid_lower=None if point is None else point-fee,
                regions=n,open_regions=None if rollback_U is not None else len(Q),cover_rollback=rollback_U is not None,tangent_steps=steps,global_aggregate_cuts=len(cuts),geometry=info,
                refusal=refusal,named=L.receipt())
