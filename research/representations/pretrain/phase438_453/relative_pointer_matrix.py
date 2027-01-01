"""Complete witnessed pointer-column convex learner, exact source bounds.

Each column is one actual proper START transport expert (uniform,
query-linked shift, or no-query uniform-context shift), same fixed
geometric length law and outer old reserve. Actual source relative
target R_i(theta)=sum_k theta_k(1+D_ik), theta proper simplex.
No-hit columns pointwise dominated by uniform; ALL witnessed columns
retained even if their neutral derivative was negative.

Build directed packed int64 contrast matrix once from actual RPT1
geometry, positive hit differences and negative VALID intervals
(including all misses). Native exact positive gradients on actual
integer ticket point. Euler theta·grad=N, global concavity tangent.
Numerical active-face pairwise FW is PROPOSAL, exact directed full CP
point and all-column upper sole authority; full decoded replay required.
No arbitrary offset grid or dense target-by-symbol feature expansion.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from math import gcd,ceil,log,isfinite
from functools import reduce
from time import monotonic
from relative_pointer_packet import Packet,Budget,Refusal,nat,up
from predictive_state_operations import ticks

@dataclass(frozen=True,order=True)
class Column:
    kind:int # uniform0, linked1, detached always2
    offset:int
    def __post_init__(self):
        if type(self.kind)is not int or self.kind not in(0,1,2)or type(self.offset)is not int or self.kind==0 and self.offset:raise ValueError("actual proper physical pointer operation column")

def roster(X):
    """Exact source witnessed domain only (no-hit dominated). X
    actual acquire receipt, complete source owner must bind it."""
    if X.get("complete")is not True:raise ValueError("actual complete source direction menu")
    D=X["directions"]
    return (Column(0,0),)+tuple(sorted({Column(k,d.offset)for k,name in((1,"linked"),(2,"detached"))for d in D[name]}))

def primitive(row):
    D={}
    for k,w in row:
        if not nat(k)or not nat(w):raise ValueError("actual nonnegative integer expert ticket")
        if w:D[k]=D.get(k,0)+w
    if not D:raise ValueError("actual nonempty proper ticket row")
    g=reduce(gcd,D.values());return tuple((k,w//g)for k,w in sorted(D.items()))

class Matrix:
    def __init__(self,P,B,columns,bits,source_token,old_token,*,paths=None,owner_certified=False):
        import numpy as np
        if owner_certified is not True or not isinstance(P,Packet)or source_token is None or old_token is None or not nat(bits)or not 0<bits<63:raise ValueError("actual packed directed full source")
        self.P=P;self.B=B;self.columns=tuple(columns);self.bits=bits;self.S=1<<bits;self.n=P.frames;self.k=len(self.columns);self.source=source_token;self.old=old_token;self.floors=[];self.valid=False;self.cells=0
        if not self.columns or self.columns[0]!=Column(0,0)or tuple(sorted(set(self.columns)))!=self.columns or any(not isinstance(c,Column)for c in self.columns):raise ValueError("actual unique complete witnessed expert bank")
        if paths is not None and(type(paths)is not tuple or len(paths)!=2 or paths[0]==paths[1]):raise ValueError("actual optional private matrix packets")
        try:
            cells=2*self.n*self.k+self.n;B.take(cells);self.cells=cells
            self.lo=np.empty((self.n,self.k),dtype='<i8')if paths is None else np.memmap(paths[0],dtype='<i8',mode='w+',shape=(self.n,self.k))
            self.hi=np.empty((self.n,self.k),dtype='<i8')if paths is None else np.memmap(paths[1],dtype='<i8',mode='w+',shape=(self.n,self.k))
            L=[(j,c.offset)for j,c in enumerate(self.columns)if c.kind==1];D=[(j,c.offset)for j,c in enumerate(self.columns)if c.kind==2]
            for i,r in enumerate(P.rows(B)):
                self.floors.append(r.reserve);self.lo[i,:]=0;self.hi[i,:]=0;B.charge(self.k)
                a,b=r.w
                if not b or not r.hit_num:continue
                T=r.hit_num;S=P.S;G=self.S;rf=(G*(r.reserve.numerator-r.reserve.denominator))//r.reserve.denominator
                def write(j,l,h,den):
                    # l/h signed numerator over den BEFORE copy w.
                    x=min(l*a,l*b,h*a,h*b);y=max(l*a,l*b,h*a,h*b);q=den*S;B.check(G*x,G*y,q)
                    u=max(-G,(G*x)//q,rf);v=up(G*y,q)
                    if not -(1<<63)<=u<=v<1<<63:raise Refusal("actual packed contrast width")
                    self.lo[i,j]=u;self.hi[i,j]=v
                if r.anchors and L:
                    V=defaultdict(lambda:[0,0]);H=defaultdict(lambda:[0,0])
                    for f,j,l,h in r.anchors:
                        B.charge();z=V[-j];z[0]+=l;z[1]+=h;z=V[r.lengths[f]-j+1];z[0]-=l;z[1]-=h
                        for p,m in r.by_field.get(f,()):
                            B.charge();z=H[p-j];z[0]+=l*m;z[1]+=h*m
                    J=iter(sorted(V.items()));z=next(J,None);vl=vh=0
                    for j,d in L:
                        while z is not None and z[0]<=d:
                            x,y=z[1];vl+=x;vh+=y;z=next(J,None)
                        if not 0<=vl<=vh:raise AssertionError("actual nonnegative causal valid mass")
                        x,y=H.get(d,(0,0));write(j,x-T*min(S,vh),y-T*vl,S*T)
                if D:
                    if r.domain is None:raise ValueError("actual fixed no-query context domain")
                    N=sum(r.lengths[f]+1 for f in r.domain)
                    if N:
                        H=defaultdict(int)
                        for f in r.domain:
                            n=r.lengths[f]
                            for p,m in r.by_field.get(f,()):B.charge();H[p-n]+=m;H[p+1]-=m
                        J=iter(sorted(H.items()));z=next(J,None);h=0
                        for j,d in D:
                            while z is not None and z[0]<=d:h+=z[1];z=next(J,None)
                            v=sum(max(0,r.lengths[f]+1-abs(d))for f in r.domain)
                            write(j,h-T*v,h-T*v,N*T)
            if len(self.floors)!=self.n:raise ValueError("actual complete source matrix rows")
            for X in(self.lo,self.hi):
                if isinstance(X,np.memmap):X.flush()
            self.valid=True
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.lo=self.hi=None;self.floors.clear()
        if self.cells:self.B.release(self.cells);self.cells=0
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def ready(self):
        if not self.valid:raise ValueError("actual live immutable pointer matrix")
    def raw(self,row,bits):
        self.ready();R=primitive(row);T=sum(w for k,w in R);S=self.S;lo=hi=0
        if any(k>=self.k for k,w in R):raise ValueError("actual physical expert row")
        for i in range(self.n):
            self.B.charge(len(R));a=sum(w*(S+int(self.lo[i,k]))for k,w in R);b=sum(w*(S+int(self.hi[i,k]))for k,w in R)
            x=max(F(a,S*T),self.floors[i]);y=F(b,S*T)
            if not 0<x<=y:raise Refusal("actual positive target reserve unresolved")
            lo+=ticks(x,bits)[0];hi+=ticks(y,bits)[1]
        return lo,hi
    def numeric(self,support,current):
        """Active-face numerical pairwise exchange. No proof from
        floating point. Actual physical byte rounding resolution."""
        import numpy as np
        self.ready();J=tuple(sorted(set(support)));m=len(J);N=self.n
        if not J or any(k>=self.k for k in J):raise ValueError("actual active physical column set")
        H=4*N*m+10*N+4*m;self.B.take(H)
        try:
            A=(self.lo[:,J].astype(np.float64)+self.hi[:,J].astype(np.float64))/(2*self.S)+1.
            A=np.maximum(0.,A);D=dict(current);p=np.asarray([float(D.get(k,0))for k in J])
            if not p.sum():p[:]=1. # optimization start, not a prior
            p/=p.sum();R=A@p
            if np.any(R<=0):
                if 0 not in J:raise Refusal("numeric active reserve unresolved")
                p[:]=0;p[J.index(0)]=1.;R=A@p
            # Ticket rounding loss bound <8 bits from exact numeric
            # point after F normalization; actual CP repriced.
            target=1+3*N*m//16
            while True:
                self.B.charge(N*m);g=A.T@(1/R)
                if not np.all(np.isfinite(g)):break
                k=int(np.argmax(g));I=np.flatnonzero(p>0)
                j=int(I[np.argmin(g[I])]);gap=float(g[k]-N)
                if gap<=8*log(2.)or k==j:break
                v=A[:,k]-A[:,j];l,h=0.,float(p[j])
                def der(x):
                    self.B.charge(N);z=R+x*v
                    if np.any(z<=0):return -float('inf')
                    return float(np.sum(v/z))
                if der(h)>=0:t=h
                else:
                    while h-l>1/max(1,target):
                        q=(l+h)/2
                        if q==l or q==h:break
                        z=der(q)
                        if not isfinite(z)or z<0:h=q
                        else:l=q
                    t=(l+h)/2
                if not t or np.any(R+t*v<=0):break
                old=p.copy();p[j]-=t;p[k]+=t;p=np.maximum(0.,p);p/=p.sum();R=A@p
                if np.array_equal(p,old)or np.any(R<=0):p=old;break
            q=[F(float(x))for x in p];s=sum(q,F(0));q=[x/s for x in q]
            V={target};d=127
            while d<target:self.B.charge();V.add(d);d=128*(d+1)-1
            out={primitive((k,ceil(n*x))for k,x in zip(J,q)if x)for n in V}
            if any(D.get(k,0)for k in J):out.add(primitive((k,D.get(k,0))for k in J))
            return tuple(sorted(out))
        finally:self.B.release(H)

class NativeGradient:
    """Exact native uint128 positive tangent path; no silent float
    fallback. A pure expert rounded lower may need interior ticket
    point for tangent (still global U including pure endpoints)."""
    def __init__(self,path):
        import ctypes as C
        self.C=C;self.lib=C.CDLL(str(path));f=self.lib.rpt_simplex_gradient;U=C.c_uint64;I=C.c_int64
        f.restype=C.c_int;f.argtypes=[C.POINTER(I),C.POINTER(I),U,U,U,C.POINTER(U),C.POINTER(U),U,U,C.c_double,C.POINTER(U),C.POINTER(U)];self.f=f
    def grad(self,M,row):
        import numpy as np
        M.ready();R=primitive(row);C=self.C;U=C.c_uint64;I=C.c_int64;G=1<<(3*M.n+1).bit_length()
        if G>=1<<64 or any(w>=1<<64 for k,w in R)or sum(w for k,w in R)>=1<<64:raise Refusal("actual native ticket/gradient width")
        M.B.charge(M.n*(M.k+len(R)));M.B.take(4*M.k+2*len(R))
        try:
            J=np.asarray([k for k,w in R],dtype=np.uint64);T=np.asarray([w for k,w in R],dtype=np.uint64);a=np.zeros(M.k,dtype=np.uint64);b=np.zeros(M.k,dtype=np.uint64)
            if not M.lo.flags.c_contiguous or not M.hi.flags.c_contiguous:raise ValueError("actual contiguous matrix ABI")
            rc=self.f(M.lo.ctypes.data_as(C.POINTER(I)),M.hi.ctypes.data_as(C.POINTER(I)),M.n,M.k,M.S,J.ctypes.data_as(C.POINTER(U)),T.ctypes.data_as(C.POINTER(U)),len(R),G,max(0.,M.B.end-monotonic()),a.ctypes.data_as(C.POINTER(U)),b.ctypes.data_as(C.POINTER(U)))
            if rc==2:return None
            if rc==1:raise Refusal("actual native gradient deadline")
            if rc:raise ValueError("actual native matrix/row ABI")
            return G,tuple(map(int,a)),tuple(map(int,b))
        finally:M.B.release(4*M.k+2*len(R))

@dataclass(frozen=True)
class Point:
    row:tuple
    raw:tuple
    fee:int
    paid:tuple
    cp:object

class Solver:
    """Actual column generation with exact all-column tangent.
    Price callback full actual physical CP (and state if any), not
    estimated support count. floor(S) MUST lower every NONNEUTRAL
    candidate fee on ANY subset of S (since numeric may drop rows);
    always 0 is safe for nonnegative extension. One new best paid-potential column per
    step, active-face numeric fit + actual ticket and removal offers.
    Stalled finite proposal is OPEN, not all physical optimum proof.
    """
    def __init__(self,M,native,allowed,bits,price,floor,min_fee,*,owner_certified=False):
        if owner_certified is not True or not isinstance(M,Matrix)or not isinstance(native,NativeGradient)or not nat(bits)or not callable(price)or not callable(floor)or not nat(min_fee):raise ValueError("actual complete source/physical expert selection")
        self.M=M;self.N=native;self.allowed=tuple(sorted(set(allowed)));self.bits=bits;self.S=1<<bits;self.price=price;self.floor=floor;self.min_fee=min_fee;self.points={};self.U=None;self.cells=0
        if not self.allowed or self.allowed[0]!=0 or any(k>=M.k for k in self.allowed):raise ValueError("actual complete proper allowed column scope")
    def close(self):
        self.points.clear();self.M.B.release(self.cells);self.cells=0
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def point(self,row):
        R=primitive(row);p=self.points.get(R)
        if p is not None:return p
        if any(k not in self.allowed for k,w in R):raise ValueError("actual physically admitted column")
        c=self.price(tuple((self.M.columns[k],w)for k,w in R))
        if c is None:return None
        cp,fee=c
        if type(fee)is not int or type(cp)is not bytes:raise ValueError("actual full CP bytes and state incremental bits")
        a,b=self.M.raw(R,self.bits);p=Point(R,(a,b),fee,(a-fee*self.S,b-fee*self.S),cp);n=6+2*len(R)+(len(cp)+7)//8;self.M.B.take(n);self.cells+=n;self.points[R]=p;return p
    def tangent(self,p):
        R=p.row;X=self.N.grad(self.M,R)
        if X is None:
            # A legal nearby interior point with one positive uniform
            # ticket suffices for a safe global tangent; not acceptance.
            if any(k==0 for k,w in R):raise Refusal("actual native derivative width")
            R=primitive(((0,1),)+R);X=self.N.grad(self.M,R)
            if X is None:raise Refusal("actual positive native tangent fallback refused")
            raw=self.M.raw(R,self.bits)
        else:raw=p.raw
        G,a,b=X
        def bound(J):
            gap=max(0,max(b[k]for k in J)-self.M.n*G)
            return raw[1]+up(3*gap*self.S,2*G)
        U=bound(self.allowed);self.U=U if self.U is None else min(self.U,U)
        return G,a,b,bound
    def active(self,S,current):
        B=None
        for r in self.M.numeric(S,current):
            p=self.point(r)
            if p is not None and(B is None or p.paid[0]>B.paid[0]):B=p
        return B
    def run(self,initial=((0,1),)):
        base=self.point(((0,1),));best=self.point(initial)
        if base is None:raise ValueError("actual neutral physical checkpoint")
        if best is None or best.paid[0]<=base.paid[1]:best=base
        rounds=0;reason=None;history=[]
        try:
            while True:
                self.M.B.charge();G,a,b,bound=self.tangent(best);S={k for k,w in best.row};S.add(0)
                if self.U-self.min_fee*self.S<=best.paid[0]:reason="whole active family paid upper";break
                # Actual support-specific physical lower bound owner
                # independently certifies. No inferred byte savings.
                J=[]
                for k in self.allowed:
                    if k in S:continue
                    self.M.B.charge();V=tuple(sorted(S|{k}));f=self.floor(tuple(self.M.columns[j]for j in V))
                    if not nat(f):raise ValueError("actual support physical fee floor")
                    u=bound(V)-f*self.S
                    if u>best.paid[0]:J.append((u,a[k],-f,-k,k,V))
                # Strongest actual paid-potential structural addition.
                # If no new paid direction, still try support removal.
                q=None;chosen=None
                if J:
                    _,_,_,_,chosen,V=max(J);q=self.active(V,best.row)
                W=S|({chosen}if chosen is not None else set())
                # Actual one-column removal/refit is an exchange,
                # not arbitrary masks. Score full physical row.
                for j in sorted(W-{0}):
                    V=tuple(sorted(W-{j}));f=self.floor(tuple(self.M.columns[k]for k in V))
                    if not nat(f):raise ValueError("actual support physical fee floor")
                    if bound(V)-f*self.S<=best.paid[0]:continue
                    p=self.active(V,best.row)
                    if p is not None and(q is None or p.paid[0]>q.paid[0]):q=p
                rounds+=1
                history.append(dict(chosen=chosen,old_paid=best.paid[0],proposal=None if q is None else q.paid[0],raw_upper=self.U))
                if q is None or q.paid[0]<=best.paid[1]:reason="finite structural proposal not robustly better; all-rate gap remains";break
                best=q
        except Refusal as e:reason=str(e)
        return dict(best=best,raw_upper=self.U,active_paid_upper=None if self.U is None else self.U-self.min_fee*self.S,rounds=rounds,history=tuple(history),reason=reason,points=len(self.points),scope="all witnessed shared proper transport simplex U, finite physical column/exchange proposals only")

