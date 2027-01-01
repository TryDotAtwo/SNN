"""Reusable exact amplitude-bin proper head envelope.

For same observed literal y and inverses h_i=1/B_i>0,
  n log(a+g H) <= sum log(a+g h_i) <= n log(a+g A),
with H harmonic, A arithmetic. Upper Jensen in h; lower Jensen of
convex log(a+g exp(x)) in x=ln h and H<=geometric mean. This
holds for EVERY nonnegative proper row, including boundary limits.
Directed Hlo=n/sum(1/hlo) (upper reciprocal sum) and Ahi=sum(hhi)/n
give a positive directed envelope. Uniform objective error <=
n log(Ahi/Hlo), attained as reserve approaches zero in the envelope.
Tangent must be of the UPPER envelope itself (not actual gradient).
All model acceptance needs actual independent complete native/source
point and physical CP, never numeric KKT or a surrogate alone.

Choose minimal inverse mantissa prefix k from actual N and physical
decision resolution b: Kantorovich A/H <= (m+M)^2/(4mM).
Within dyadic exponent/prefix cell M/m <= 1+2^-k, so total gap
<= N * 3/(8*2^(2k)) bits using ln2>=2/3. Directed source uncertainty
can enlarge cells; actual aggregate always certifies its own gap.
Resource selector compares actual bin geometry to actual direct
occurrence work; direct general sparse head fallback remains.
"""
import ctypes as C
from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil,isfinite,log
from array import array
from time import perf_counter
from sparse_relative_heads_native import U,I,U16,U32,D,R,Result,logdy,grid,Native
from sparse_relative_heads import _normalize
from predictive_state_operations import ln2_ticks
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from prequential_group_evidence import REFUSALS


class BinRec(C.Structure):_fields_=[('n',U),('y',U),('h',R)]
assert C.sizeof(BinRec)==48


def prefix_bits(N,resolution=8):
    if type(N)is not int or N<1 or type(resolution)is not int or resolution<1:raise ValueError('actual positive source and physical bit resolution')
    k=0
    while 3*N>8*resolution*(1<<(2*k)):
        k+=1
        if k>63:return 63 # actual mantissa limit; exact gap authority
    return k


def deadline(P):
    E=[getattr(x,k,None)for x in(P.W,P.L)for k in('end','deadline')];E=[x for x in E if x is not None]
    if not E:raise Refused('actual amplitude-bin deadline')
    d=min(E)-perf_counter()
    if d<=0:raise Refused('actual remaining amplitude-bin work')
    return d


@dataclass(frozen=True)
class Envelope:
    row:object
    raw:tuple
    upper:int
    gap:int
    bins:int
    events:int
    # This is not an actual raw point. Actual Group.point required.


class Binned:
    """Borrow complete actual PackedSource. Reusable input-only bins,
    per-occurrence uint32 IDs; no source text or target labels beyond
    actual next raw byte/STOP y. Owner explicitly binds same P.
    """
    def __init__(self,P,lib,*,resolution=8,owner_certified=False):
        import numpy as np
        if owner_certified is not True or not P.valid or not hasattr(P,'native_buffers'):raise ValueError('actual complete packed amplitude source')
        self.P=P;self.A=Arena(P.L);self.ids=None;self.k=prefix_bits(P.N,resolution);self.resolution=resolution;self.lib=C.CDLL(str(lib))
        self.profile=self.lib.srh_bin_indexed;self.profile.argtypes=[C.POINTER(U16),C.POINTER(R),U,C.POINTER(U32),U,C.POINTER(U32),U,C.c_double,C.POINTER(BinRec),C.POINTER(D)];self.profile.restype=C.c_int
        self.point=self.lib.srh_bin_point;self.point.argtypes=[C.POINTER(BinRec),U,U,C.POINTER(U),C.c_double,C.POINTER(Result)];self.point.restype=C.c_int
        H=Arena(P.L)
        try:
            self.A.add(P.N);H.add(8*P.N);P.W.charge(P.N*P.N.bit_length(),kind='actual reusable inverse-amplitude bin sorting')
            K=np.empty(P.N,dtype=[('y','<u2'),('e','<i8'),('m','<u8')]);K['y']=P.y;K['e']=P.inv['el'];K['m']=P.inv['ml']>>(63-self.k)
            U0,J=np.unique(K,return_inverse=True);self.bins=len(U0)
            if self.bins>=1<<32:raise Refused('actual amplitude-bin index width')
            self.ids=J.astype('<u4',copy=False)
        except BaseException:self.close();raise
        finally:H.close()
    def close(self):self.ids=None;self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def group(self,G):
        if self.ids is None or G.P is not self.P:raise ValueError('actual same amplitude source/group')
        return GroupBins(self,G)


class GroupBins:
    def __init__(self,B,G):
        import numpy as np
        P=self.P=B.P;self.B=B;self.G=G;self.A=Arena(P.L);self.rows=None;self.M=0;self.N=G.N;self.upper=None;self.points={}
        if not isinstance(G.I,array)or G.I.typecode!='I'or G.I.itemsize!=4:raise Refused('actual packed source subset width')
        H=Arena(P.L)
        try:
            H.add(4*self.N);P.W.charge(self.N*self.N.bit_length(),kind='actual candidate group amplitude-bin incidence')
            X=B.ids[np.frombuffer(G.I,dtype='<u4')];K,J=np.unique(X,return_inverse=True);J=J.astype('<u4',copy=False);self.M=len(K)
            # If no compression, same native direct route has strictly
            # less preparation and one observed event per numeric row.
            if self.M>=self.N:raise Refused('amplitude geometry no source compression')
            self.A.add(6*self.M);self.rows=(BinRec*self.M)();y,h=P.native_buffers();idx=(U32*self.N).from_buffer(G.I);Z=D()
            P.W.charge(2*self.N+self.M,kind='actual harmonic/arithmetic bin sufficient moments')
            if B.profile(y,h,P.N,idx,self.N,J.ctypes.data_as(C.POINTER(U32)),self.M,deadline(P),self.rows,C.byref(Z)):raise Refused('actual complete native amplitude profile unavailable')
            self.gap=max(0,logdy(Z,P.bits,True));self.power_work=sum(int(q.n).bit_length()for q in self.rows)
        except BaseException:self.close();raise
        finally:H.close()
    def close(self):self.rows=None;self.points.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def numeric(self,support=None):
        import numpy as np
        H=Arena(self.P.L);M=self.M
        try:
            H.add(12*M+12*257)
            Y=np.fromiter((q.y for q in self.rows),dtype=np.int64,count=M)
            W=np.fromiter((q.n for q in self.rows),dtype=np.float64,count=M)
            m=np.fromiter((q.h.hi.m for q in self.rows),dtype=np.float64,count=M)
            e=np.fromiter((q.h.hi.e for q in self.rows),dtype=np.int64,count=M)
            B=np.clip(np.ldexp(1/m,-np.clip(e,-1023,1074)),np.nextafter(0.,1.),1.)
            return _fit_numeric(self.P,Y,B,W,self.N,support)
        finally:H.close()
    def envelope(self,row):
        if self.rows is None:raise ValueError('actual retained amplitude group')
        if row in self.points:return self.points[row]
        if row.total>=1<<64:raise Refused('actual uint64 amplitude row ticket total')
        P=self.P;S=P.S;H=Arena(P.L);H.add(2100)
        try:
            a=(U*257)();r=Result()
            for y,n in row.extra:a[y]=n
            P.W.charge(self.M+self.power_work,kind='actual weighted upper envelope likelihood/tangent')
            if self.B.point(self.rows,self.M,row.reserve,a,deadline(P),C.byref(r))or r.n!=self.N:raise Refused('actual complete weighted amplitude envelope unavailable')
            lo=logdy(r.ratio.lo,P.bits,False);hi=logdy(r.ratio.hi,P.bits,True)
            g=max(grid(x.hi,P.bits,True,P.L)for x in r.gradient)-self.N*S
            u=hi+ceil(F(max(0,g)*S,ln2_ticks(P.bits)[0]))
            z=Envelope(row,(lo,hi),u,self.gap,self.M,self.N);self.A.add(8);self.points[row]=z;self.upper=u if self.upper is None else min(self.upper,u);return z
        finally:H.close()
    def proposals(self):
        p=self.numeric();return tuple(self.envelope(r)for r in self.G.quantize(p))


def _fit_numeric(P,Y,B,W,N,support):
    """Weighted source KKT proposal for surrogate arithmetic means.
    Same proper reserve simplex and Euler multiplier N (total
    original observations, not number of bins). Numeric only.
    """
    import numpy as np
    n=np.bincount(Y,weights=W,minlength=257);obs=n>0;A=obs.copy();q0=n/N
    if support is not None:A&=np.asarray([j in support for j in range(257)])
    if not np.any(A):return F(1),()
    with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
        J=np.bincount(Y,weights=W/B,minlength=257);mean=np.bincount(Y,weights=W*B,minlength=257)
    if np.max(J[A])<=N:return F(1),()
    if np.all(A[obs])and float(np.sum(mean[obs]/n[obs]))<=1:return _normalize((F(0),tuple((j,F(float(x)))for j,x in enumerate(q0)if x)))
    K=int(np.count_nonzero(A))+1;D=1+3*N*K//16;tol=1/max(1,D*K);mx=np.zeros(257);np.maximum.at(mx,Y,B)
    def solve(a):
        l=np.maximum(0.,q0-a*mx);h=q0.copy();l[~A]=0;h[~A]=0
        with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
            active=A&(np.bincount(Y,weights=W/(a*B),minlength=257)>N)
        l[~active]=0;h[~active]=0;g=(l+h)/2
        while float(np.max(h-l))>tol:
            P.W.charge(len(Y),kind='actual weighted sparse KKT inner proposal')
            z=g[Y]+a*B
            with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                v=np.bincount(Y,weights=W/z,minlength=257);d=np.bincount(Y,weights=W/(z*z),minlength=257)
            yes=(v>N)&active;l=np.where(yes,g,l);h=np.where(active&~yes,g,h)
            if np.all(np.abs(v[active]-N)<=8*log(2)):return g
            with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                x=g+(v-N)/d
            left=l+(h-l)/4;right=h-(h-l)/4;m=(l+h)/2;x=np.where(active&(x>left)&(x<right)&np.isfinite(x),x,m)
            if np.all(x==g):break
            g=x
        return (l+h)/2
    l=0.;h=1.;best=None
    while h-l>1/max(1,D):
        a=(l+h)/2;g=solve(a);phi=a+float(np.sum(g))-1
        if not isfinite(phi)or 1+phi<=0:raise Refused('actual weighted KKT proposal unresolved')
        if phi>0:h=a
        else:l=a
        P.W.charge(len(Y),kind='actual weighted sparse KKT outer proposal')
        z0=a/(1+phi);q=g/(1+phi);z=z0*B+q[Y]
        with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
            d0=float(np.sum(W*B/z));d=np.bincount(Y,weights=W/z,minlength=257);v=float(np.sum(W*(np.log(z)-np.log(B))))
        if isfinite(v)and (best is None or v>best[0]):best=v,z0,q.copy()
        gap=max(d0,float(np.max(d[A])))-N
        if isfinite(gap)and gap<=8*log(2):break
    if best is None:raise Refused('actual weighted sparse KKT proposal unresolved')
    _,a,g=best;return _normalize((F(float(a)),tuple((j,F(float(x)))for j,x in enumerate(g)if x>0)))


class Fit:
    """Source-owned adaptive amplitude screen + actual exact points.
    The same complete occurrence subset caches one envelope proposal
    chart; actual physical row placement is always priced separately.
    If the aggregate all-rate upper cannot beat required, no actual
    score on newly proposed rows. Otherwise exact native/source point
    on only finite row proposals, with actual paid whole checkpoint.
    Refused optional compression uses the exact existing sparse route
    if remaining named/time/resource envelope admits it.
    """
    def __init__(self,P,lib,*,resolution=8,owner_certified=False):
        from sparse_relative_heads import ColorPanel
        self.P=P;self.C=ColorPanel(P);self.native=Native(lib);self.A=Arena(P.L);self.cache={};self.B=None;self.reason=None
        try:self.B=Binned(P,lib,resolution=resolution,owner_certified=owner_certified)
        except REFUSALS as e:self.reason=str(e)
    def close(self):
        self.cache.clear();self.A.close()
        if self.B is not None:self.B.close()
        self.C.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def _prepare(self,j):
        G=self.C.groups[j]
        if j in self.cache:return self.cache[j]
        if self.B is not None:
            try:
                with self.B.group(G)as H:
                    E=H.proposals();U=H.upper
                    if U is None:raise Refused('actual complete amplitude point menu')
                    G.upper=U if G.upper is None else min(U,G.upper)
                    R=dict(rows=tuple(x.row for x in E),envelopes=E,upper=G.upper,bins=H.M,events=G.N,gap=H.gap,route='amplitude')
                    self.A.add(5+12*len(E));self.cache[j]=R;return R
            except REFUSALS as e:
                # Only optional compression abandoned. Actual direct
                # Group.fit still must pass all remaining resources.
                reason=str(e)
        else:reason=self.reason
        V=G.fit(self.native)if not G.fitted else tuple(G.points.values())
        R=dict(rows=tuple(x.row for x in V),envelopes=(),upper=G.upper,bins=G.N,events=G.N,gap=0,route='direct',reason=reason)
        self.A.add(5+len(V));self.cache[j]=R;return R
    def fit(self,M,colors,*,required=0,physical=None,owner_certified=False,refit_sparse=False):
        from sparse_relative_heads import _price
        if type(required)is not int:raise ValueError('actual paid incumbent grid ticks')
        A=self.C.ownership(M,colors,owner_certified=owner_certified);P=self.P;S=P.S;V={k:self._prepare(j)for k,j in A.items()}
        U=sum(self.C.groups[j].upper for j in A.values());fee=8*S*(len(M.wire())-len(M.old));paid=U-fee
        stats=dict(groups=len(A),bins=sum(x['bins']for x in V.values()),events=P.N,uniform_gap=sum(x['gap']for x in V.values()),routes=tuple(x['route']for x in V.values()))
        if paid<=required or physical is not None and len(M.wire())>physical:return dict(best=None,upper=U,paid_upper=paid,physical_fee_lower=fee,excluded=True,complete=True,offers=(),amplitude=stats)
        R={}
        for k,j in A.items():
            G=self.C.groups[j];x=V[k];Q=[]
            for r in x['rows']:
                q=self.native.point(G,r);Q.append(q)
            for e in x['envelopes']:
                q=G.points[e.row]
                if q.raw[1]<e.raw[0]or q.raw[0]>e.raw[1]:raise ArithmeticError('actual source contradicts amplitude enclosure')
            # Actual deletion proposal uses exact full source row
            # point/drop, never harmonic surrogate loss.
            for q in tuple(Q):
                r,_=G.sparse(q)
                if r==q.row:continue
                Q.append(self.native.point(G,r))
                if refit_sparse and r.extra:
                    p=G.numeric(tuple(y for y,n in r.extra));Q.extend(self.native.point(G,z)for z in G.quantize(p))
            R[k]=tuple({x.row:x for x in Q}.values())
        U=sum(self.C.groups[j].upper for j in A.values())
        x=_price(M,R,U,S,physical);return dict(x,excluded=False,complete=True,amplitude=stats)
