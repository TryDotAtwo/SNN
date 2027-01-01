"""Reusable exact structural head U over arbitrary new color programs.

Reference proper p_i may VARY per event. Concavity of actual f_i(p)
and Euler p_i·∇f_i=1 imply for ANY deterministic candidate group G
   Σ_i f_i(q_G) ≤ Σ_i f_i(p_i)+ max_k Σ_i grad_ik − |G|.
Only reserve and observed literal derivatives nonzero per event.
Thus one actual reference gradient packet scores all future content/
operation state partitions without repeated fitting. Strongest old
target identity fixed. Signed negative group gap is valid (merging
different reference rows can lose expressivity). Full CP fee external.
"""
import ctypes as C
from fractions import Fraction as F
from math import ceil
from time import perf_counter
from collections import defaultdict
from sparse_relative_heads_native import U,I,U16,U32,R,logdy,grid
from predictive_state_operations import ticks,ln2_ticks
from latent_rule_provenance import Arena
from joint_latent_parse import Refused


class Grad(C.Structure):_fields_=[('reserve',R),('literal',R)]
class Aggregate(C.Structure):_fields_=[('n',U),('g',R*258)]
assert C.sizeof(Grad)==64 and C.sizeof(Aggregate)==8264


def _deadline(P):
    A=[getattr(x,k,None)for x in(P.W,P.L)for k in('end','deadline')];A=[x for x in A if x is not None]
    if not A:raise Refused('actual source tangent deadline required')
    t=min(A)-perf_counter()
    if t<=0:raise Refused('actual remaining source tangent time')
    return t


def _colors(P,raw):
    import numpy as np
    if len(raw)!=4*P.N:raise ValueError('actual complete color source extent')
    P.W.charge(P.N*P.N.bit_length(),kind='actual complete color sorting geometry')
    A=np.frombuffer(raw,dtype='<u4');K,J=np.unique(A,return_inverse=True);J=J.astype('<u4',copy=False)
    return K,J


class Packet:
    """Actual own immutable reference gradient packet. Prepare only
    when multiple structural proposals warrant 64*N retained bytes
    and complete named/resource admission. Caller owns physical AS.
    """
    def __init__(self,P,M,colors,lib,*,owner_certified=False):
        import numpy as np
        from bisect import bisect_right
        if owner_certified is not True or not P.valid or M.mode!=0:raise ValueError('actual complete deterministic reference/source binding')
        self.P=P;self.M=M;self.cp=M.wire();self.reference_colors=colors if type(colors)is bytes else bytes(colors);self.source_token=P.source_token;self.old_token=P.old_token;self.A=Arena(P.L);self.lib=C.CDLL(str(lib));self.data=None
        self.fn=self.lib.srh_tangent_packet;self.fn.argtypes=[C.POINTER(U16),C.POINTER(R),C.POINTER(U32),U,U,C.POINTER(U),C.c_double,C.POINTER(Grad),C.POINTER(R)];self.fn.restype=C.c_int
        self.ag=self.lib.srh_tangent_colors;self.ag.argtypes=[C.POINTER(U16),C.POINTER(Grad),C.POINTER(U32),U,U,C.c_double,C.POINTER(Aggregate)];self.ag.restype=C.c_int
        H=Arena(P.L)
        try:
            self.A.add(9*P.N);H.add(5*P.N);K,J=_colors(P,self.reference_colors);G=len(K);H.add(259*G);Z=(U*(258*G))();O=[];q=0
            for t in M.types:O.append(q);q+=t.dim
            if any(int(k)>=q for k in K):raise ValueError('actual reference typed source color')
            for j,k in enumerate(map(int,K)):
                t=bisect_right(O,k)-1;h=M.heads[t];r=dict(h.rows).get(k-O[t],h.default)
                if r.total>=1<<64:raise Refused('actual uint64 source reference tickets')
                Z[258*j]=r.reserve
                for y,n in r.extra:Z[258*j+1+y]=n
            self.data=(Grad*P.N)();y,b=P.native_buffers();raw=R();P.W.charge(P.N+258*G,kind='actual reusable sparse structural tangent packet')
            k=self.fn(y,b,J.ctypes.data_as(C.POINTER(U32)),P.N,G,Z,_deadline(P),self.data,C.byref(raw))
            if k:raise Refused('actual complete native structural tangent unavailable')
            self.raw=(logdy(raw.lo,P.bits,False),logdy(raw.hi,P.bits,True))
        except BaseException:self.close();raise
        finally:H.close()
    def close(self):self.data=None;self.reference_colors=None;self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def upper(self,colors,*,fee_floor=0,required=0,owner_certified=False):
        if self.data is None or owner_certified is not True or self.P.source_token!=self.source_token or self.P.old_token!=self.old_token or type(fee_floor)is not int or type(required)is not int:raise ValueError('actual same complete candidate color/source binding')
        P=self.P;H=Arena(P.L);K=J=None
        try:
            H.add(5*P.N);K,J=_colors(P,colors);G=len(K)
            # Native output is dense when actual admitted; consume
            # one row at a time (no dense Python gradient copy).
            # The sparse fallback never allocates color×alphabet.
            # Caller receives only a scalar certified upper receipt.
            S=P.S;a,b=ln2_ticks(P.bits);gap=0
            room=P.L.cells-P.L.live
            if 1033*G<=room:
                H.add(1033*G);A=(Aggregate*G)();y,_=P.native_buffers();P.W.charge(P.N+258*G,kind='actual candidate source tangent aggregation')
                z=self.ag(y,self.data,J.ctypes.data_as(C.POINTER(U32)),P.N,G,_deadline(P),A)
                if z:raise Refused('actual native complete candidate tangent')
                for q in A:
                    x=max(grid(r.hi,P.bits,True,P.L)for r in q.g)-int(q.n)*S
                    gap+=ceil(F(x*S,a if x>=0 else b))
            else:
                D={};N={}
                for i,c in enumerate(J):
                    c=int(c)
                    if c not in N:H.add(3);N[c]=0;D[c]={}
                    N[c]+=1;y=int(P.y[i]);r=self.data[i];P.W.charge(1,kind='actual sparse source tangent aggregation')
                    d=D[c]
                    for k,x in ((0,r.reserve),(1+y,r.literal)):
                        if k not in d:H.add(2);d[k]=0
                        d[k]+=grid(x.hi,P.bits,True,P.L)
                for c,d in D.items():
                    x=max(d.values())-N[c]*S
                    gap+=ceil(F(x*S,a if x>=0 else b))
            u=self.raw[1]+gap-fee_floor
            return dict(upper=u,excluded=u<=required,raw_reference=self.raw,gap=gap,groups=G,events=P.N,complete=True)
        finally:H.close()
