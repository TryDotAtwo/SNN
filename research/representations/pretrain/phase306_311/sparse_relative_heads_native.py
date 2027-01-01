"""Optional native exact sparse relative-head grouped point and tangent.
Root passes actual aligned y uint16, inverse R32 source packet, color
group occurrence index array. Same exact proper row objective; native
resource/ABI refusal uses exact Python reference. No raw loader/run.
"""
import ctypes as C
import sys
from array import array
from fractions import Fraction as F
from math import floor,ceil
from time import perf_counter
from sparse_relative_heads import Point
from predictive_state_operations import ticks,ln2_ticks
from joint_latent_parse import Refused
from latent_rule_provenance import Arena

U=C.c_uint64;I=C.c_int64;U32=C.c_uint32;U16=C.c_uint16
class D(C.Structure):_fields_=[('m',U),('e',I)]
class R(C.Structure):_fields_=[('lo',D),('hi',D)]
class Result(C.Structure):_fields_=[('n',U),('ratio',R),('gradient',R*258),('drop',R*257)]
assert C.sizeof(Result)==16520

def logdy(x,bits,upper):
    if not 1<<63<=x.m<1<<64:raise ValueError('actual normalized positive source product')
    return (int(x.e)+63)*(1<<bits)+ticks(F(int(x.m),1<<63),bits)[int(upper)]

def grid(x,bits,up,L):
    if not x.m:return 0
    if not 1<<63<=x.m<1<<64:raise ValueError('actual positive derivative dyad')
    e=int(x.e)+bits;m=int(x.m)
    if e>=0:
        if L.bits is not None and m.bit_length()+e>L.bits:raise Refused('actual derivative tick limb cap')
        return m<<e
    k=-e
    if k>=m.bit_length():return int(up)
    z=m>>k;return z+int(up and (z<<k)!=m)


class Native:
    def __init__(self,path):
        if sys.byteorder!='little':raise Refused('actual little-endian packed head ABI')
        self.lib=C.CDLL(str(path));self.fn=self.lib.srh_indexed;self.fn.argtypes=[C.POINTER(U16),C.POINTER(R),U,C.POINTER(U32),U,U,C.POINTER(U),C.c_double,C.POINTER(Result)];self.fn.restype=C.c_int
    def point(self,G,row):
        if row in G.points:return G.points[row]
        P=G.P;I0=G.I
        if not hasattr(P,'native_buffers')or not isinstance(I0,array)or I0.typecode!='I'or I0.itemsize!=4 or row.total>=1<<64:return G.point(row)
        H=Arena(P.L)
        try:
            H.add(258+2*257);P.W.charge(len(I0),kind='actual native sparse relative-head point')
            y,b=P.native_buffers();p=(U32*len(I0)).from_buffer(I0);a=(U*257)();z=Result()
            for k,v in row.extra:a[k]=v
            E=[getattr(x,k,None)for x in(P.W,P.L)for k in('end','deadline')];E=[x for x in E if x is not None]
            if not E:raise Refused('actual declared native source deadline')
            dt=min(E)-perf_counter()
            if dt<=0:raise Refused('actual remaining native point resources')
            k=self.fn(y,b,P.N,p,len(I0),row.reserve,a,dt,C.byref(z))
            if k or z.n!=len(I0):raise Refused('actual native complete head point unavailable')
            lo=logdy(z.ratio.lo,P.bits,False);hi=logdy(z.ratio.hi,P.bits,True);Q=tuple((grid(x.lo,P.bits,False,P.L),grid(x.hi,P.bits,True,P.L))for x in z.gradient)
            if lo>hi or any(l>h for l,h in Q):raise ValueError('actual ordered native directed head point')
            gap=max(0,max(h for l,h in Q)-G.N*G.S);lnlo=ln2_ticks(P.bits)[0];U0=hi+ceil(F(gap*G.S,lnlo));D0={y:max(0,logdy(z.drop[y].hi,P.bits,True))for y,v in row.extra}
            x=Point(row,(lo,hi),U0,Q,D0);G.A.add(4+2*258+2*len(D0));G.points[row]=x;G.upper=U0 if G.upper is None else min(G.upper,U0);return x
        except Refused:
            H.close();return G.point(row)
        finally:H.close()
