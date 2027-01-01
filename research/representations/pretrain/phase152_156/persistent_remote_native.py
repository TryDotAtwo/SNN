"""Actual packed directed native centered interaction preflight.
No raw/model/old observer. Parent/root supplies complete verified causal
parent schedule and same-source corrected mean grid, actual semantic
recipe IDs if grouping. Output exact sparse Quadratic.
"""
import ctypes as C
import sys
import os
from fractions import Fraction as F
from dataclasses import dataclass
from persistent_cold_reward import ZERO,add,mul
from remote_shared_library import Moment
from persistent_independent_interaction import Quadratic
from predictive_state_operations import Refused

U=C.c_uint64;I=C.c_int64;UI=C.c_uint32;Z=C.c_void_p;D=C.c_double
class Wide(C.Structure):
    _fields_=[('word',U*4),('sign',I)]
    def value(self):
        if self.sign not in(-1,0,1):raise ValueError('actual signed wide endpoint')
        z=sum(int(x)<<(64*i)for i,x in enumerate(self.word))
        if bool(z)!=(self.sign!=0):raise ValueError('actual canonical signed magnitude')
        return int(self.sign)*z
class Stats(C.Structure):
    _fields_=[(k,U)for k in ('requested','visited','docs','active','present','missing','inactive','parents','groups','sibling_groups','chain_groups','max_parent_groups','sparse_k','emitted','edge_bytes','named_peak','complete')]+[('seconds',D)]
    def dict(self):return {k:getattr(self,k)for k,t in self._fields_}
Callback=C.CFUNCTYPE(C.c_int,Z,UI,UI,UI,C.POINTER(Wide),C.POINTER(Wide))

def collect(lib,parent,means,offsets,scale,group_keys,*,group_ids=None,
            missing_bias=False,records,memory,seconds):
    """Borrow immutable packed source arrays (actual root provenance).
    parent uint32 N, means int64 [lo,hi] 2N, optional uint32 group IDs N.
    One group if group_ids None. Complete source only; native partial
    output not authoritative. Memory named native payload, hard AS
    external. No query or old traversal.
    """
    import numpy as np
    if sys.byteorder!='little'or C.sizeof(Wide)!=40 or C.sizeof(Stats)!=144:raise ValueError('actual native ABI')
    O=tuple(offsets);G=tuple(group_keys)
    if not G or len(set(G))!=len(G)or group_ids is None and len(G)!=1 or type(scale)is not int or scale<=0 or type(records)is not int or records<1 or type(memory)is not int or memory<1 or seconds<=0:raise ValueError('actual packed interaction resources')
    # No np.asarray coercive copy: packed immutable actual input.
    def view(x,dtype):
        try:return np.frombuffer(x,dtype=dtype)
        except (TypeError,BufferError,ValueError)as e:raise ValueError('actual contiguous packed source view')from e
    P=view(parent,'<u4');M=view(means,'<i8');N=len(P)
    if len(M)!=2*N or not O or O[0]!=0 or O[-1]!=N or any(type(x)is not int or x<0 or a>b for a,b in zip(O,O[1:])for x in(a,b)):raise ValueError('actual complete source shape')
    A=None if group_ids is None else view(group_ids,'<u4')
    if A is not None and len(A)!=N:raise ValueError('actual complete semantic group IDs')
    Q=np.asarray(O,dtype='<u8');cold={};pair={};extra={};error=[None]
    @Callback
    def emit(_,kind,a,b,lo,hi):
        try:
            l,h=lo.contents.value(),hi.contents.value()
            if l>h:raise ValueError('actual ordered interval')
            if kind in(0,1):
                k=2*a+kind;d=scale if kind==0 else scale**2
                if k in cold or a>=len(G):raise ValueError('actual unique cold coefficient')
                cold[k]=(F(l,d),F(h,d))
            elif kind==2:
                k=(a,b);d=2*scale**4
                if k in pair or not 0<=a<=b<2*len(G):raise ValueError('actual unique sparse pair coefficient')
                pair[k]=(F(l,d),F(h,d))
            elif kind in(3,4,5,6,7):
                k=kind,a
                if k in extra or a>=len(G):raise ValueError('actual unique moment/curvature coefficient')
                extra[k]=(l,h)
            else:raise ValueError('actual coefficient kind')
            return 0
        except BaseException as e:error[0]=e;return 1
    if isinstance(lib,(str,bytes,os.PathLike)):lib=C.CDLL(os.fspath(lib))
    f=lib.persistent_remote_interaction
    f.argtypes=[Z,Z,Z,U,Z,U,U,U,C.c_int,U,U,D,Z,Callback,C.POINTER(Stats)];f.restype=C.c_int
    S=Stats();rc=f(P.ctypes.data,M.ctypes.data,None if A is None else A.ctypes.data,N,Q.ctypes.data,len(O)-1,len(G),scale,int(missing_bias),records,memory,seconds,None,emit,C.byref(S))
    R=S.dict()
    if error[0]is not None:raise error[0]
    if rc or not S.complete:
        return None,dict(**R,refused=rc==2,status=rc,scope='incomplete native output discarded, no coefficient decision')
    if S.visited!=N or S.docs!=len(O)-1 or S.present+S.missing+S.inactive!=N or S.active!=S.present+(S.missing if missing_bias else 0)or len(cold)!=2*len(G)or len(pair)!=S.sparse_k or len(extra)!=5*len(G)or S.emitted!=len(cold)+len(pair)+len(extra):raise ArithmeticError('actual complete source/coefficients receipt')
    X={};V={}
    for i,g in enumerate(G):
        n,m=extra[4,i]
        if n!=m or n<0:raise ValueError('actual exact group call count')
        t=tuple(int(x*scale)for x in cold[2*i]);c=tuple(int(x*scale**2)for x in cold[2*i+1]);p=extra[3,i]
        X[g]=Moment(n,*t,*p,*c,scale)
        V[g]=tuple(tuple(F(x,scale**2)for x in extra[k,i])for k in (5,6,7))
    if sum(x.n for x in X.values())!=S.active:raise ArithmeticError('actual complete group count inventory')
    return NativePanel(Quadratic(tuple((g,k)for g in G for k in ('a','b')),cold,pair,int(S.active)),X,V),R


@dataclass(frozen=True)
class NativePanel:
    quadratic:Quadratic
    moments:object # actual semantic group -> exact directed N,T,P,C
    curvature:object # group -> directed Σ μ_t², Σ μ_t² μ_p, Σ μ_t² μ_p²
    @property
    def keys(self):return self.quadratic.keys
    @property
    def events(self):return self.quadratic.events
    @property
    def cold(self):return self.quadratic.cold
    @property
    def pair(self):return self.quadratic.pair
    def value(self,theta):return self.quadratic.value(theta)
    def gradient(self,theta):return self.quadratic.gradient(theta)
    def detached_square(self,theta):
        z=ZERO
        for g,(x,y,w)in self.curvature.items():
            a=F(theta.get((g,'a'),0));b=F(theta.get((g,'b'),0))
            for p,q in ((x,a*a),(y,2*a*b),(w,b*b)):z=add(z,mul(p,(q,q)))
        return max(F(0),z[0]),max(F(0),z[1])
    def full_curvature(self,theta):
        # Second coefficient of true log full at neutral = pair
        # covariance − 1/2 * detached mean-square. Proposal only.
        d,c=self.value(theta);v=self.detached_square(theta)
        return c[0]-v[1]/2,c[1]-v[0]/2
