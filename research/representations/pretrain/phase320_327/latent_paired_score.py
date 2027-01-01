"""Exact all-use fixed-head structural likelihood delta.

For same actual strongest old h=1/B, old/new proper categorical
rows r,r', ratio (a'+g'_y h)/(a+g_y h) is monotone in h with
sign(g'_y a - g_y a'). Evaluate true directed endpoint extrema,
not independent old/new sequence boxes. Sum only complete actual
changed row occurrences; same law row equality skips exactly.
Actual candidate colors supplied by exact owner dirty term replay.
Full physical checkpoint delta compared to strict paid incumbent.
Any changed state type/head/provider needs independent new chart.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_right
from array import array
from time import perf_counter
import ctypes as C
from sparse_relative_heads_native import U,U16,U32,R,logdy
from predictive_state_operations import ticks
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from prequential_group_evidence import REFUSALS


@dataclass(frozen=True)
class Trial:
    owner:object
    epoch:int
    model:object
    cp:bytes
    colors:bytes
    raw:tuple
    paid:tuple
    changed_colors:int
    changed_rows:int
    events:int
    route:str


class Epoch:
    """Actual complete reference color program and current fixed
    fitted proper head bank. Native positive paired contraction;
    general exact Fraction fallback on the same actual changed rows.
    Trial/epoch identity prevents stale commits.
    """
    def __init__(self,P,M,colors,lib,*,owner_certified=False):
        import numpy as np
        if owner_certified is not True or not P.valid or M.mode!=0 or type(colors)is not bytes or len(colors)!=4*P.N:raise ValueError('actual complete fixed-head source reference')
        self.P=P;self.M=M;self.cp=M.wire();self.colors=colors;self.A=Arena(P.L);self.version=0;self.owner=object();self.valid=True;self.fn=None
        self.dims=tuple(t.dim for t in M.types);self.offset=[];s=0
        for d in self.dims:self.offset.append(s);s+=d
        self.dim=s;self.H=tuple((h.default,dict(h.rows))for h in M.heads);self.rowcache={}
        self.A.add(len(self.H)+sum(len(x[1])for x in self.H)+P.N)
        try:
            if np.any(np.frombuffer(colors,dtype='<u4')>=s):raise ValueError('actual valid typed reference colors')
            try:
                self.lib=C.CDLL(str(lib));self.fn=self.lib.srh_paired_indexed
                self.fn.argtypes=[C.POINTER(U16),C.POINTER(R),U,C.POINTER(U32),U,C.POINTER(U32),C.POINTER(U32),U,C.POINTER(U),C.c_double,C.POINTER(R)];self.fn.restype=C.c_int
            except(OSError,AttributeError):self.fn=None
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.colors=None;self.rowcache.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def row(self,c):
        if c in self.rowcache:return self.rowcache[c]
        if not 0<=c<self.dim:raise ValueError('actual finite typed color')
        i=bisect_right(self.offset,c)-1;d,V=self.H[i];r=V.get(c-self.offset[i],d);self.A.add(2);self.rowcache[c]=r;return r
    def _deadline(self):
        E=[getattr(x,k,None)for x in(self.P.W,self.P.L)for k in('end','deadline')];E=[x for x in E if x is not None]
        if not E:raise Refused('actual paired source deadline')
        d=min(E)-perf_counter()
        if d<=0:raise Refused('actual remaining paired source resources')
        return d
    def _direct(self,A,B,I):
        P=self.P;lo=hi=0;n=0
        for i in I:
            z=self.row(int(A[i]));w=self.row(int(B[i]))
            if z==w:continue
            y,(l,h)=P.row(int(i));L=1/h;H=1/l;a=z.reserve;b=dict(z.extra).get(y,0);c=w.reserve;d=dict(w.extra).get(y,0)
            P.W.charge(1,kind='actual paired exact source likelihood');n+=1
            # Unnormalized row ticket slope comparisons independent
            # of positive row totals.
            def ratio(x):
                return F(z.total,w.total)*(c+d*x)/(a+b*x)
            p,q=(ratio(L),ratio(H))if d*a>=b*c else(ratio(H),ratio(L))
            lo+=ticks(p,P.bits)[0];hi+=ticks(q,P.bits)[1]
        return (lo,hi),n,'direct'
    def _native(self,A,B,I,H):
        import numpy as np
        P=self.P;n=len(I)
        if self.fn is None or int(I[-1])>=1<<32:raise Refused('actual optional paired native ABI/index width unavailable')
        H.add(12*n);P.W.charge(n*n.bit_length(),kind='actual paired changed row grouping')
        J=I.astype('<u4',copy=False);U0=A[I];U1=B[I];K,J0=np.unique(np.concatenate((U0,U1)),return_inverse=True);J0=J0.astype('<u4',copy=False)
        D={};Q=[];V=[]
        for c in K:
            r=self.row(int(c));k=D.get(r)
            if k is None:k=len(Q);D[r]=k;Q.append(r)
            V.append(k)
        G=len(Q)
        if G>=1<<32 or any(r.total>=1<<64 for r in Q):raise Refused('actual paired native ticket/row width')
        T=np.asarray(V,dtype='<u4');X=T[J0[:n]];Y=T[J0[n:]];mask=X!=Y;Z=J[mask];X=X[mask];Y=Y[mask];m=len(Z)
        if not m:return (0,0),0,'native'
        H.add(259*G+3*m);rows=(U*(258*G))()
        for j,r in enumerate(Q):
            rows[258*j]=r.reserve
            for y,v in r.extra:rows[258*j+1+y]=v
        b,h=P.native_buffers();q=R();P.W.charge(m+258*G,kind='actual native paired changed source product')
        k=self.fn(b,h,P.N,Z.ctypes.data_as(C.POINTER(U32)),m,X.ctypes.data_as(C.POINTER(U32)),Y.ctypes.data_as(C.POINTER(U32)),G,rows,self._deadline(),C.byref(q))
        if k:raise Refused('actual complete paired native point unavailable')
        return (logdy(q.lo,P.bits,False),logdy(q.hi,P.bits,True)),m,'native'
    def trial(self,M,colors,*,owner_certified=False):
        import numpy as np
        if not self.valid or owner_certified is not True or type(colors)is not bytes or len(colors)!=4*self.P.N or M.old!=self.M.old or M.types!=self.M.types or M.heads!=self.M.heads or M.mode!=0:raise ValueError('actual same fixed head/source candidate geometry')
        P=self.P;H=Arena(P.L)
        try:
            H.add(3*P.N);P.W.charge(P.N,kind='actual paired complete changed color incidence')
            A=np.frombuffer(self.colors,dtype='<u4');B=np.frombuffer(colors,dtype='<u4')
            if np.any(B>=self.dim):raise ValueError('actual finite candidate color domain')
            I=np.flatnonzero(A!=B);n=len(I)
            if not n:raw,m,route=(0,0),0,'identical'
            else:
                J=Arena(P.L)
                try:raw,m,route=self._native(A,B,I,J)
                except REFUSALS:
                    J.close();raw,m,route=self._direct(A,B,I)
                finally:J.close()
            cp=M.wire();d=8*P.S*(len(cp)-len(self.cp))
            # Caller owns returned candidate color/CP receipt.
            return Trial(self.owner,self.version,M,cp,colors,raw,(raw[0]-d,raw[1]-d),n,m,P.N,route)
        finally:H.close()
    def commit(self,T,*,owner_certified=False):
        """Internal strictly improving same-head source step only;
        final independent decoded/runtime/source acceptance external."""
        if not self.valid or owner_certified is not True or T.owner is not self.owner or T.epoch!=self.version or T.paid[0]<=0 or T.model.wire()!=T.cp or len(T.colors)!=4*self.P.N:raise ValueError('actual fresh strict paid structural trial')
        self.M=T.model;self.cp=T.cp;self.colors=T.colors;self.version+=1
