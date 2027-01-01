"""Exact source amplitude sufficient chart over universal responses.

Immutable actual complete source quotient classes: every admitted
program interprets one class identically (typed state/BDD residual
or actual RF term function). For each (class, actual inverse bin),
retain positive upper sums n, sum h_hi, sum 1/h_lo. Every candidate
partition that is a COARSENING of these classes merges sufficient
cells by its actual output color, then normalizes. Same exact
harmonic/arithmetic Jensen envelope, all-head upper and proposals as
sparse_amplitude_bins; no candidate scans of original N events.
Actual candidate CP/source point still separately verified. A new
class refinement or changed old/source/operation family requires
rebuilding this chart (cannot silently reuse a coarse packet).
"""
import ctypes as C
from types import SimpleNamespace
from sparse_relative_heads_native import U,U16,U32,D,R,logdy,Native
from sparse_relative_heads import Group,ColorPanel,_price
from sparse_amplitude_bins import Binned,BinRec,GroupBins,deadline
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from prequential_group_evidence import REFUSALS


class Universal:
    def __init__(self,P,classes,lib,*,resolution=8,owner_certified=False):
        import numpy as np,sys
        if owner_certified is not True or not P.valid or type(classes)is not bytes or len(classes)!=4*P.N or sys.byteorder!='little':raise ValueError('actual complete universal response/source packet')
        self.P=P;self.A=Arena(P.L);self.B=None;self.cells=None;self.ids=None;self.cache={};self.valid=True;self.C=ColorPanel(P);self.native=None
        H=Arena(P.L)
        try:
            self.B=Binned(P,lib,resolution=resolution,owner_certified=True);L=self.B.lib;self.native=Native(lib)
            self.f=L.srh_bin_sufficient;self.f.argtypes=[C.POINTER(U16),C.POINTER(R),U,C.POINTER(U32),U,C.c_double,C.POINTER(BinRec)];self.f.restype=C.c_int
            self.g=L.srh_bin_merge;self.g.argtypes=[C.POINTER(BinRec),U,C.POINTER(U32),U,C.c_double,C.POINTER(BinRec),C.POINTER(D)];self.g.restype=C.c_int
            self.A.add(P.N);H.add(7*P.N);P.W.charge(2*P.N*P.N.bit_length(),kind='actual universal class/amplitude cell incidence')
            K,J=np.unique(np.frombuffer(classes,dtype='<u4'),return_inverse=True);self.classes=tuple(map(int,K));self.ids=J.astype('<u4',copy=False);n=len(K)
            if n>=1<<32:raise Refused('actual universal response index width')
            x=(self.ids.astype(np.uint64)<<32)|self.B.ids
            K,J=np.unique(x,return_inverse=True);J=J.astype('<u4',copy=False);self.M=len(K)
            if self.M>=1<<32:raise Refused('actual universal response/amplitude cell width')
            self.A.add(8*self.M+n);self.cidx=(K>>32).astype('<u4',copy=False);self.bidx=K.astype('<u4',copy=False);self.cells=(BinRec*self.M)()
            y,h=P.native_buffers();P.W.charge(P.N+self.M,kind='actual universal positive amplitude sufficient source')
            if self.f(y,h,P.N,J.ctypes.data_as(C.POINTER(U32)),self.M,deadline(P),self.cells):raise Refused('actual complete universal sufficient chart unavailable')
        except BaseException:self.close();raise
        finally:H.close()
    def close(self):
        self.valid=False;self.cells=None;self.ids=None;self.cidx=self.bidx=None;self.classes=();self.cache.clear();self.C.close()
        if self.B is not None:self.B.close()
        self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def mapping(self,m):
        """One actual coarsened output color per compact class, in
        declared sorted original class order. No hidden refinement.
        """
        import numpy as np
        if not self.valid or len(m)!=len(self.classes)or any(type(x)is not int or not 0<=x<1<<32 for x in m):raise ValueError('actual complete universal coarsening map')
        return np.asarray(m,dtype='<u4')
    def colors(self,m,*,owner_certified=False):
        if owner_certified is not True:raise ValueError('actual candidate source-coarsening certificate')
        P=self.P;A=Arena(P.L);A.add(2*P.N)
        try:P.W.charge(P.N,kind='actual complete coarsened color point');return self.mapping(m)[self.ids].tobytes()
        finally:A.close()
    def upper(self,m,*,owner_certified=False):
        """Certified all proper heads on this exact coarsening.
        Finite row proposals only from weighted arithmetic envelope.
        """
        import numpy as np
        if owner_certified is not True:raise ValueError('actual candidate coarsening/source certificate')
        P=self.P;A=Arena(P.L)
        try:
            A.add(4*len(self.classes));V=self.mapping(m)
            # Group cache key exact subset of universal classes;
            # physical placement/CP price remains separate.
            S={}
            for i,c in enumerate(V):S.setdefault(int(c),[]).append(i)
            K={c:tuple(z)for c,z in S.items()};R={}
            missing={c for c,z in K.items()if z not in self.cache}
            if missing:
                A.add(6*self.M)
                P.W.charge(self.M*self.M.bit_length(),kind='actual coarsened amplitude cell ordering')
                J=(V[self.cidx].astype(np.uint64)<<32)|self.bidx
                U0,J=np.unique(J,return_inverse=True);J=J.astype('<u4',copy=False);n=len(U0)
                A.add(6*n);B=(BinRec*n)();gap=D()
                P.W.charge(self.M+n+P.N,kind='actual positive universal cell merge/normalization')
                if self.g(self.cells,self.M,J.ctypes.data_as(C.POINTER(U32)),n,deadline(P),B,C.byref(gap)):raise Refused('actual complete coarsened amplitude moment merge')
                actual_gap=max(0,logdy(gap,P.bits,True));Y=U0>>32;Z=0;groups=[]
                for j in range(1,n+1):
                    if j==n or Y[j]!=Y[Z]:groups.append((int(Y[Z]),Z,j));Z=j
                for c,l,h in groups:
                    if c not in missing:continue
                    # Borrow contiguous actual normalized mean cells;
                    # no copy or new source indexing.
                    X=GroupBins.__new__(GroupBins);X.P=P;X.B=self.B;X.A=Arena(P.L);X.M=h-l;X.rows=(BinRec*X.M).from_buffer(B,l*C.sizeof(BinRec));X.N=sum(int(q.n)for q in X.rows);X.G=SimpleNamespace(N=X.N);X.points={};X.upper=None;X.power_work=sum(int(q.n).bit_length()for q in X.rows);X.gap=actual_gap
                    try:
                        p=X.numeric();E=tuple(X.envelope(r)for r in Group.quantize(X.G,p));z=dict(rows=tuple(e.row for e in E),envelopes=E,upper=X.upper,bins=X.M,events=X.N)
                        self.A.add(4+len(K[c])+sum(12+2*len(e.row.extra)for e in E));self.cache[K[c]]=z
                    finally:X.close()
                merged_bins=n
            else:actual_gap=None;merged_bins=sum(self.cache[z]['bins']for z in K.values())
            for c,z in K.items():R[c]=self.cache[z]
            if sum(x['events']for x in R.values())!=P.N:raise AssertionError('actual complete coarsened source extent')
            return dict(upper=sum(x['upper']for x in R.values()),groups=R,bins=merged_bins,events=P.N,uniform_gap=actual_gap,classes=len(self.classes),cells=self.M,complete=True)
        finally:A.close()


    def fit(self,M,m,*,required=0,physical=None,owner_certified=False):
        """Actual full source coarsening upper before exact source
        point/physical head price only on survivors. M is the actual
        decoded neutral candidate (same old law), m maps the original
        universal class IDs in sorted order to that actual color.
        Caller independently verifies materialized winner runtime.
        """
        from bisect import bisect_right
        P=self.P
        if owner_certified is not True or type(required)is not int or M.mode or any(h.default.extra or any(r.extra for i,r in h.rows)for h in M.heads):raise ValueError('actual decoded neutral coarsening candidate')
        U=self.upper(m,owner_certified=True);S=P.S;fee=8*S*(len(M.wire())-len(M.old));paid=U['upper']-fee
        stats={k:v for k,v in U.items()if k!='groups'}
        if paid<=required or physical is not None and len(M.wire())>physical:
            return dict(best=None,upper=U['upper'],paid_upper=paid,physical_fee_lower=fee,excluded=True,complete_source=True,all_rate_enclosure=True,complete_offers=False,offers=(),coarsening=stats)
        C=self.colors(m,owner_certified=True);A=self.C.ownership(M,C,owner_certified=True);offset=[];q=0
        for t in M.types:offset.append(q);q+=t.dim
        R={}
        for c,V in U['groups'].items():
            t=bisect_right(offset,c)-1;k=t,c-offset[t]
            if k not in A:raise ValueError('actual same materialized coarsening color')
            G=self.C.groups[A[k]]
            if G.N!=V['events']:raise ValueError('actual same complete coarsened source occurrence subset')
            G.upper=V['upper']if G.upper is None else min(G.upper,V['upper']);Q=[]
            for e in V['envelopes']:
                z=self.native.point(G,e.row)
                if z.raw[1]<e.raw[0]or z.raw[0]>e.raw[1]:raise ArithmeticError('actual source contradicts coarsened amplitude enclosure')
                Q.append(z)
            for z in tuple(Q):
                r,_=G.sparse(z)
                if r!=z.row:Q.append(self.native.point(G,r))
            R[k]=tuple({x.row:x for x in Q}.values())
        if set(R)!=set(A):raise ValueError('actual full source coarsening group mismatch')
        z=_price(M,R,sum(self.C.groups[j].upper for j in A.values()),S,physical)
        return dict(z,excluded=False,complete_source=True,all_rate_enclosure=True,complete_offers=False,coarsening=stats,colors=C)
