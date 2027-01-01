"""Compact read-only canonical JKT1/JPT1 base for forked exact PPM.

Index original accepted immutable checkpoint once. Store one packed
raw key offset per actual context; keys and all untouched count rows
remain in original bytes. Decode only demanded rows, optional bounded
pure cache. The actual PPM owner law and branch writes are unchanged.
No source IO or actual benchmark.
"""
from array import array
from collections import OrderedDict
from collections.abc import Mapping
from types import MappingProxyType
from recovered_ppm_reader import Reader as PairReader,Model as PairModel
from phase416_raw_gate_reader import KReader,KModel
from causal_native_package import Reader as Wire
from ppm_cow_branch import Pool,Meter
from joint_latent_parse import Refused

class PackedRows(Mapping):
    """Actual canonical sorted keys by (length, bytes).
    Supports exact complete read-only Mapping used by COW branch base.
    Cache is optional derived state; no mutable Counter aliases.
    """
    def __init__(self,z,R,n,depth,L=None,*,index_bytes,cache_cells=0,owner_certified=False):
        if owner_certified is not True or type(z)is not bytes or type(n)is not int or n<1 or type(index_bytes)is not int or index_bytes<0 or type(cache_cells)is not int or cache_cells<0:
            raise ValueError("actual accepted immutable PPM snapshot/resources")
        self.z=z;self.M=Meter(L);self.cache_cap=cache_cells;self.cache_live=0;self.cache=OrderedDict();self.ranges={};self.live=True;self.records=0
        self.O=None;self.index_cells=0;self.meta=0
        try:
            code="I"if array("I").itemsize>=4 and len(z)-1<1<<(8*array("I").itemsize)else "Q"
            width=array(code).itemsize
            if len(z)-1>=1<<(8*width)or n*width>index_bytes:raise Refused("actual packed PPM offset index")
            q=(n*width+7)//8;self.M.take(q);self.index_cells=q
            self.O=array(code,[0])*n
            prev=None;d0=-1;a=0;parent=0;p_end=0
            self.M.work(n)
            for i in range(n):
                k=R.blob();d=len(k);o=R.i-d
                if d>depth or (prev is not None and (d,k)<=(d0,prev))or (not i and k!=b""):
                    raise ValueError("actual canonical PPM key order")
                if d!=d0:
                    if i:
                        self.M.take(3);self.meta+=3;self.ranges[d0]=(a,i)
                    if d and d-1 not in self.ranges:raise ValueError("actual PPM parent extent")
                    a=i;d0=d;parent,p_end=self.ranges.get(d-1,(0,0))
                self.O[i]=o;prev=k
                if d:
                    # Canonical previous-depth parent rows are sorted.
                    # Each parent pointer advances at most once across
                    # this complete level, without a hash table.
                    q=k[:-1]
                    while parent<p_end:
                        self.M.work();p=self._key(parent,d-1)
                        if p>=q:break
                        parent+=1
                    if parent==p_end or self._key(parent,d-1)!=q:
                        raise ValueError("actual prefix-closed PPM context keys")
                nr=R.uint()
                if nr>256:raise ValueError("actual byte row extent")
                self.M.work(nr)
                t=0;last=-1
                for _ in range(nr):
                    y=R.raw(1)[0];c=R.uint()
                    if y<=last or not 0<c<=2**32-1:raise ValueError("actual canonical PPM count row")
                    last=y;t+=c
                if t>2**32-1:raise ValueError("actual uint32 row total")
                self.records+=nr
            self.M.take(3);self.meta+=3;self.ranges[d0]=(a,n)
            if R.i!=len(z):raise ValueError("actual complete PPM snapshot extent")
            self.payload_bytes=len(self.O)*self.O.itemsize;self.M.stats["indexed_rows"]=n;self.M.stats["indexed_records"]=self.records
        except BaseException:self.close();raise
    def check(self):
        if not self.live:raise ValueError("actual live packed PPM base")
    def __len__(self):self.check();return len(self.O)
    def _key(self,j,d):
        p=self.O[j];return self.z[p:p+d]
    def _rank(self,k):
        self.check()
        if type(k)is not bytes:return None
        d=len(k);lo,hi=self.ranges.get(d,(0,0));end=hi
        while lo<hi:
            self.M.work();m=(lo+hi)//2
            if self._key(m,d)<k:lo=m+1
            else:hi=m
        if lo<end:
            self.M.work()
            if self._key(lo,d)==k:return lo
        return None
    def __contains__(self,k):return self._rank(k)is not None
    def __iter__(self):
        self.check()
        for d,(a,b)in self.ranges.items():
            for j in range(a,b):yield self._key(j,d)
    def _evict(self):
        _,(_,q)=self.cache.popitem(last=False);self.cache_live-=q;self.M.drop(q)
    def __getitem__(self,k):
        j=self._rank(k)
        if j is None:raise KeyError(k)
        old=self.cache.get(j)
        if old is not None:
            self.cache.move_to_end(j);self.M.stats["cache_hits"]+=1;return old[0]
        R=Wire(self.z);R.i=self.O[j]+len(k);n=R.uint();C={}
        self.M.work(n+1)
        for _ in range(n):
            y=R.raw(1)[0];c=R.uint();C[y]=c
        v=MappingProxyType(C);self.M.stats["decoded_rows"]+=1
        q=3+n
        if q<=self.cache_cap:
            while self.cache and self.cache_live+q>self.cache_cap:self._evict()
            try:self.M.take(q)
            except Refused:return v # same exact direct row
            try:self.cache[j]=(v,q);self.cache_live+=q
            except BaseException:self.M.drop(q);raise
        return v
    def close(self):
        if not self.live:return
        self.live=False
        while self.cache:self._evict()
        if self.index_cells:self.M.drop(self.index_cells);self.index_cells=0
        if self.meta:self.M.drop(self.meta);self.meta=0
        self.O=None;self.ranges={};self.z=b""
    def receipt(self):
        self.check()
        return dict(self.M.stats,index_payload_bytes=self.payload_bytes,borrowed_wire_bytes=len(self.z),
                    cache_rows=len(self.cache),cache_cells=self.cache_live,named_live_cells=self.M.live,named_peak_cells=self.M.peak)

class Packed:
    """Actual owner-certified already canonical JKT1/JPT1 bytes.

    Structural extent, sorted keys, all parent relations, positive
    count rows, semantic record cap and scalar state are checked;
    canonical varint spelling/reachability comes from actual owner's
    already accepted checkpoint. Do not substitute for arbitrary
    untrusted wire verification. No full restore or reserialization.
    """
    def __init__(self,z,L=None,*,index_bytes,cache_cells=0,owner_certified=False):
        if owner_certified is not True or type(z)is not bytes:raise ValueError("actual accepted canonical PPM wire")
        R=Wire(z);tag=R.raw(4)
        if tag==b"JKT1":C=KReader;M=KModel.read(R.blob())
        elif tag==b"JPT1":C=PairReader;M=PairModel.read(R.blob())
        else:raise ValueError("actual supported PPM snapshot")
        P=C(M);P.fields=R.uint();P.offset=R.uint();P.last=R.blob();P.used=R.uint();P.dropped=R.uint();n=R.uint()
        if len(P.last)>M.d or not n or P.used>M.cap//12:raise ValueError("actual PPM scalar/record contract")
        A=PackedRows(z,R,n,M.d,L,index_bytes=index_bytes,cache_cells=cache_cells,owner_certified=True)
        try:
            if P.used!=2+2*(n-1)+A.records:raise ValueError("actual complete PPM record count")
            P.C=A
            # Only branches may mutate. The actual subclass used by
            # Pool inherits the original class methods, not these
            # instance guards.
            def no_write(y):raise ValueError("packed immutable PPM base; fork first")
            P.observe=no_write;P.snapshot=lambda:z
            self.P=P;self.A=A;self.z=z;self.L=L;self.pools=[];self.valid=True
        except BaseException:A.close();raise
    def pool(self):
        if not self.valid:raise ValueError("actual live packed base")
        # Keep owner handles so close cannot invalidate live branches.
        self.pools=[Q for Q in self.pools if Q.valid]
        Q=Pool(self.P,self.L,owner_certified=True)
        try:self.pools.append(Q);return Q
        except BaseException:Q.close();raise
    def close(self):
        if not self.valid:return
        self.valid=False
        for Q in self.pools:Q.close()
        self.pools=[];self.P.valid=False;self.P.snapshot=lambda: (_ for _ in ()).throw(ValueError("closed packed base"));self.A.close();self.z=b""
    def receipt(self):
        if not self.valid:raise ValueError("actual live packed base")
        return self.A.receipt()

def prepare(base,L=None,*,index_bytes,cache_cells=0,owner_certified=False):
    """Explicit optional alternate base, not default universal
    restoration. With an existing live owner, borrow it directly.
    If packed construction refuses, caller may choose original full
    restore only if measured remaining resources allow; no silent
    repeated work. Actual timing/allocator separately measured."""
    if type(base)is bytes:return Packed(base,L,index_bytes=index_bytes,cache_cells=cache_cells,owner_certified=owner_certified)
    return Pool(base,L,owner_certified=owner_certified)

