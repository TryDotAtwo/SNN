"""Sparse active bank directory with exact rank-select address map.
Admitted maximum active rows, one implicit empty state. No q->statistical
sharing; sorted raw bank IDs, in-place compact row relocation."""
from collections import Counter
import ctypes
from bank_layout_codec import width
from bank_layout_arena import Capacity
class SparseArena:
    def __init__(self,K,capacity,max_rows,scratch_cap=None):
        assert K>=1 and capacity>=0 and 0<=max_rows<=K
        self.K=K;self.cap=capacity;self.R=max_rows;self.w=width(capacity);self.iw=width(K-1)
        self.buf=bytearray(capacity);self.mask=bytearray((K+7)//8);self.dir=bytearray((max_rows+1)*self.w)
        self.scratch_cap=scratch_cap;self.stat=Counter()
    def bitmap(self):return int.from_bytes(self.mask,'little')
    def active(self):
        b=self.bitmap();S=[]
        while b:
            t=b&-b;S.append(t.bit_length()-1);b^=t
        return S
    def off(self,j):
        assert 0<=j<=self.R;w=self.w;return int.from_bytes(self.dir[j*w:(j+1)*w],'little')
    def used(self):return self.off(self.bitmap().bit_count())
    def rank(self,q):
        assert 0<=q<self.K;b=self.bitmap()
        return (b&((1<<q)-1)).bit_count() if b>>q&1 else None
    def view(self,q):
        j=self.rank(q);b=memoryview(self.buf)
        return b[:0]if j is None else b[self.off(j):self.off(j+1)]
    def read(self,q):return bytes(self.view(q))
    def bulk_replace(self,updates):
        U={int(i):bytes(z)for i,z in updates.items()};assert all(0<=i<self.K for i in U)
        if not U:return
        S=self.active();old={q:(self.off(j),self.off(j+1))for j,q in enumerate(S)}
        T=sorted((set(S)-set(U))|{q for q,z in U.items()if z})
        if len(T)>self.R:raise Capacity(('active rows',len(T),self.R))
        sizes={q:len(U[q])if q in U else old[q][1]-old[q][0]for q in T};new={};p=0
        for q in T:new[q]=(p,p+sizes[q]);p+=sizes[q]
        if p>self.cap:raise Capacity(('sparse row arena',p,self.cap))
        scratch=(len(S)+len(T))*(self.iw+2*self.w)+len(self.mask)+sum(map(len,U.values()))
        if self.scratch_cap is not None and scratch>self.scratch_cap:raise Capacity('logical sparse directory scratch')
        a=ctypes.addressof(ctypes.c_char.from_buffer(self.buf))if self.cap else None
        moved=0
        for q in S:
            if q in U:continue
            u,v=old[q];o,_=new[q]
            if o<u:ctypes.memmove(a+o,a+u,v-u);moved+=v-u
        for q in reversed(S):
            if q in U:continue
            u,v=old[q];o,_=new[q]
            if o>u:ctypes.memmove(a+o,a+u,v-u);moved+=v-u
        for q,z in U.items():
            if z:u,v=new[q];self.buf[u:v]=z
        E=[0]+[new[q][1]for q in T];w=self.w
        for j,o in enumerate(E):
            if self.off(j)!=o:self.dir[j*w:(j+1)*w]=o.to_bytes(w,'little');self.stat['directory_writes']+=1
        for q,z in U.items():
            j=q//8;b=1<<(q%8);x=self.mask[j]|b if z else self.mask[j]&~b
            if self.mask[j]!=x:self.mask[j]=x;self.stat['bitmap_byte_writes']+=1
        self.stat['transactions']+=1;self.stat['bytes_moved']+=moved;self.stat['replacement_bytes']+=sum(map(len,U.values()))
        self.stat['peak_active']=max(self.stat['peak_active'],len(T));self.stat['peak_used']=max(self.stat['peak_used'],p)
        self.stat['max_logical_scratch']=max(self.stat['max_logical_scratch'],scratch)
    def replace(self,q,z):self.bulk_replace({q:z})
    def ledger(self):return dict(capacity=self.cap,used=self.used(),active=self.bitmap().bit_count(),active_capacity=self.R,bitmap_bytes=len(self.mask),directory_bytes=len(self.dir),allocated_packed_bytes=len(self.buf)+len(self.dir)+len(self.mask),stats=dict(self.stat))

def largest_sparse_payload(K,R,total):
    assert 0<=R<=K and total>=0
    base=(K+7)//8;lo=0;hi=total
    if base+R+1>total:return None
    while lo<hi:
        m=(lo+hi+1)//2
        if m+base+(R+1)*width(m)<=total:lo=m
        else:hi=m-1
    return lo,base+(R+1)*width(lo)
