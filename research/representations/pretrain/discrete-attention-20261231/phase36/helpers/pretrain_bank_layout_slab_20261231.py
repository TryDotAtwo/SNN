"""Alternative exact packed slab and copy-on-write ticket pool.
Reservations are explicit horizon-derived capacities, not learned guesses."""
from collections import Counter
from bank_layout_codec import width,rank_comp,unrank_comp
from bank_layout_arena import Capacity
import ctypes

class Slab:
    def __init__(self,K,capacity,scratch_cap=None):
        assert K>=1 and capacity>=0
        self.K=K;self.cap=capacity;self.w=width(capacity);self.buf=bytearray(capacity);self.dir=bytearray(3*K*self.w)
        self.scratch_cap=scratch_cap;self.stat=Counter()
    def get(self,i):
        assert 0<=i<self.K;w=self.w;p=3*w*i
        return tuple(int.from_bytes(self.dir[p+j*w:p+(j+1)*w],'little')for j in range(3))
    def set(self,i,o,n,c):
        assert 0<=n<=c<=self.cap and 0<=o<=self.cap-c
        w=self.w;p=3*w*i
        self.dir[p:p+3*w]=o.to_bytes(w,'little')+n.to_bytes(w,'little')+c.to_bytes(w,'little')
        self.stat['directory_writes']+=1
    def view(self,i):
        o,n,c=self.get(i);return memoryview(self.buf)[o:o+n]
    def read(self,i):return bytes(self.view(i))
    def used(self):return sum(self.get(i)[1]for i in range(self.K))
    def reserved(self):return sum(self.get(i)[2]for i in range(self.K))
    def intervals(self,exclude=()):
        E=set(exclude);return sorted((o,o+c,i,n,c)for i in range(self.K)if i not in E for o,n,c in (self.get(i),)if c)
    def replace(self,i,z,reserve=None):
        z=bytes(z);o,n,c=self.get(i);r=max(len(z),0 if reserve is None else reserve)
        if self.scratch_cap is not None and len(z)>self.scratch_cap:raise Capacity('incoming slab scratch')
        # New reading uses exact state; old capacity can stay when sufficient.
        if len(z)==0 and r==0:self.set(i,0,0,0);return
        if r<=c:
            self.buf[o:o+len(z)]=z;self.set(i,o,len(z),c);self.stat['in_place']+=1;self.stat['replacement_bytes']+=len(z);return
        I=self.intervals((i,));free=[];p=0
        for a,b,j,n0,c0 in I:
            if a>p:free.append((a-p,p))
            p=b
        if p<self.cap:free.append((self.cap-p,p))
        scratch=(5*len(I)+2*len(free))*self.w+len(z)
        if self.scratch_cap is not None and scratch>self.scratch_cap:raise Capacity('logical gap scratch')
        self.stat['max_logical_scratch']=max(self.stat['max_logical_scratch'],scratch)
        fit=[(n0,p0)for n0,p0 in free if n0>=r]
        if fit:
            _,j=min(fit);self.buf[j:j+len(z)]=z;self.set(i,j,len(z),r);self.stat['gap_allocations']+=1;self.stat['replacement_bytes']+=len(z);return
        # Exact fallback: compact actual live rows; if reserve cannot fit,
        # discard reservations rather than data. May retain requested reserve
        # only if admitted by actual capacity.
        self.bulk_replace({i:z},{i:r})
    def bulk_replace(self,updates,reserves=None):
        U={int(i):bytes(z)for i,z in updates.items()};assert all(0<=i<self.K for i in U)
        if not U:return
        reserves=reserves or {}
        I=self.intervals(U);s=sum(n for a,b,i,n,c in I)+sum(map(len,U.values()))
        if s>self.cap:raise Capacity(('slab live',s,self.cap))
        scratch=5*len(I)*self.w+sum(map(len,U.values()))
        if self.scratch_cap is not None and scratch>self.scratch_cap:raise Capacity('logical slab scratch')
        desired=sum(c for a,b,i,n,c in I)+sum(max(len(z),reserves.get(i,len(z)))for i,z in U.items())
        keep=desired<=self.cap
        addr=ctypes.addressof(ctypes.c_char.from_buffer(self.buf)) if self.cap else None
        p=0;moved=0
        # Sorted old offsets; new start never moves right for unaffected rows.
        # All changed row encodings are external, so their old ranges disposable.
        for a,b,i,n,c in I:
            r=c if keep else n
            assert p<=a
            if p!=a and n:ctypes.memmove(addr+p,addr+a,n);moved+=n
            self.set(i,p,n,r);p+=r
        for i,z in sorted(U.items()):
            r=max(len(z),reserves.get(i,len(z)))if keep else len(z)
            self.buf[p:p+len(z)]=z;self.set(i,p if r else 0,len(z),r);p+=r
        assert p<=self.cap
        self.stat['compactions']+=1;self.stat['bytes_moved']+=moved;self.stat['replacement_bytes']+=sum(map(len,U.values()))
        self.stat['reservations_dropped']+=int(not keep)
        self.stat['max_logical_scratch']=max(self.stat['max_logical_scratch'],scratch)
    def ledger(self):return dict(capacity=self.cap,used=self.used(),reserved=self.reserved(),directory_bytes=len(self.dir),allocated_packed_bytes=len(self.dir)+len(self.buf),stats=dict(self.stat))

def largest_payload(K,total,kind):
    """Largest buffer cap under declared contiguous-buffer payload ceiling.
    Directory width depends on actual cap, not a fitted threshold."""
    assert K>=1 and total>=0 and kind in ('compact','slab')
    n=K+1 if kind=='compact' else 3*K
    lo=0;hi=total
    if n>total:return None
    while lo<hi:
        m=(lo+hi+1)//2
        if m+n*width(m)<=total:lo=m
        else:hi=m-1
    return lo,n*width(lo)

class TicketPool:
    """Exact COW ticket values with an implicit immutable prior (ID0).
    Fixed logical pointer/entry/refcount widths from the admitted inventory.
    Python lookup/free containers separately charged; no RSS cap claim."""
    def __init__(self,K,D,prior,max_values):
        self.K=K;self.D=D;self.prior=tuple(prior);self.J=len(prior);self.cap=max_values
        assert K>=1 and max_values>=0 and sum(prior)==D and min(prior)>0
        from math import comb
        self.pw=width(max_values);self.rw=width(K);self.vw=(max(0,(comb(D-1,self.J-1)-1).bit_length())+7)//8
        self.ids=bytearray(K*self.pw);self.refs=bytearray(max_values*self.rw);self.values=bytearray(max_values*self.vw)
        self.book={};self.free=list(range(max_values,0,-1));self.stat=Counter()
    def getid(self,i):
        p=i*self.pw;return int.from_bytes(self.ids[p:p+self.pw],'little')
    def setid(self,i,j):
        p=i*self.pw;self.ids[p:p+self.pw]=j.to_bytes(self.pw,'little')
    def ref(self,j):
        assert 1<=j<=self.cap;p=(j-1)*self.rw;return int.from_bytes(self.refs[p:p+self.rw],'little')
    def setref(self,j,r):
        p=(j-1)*self.rw;self.refs[p:p+self.rw]=r.to_bytes(self.rw,'little')
    def val(self,j):
        if not j:return self.prior
        p=(j-1)*self.vw;z=int.from_bytes(self.values[p:p+self.vw],'little');return unrank_comp(self.D,self.J,z)
    def get(self,i):return self.val(self.getid(i))
    def put(self,j,W):
        p=(j-1)*self.vw;self.values[p:p+self.vw]=rank_comp(W).to_bytes(self.vw,'little')
    def update(self,i,W):
        W=tuple(W);assert len(W)==self.J and min(W)>0 and sum(W)==self.D
        j=self.getid(i);old=self.val(j)
        if old==W:return
        if W==self.prior:k=0
        elif W in self.book:k=self.book[W]
        elif j and self.ref(j)==1:
            # Reuse unaliased old slot atomically; no other logical row sees.
            del self.book[old];self.book[W]=j;self.put(j,W);self.stat['private_reuse']+=1;return
        else:
            if not self.free:raise Capacity('ticket pool distinct values')
            k=self.free.pop();assert self.ref(k)==0;self.put(k,W);self.book[W]=k
        if k:self.setref(k,self.ref(k)+1)
        self.setid(i,k)
        if j:
            r=self.ref(j)-1;self.setref(j,r)
            if not r:del self.book[old];self.free.append(j)
        self.stat['cow_updates']+=1
    def ledger(self):
        return dict(logical_packed_bytes=len(self.ids)+len(self.refs)+len(self.values),pointer_bytes=len(self.ids),reserved_entries=self.cap,occupied_entries=len(self.book),value_width=self.vw,ref_width=self.rw,stats=dict(self.stat))
def ticket_pool_plan(values,D,prior):
    """Snapshot comparison with actual distinct value count. For dynamic
    pool growth, caller separately admits reserve and lookup/free metadata."""
    W=tuple(map(tuple,values));J=len(prior);K=len(W);Q=len(set(W)-{tuple(prior)})
    from math import comb
    b=((comb(D-1,J-1)-1).bit_length()+7)//8
    r=min(width(D-J+1)*J,b);direct=r*K;n=sum(x!=tuple(prior)for x in W)
    implicit=0 if not n else (K+7)//8+r*n
    ptr=K*width(Q);pool=Q*(b+width(K));choices={'direct':direct,'implicit_bitmap':implicit,'intern':ptr+pool}
    return dict(direct_fixed_payload=direct,implicit_prior_payload=implicit,intern_fixed_payload=ptr+pool,distinct_nonprior=Q,choose=min(choices,key=lambda k:(choices[k],k)))
