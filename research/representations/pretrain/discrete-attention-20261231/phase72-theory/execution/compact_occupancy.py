"""Exact compact occupancy equivalence key for PAC-style fixed weighted paths.
No data access/model learning. Standard integer arithmetic and bytes only.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import gcd,lcm
from sys import getsizeof

def ex(x):
    if type(x) not in (int,F):raise ValueError("exact rational")
    return F(x)

def packu(v):
    if type(v)!=int or v<0:raise ValueError("varuint")
    z=bytearray()
    while v>=128:z.append((v&127)|128);v>>=7
    z.append(v);return bytes(z)

def readu(s,i):
    v=0;b=0
    while i<len(s):
        a=s[i];i+=1;v|=(a&127)<<b
        if not a&128:return v,i
        b+=7
    raise ValueError("truncated varuint")

def little(v):return v.to_bytes((v.bit_length()+7)//8,"little")
def words(v):return (v.bit_length()+63)//64

def inds(v):
    """Adaptive sparse low-bit vs one byte conversion; exact increasing IDs."""
    n=v.bit_count()
    if n*max(1,words(v))<=(v.bit_length()+7)//8+n:
        while v:
            z=v&-v;yield z.bit_length()-1;v^=z
    else:
        for b,x in enumerate(little(v)):
            while x:
                z=x&-x;yield b*8+z.bit_length()-1;x^=z

def mask(ids):
    ids=tuple(ids);a=bytearray((max(ids,default=-1)+8)//8)
    for i in ids:a[i>>3]|=1<<(i&7)
    return int.from_bytes(a,"little")

def primitive(row):
    d=defaultdict(F)
    for p,x in row:
        x=ex(x)
        if type(p)!=int or p<0 or x<=0:raise ValueError("path weight")
        d[p]+=x
    if not d:return ()
    h=lcm(*(x.denominator for x in d.values()));a=tuple((p,int(x*h))for p,x in sorted(d.items()))
    g=gcd(*(x for p,x in a))
    return tuple((p,x//g)for p,x in a)

def sparse_wire(v):
    z=bytearray();old=-1
    for i in inds(v):z+=packu(i-old-1);old=i
    return bytes(z)

def read_sparse(z):
    x=0;i=0;p=-1
    while i<len(z):
        a,i=readu(z,i);p+=1+a;x|=1<<p
    return x

class CompactOccupancy:
    """Exact observed equivalence: key(S)==key(T) iff all original
    normalized weighted context occupancies agree. No global semantic quotient.
    D.paths and D.obs match path_action_controller.Data.
    """
    def __init__(self,D,*,compact=True):
        self.D=D;self.P=len(D.paths);self.compact=compact
        rows=tuple(primitive(I)for B,y,I,n in D.obs)
        if any(p>=self.P for r in rows for p,w in r):raise ValueError("path id")
        singleton={r[0][0]for r in rows if len(r)==1}
        self.single=mask(singleton);self.single_count=len(singleton)
        residual=[];rid={};self.decode_rows=[];off=0;self.fields=[]
        for r in rows:
            known=tuple((p,w)for p,w in r if p in singleton)
            rest=tuple((p,w)for p,w in r if p not in singleton)
            scale=gcd(*(w for p,w in rest))if rest else 0
            j=None
            if rest:
                u=tuple((p,w//scale)for p,w in rest)
                if u not in rid:
                    rid[u]=len(residual);residual.append(u)
                    den=sum(w for p,w in u);width=den.bit_length()
                    self.fields.append((off,width,den));off+=width
                j=rid[u]
            self.decode_rows.append((known,j,scale,sum(w for p,w in r)))
        self.width=off;inc=defaultdict(int);self.full_pack=0
        self.single_inv=defaultdict(list);self.residual_inv=defaultdict(list)
        for i,(known,j,g,d)in enumerate(self.decode_rows):
            for p,w in known:self.single_inv[p].append((i,w))
            if j is not None:self.residual_inv[j].append((i,g))
        self.max_single_degree=max(map(len,self.single_inv.values()),default=0)
        self.max_residual_degree=max(map(len,self.residual_inv.values()),default=0)
        for u,(o,w,den)in zip(residual,self.fields):
            self.full_pack+=den<<o
            for p,v in u:inc[p]+=v<<o
        self.inc=dict(inc);self.unknown=mask(inc)
        self.unknown_count=len(inc);self.max_inc_words=max((words(v)for v in inc.values()),default=0)
        group=defaultdict(list)
        for p,v in inc.items():group[v].append(p)
        self.group_masks=tuple((v,mask(ids))for v,ids in group.items())
        self.group_work=sum(words(m)+words(v)for v,m in self.group_masks)
        self.named=dict(paths=self.P,single_paths=self.single_count,residual_rows=len(residual),residual_bits=off,
                        residual_path_records=sum(map(len,residual)),incidence_words=sum(words(v)for v in inc.values()),
                        group_mask_words=sum(words(m)for v,m in self.group_masks),
                        decode_records=sum(len(a)+(j is not None)for a,j,g,d in self.decode_rows),
                        reverse_decode_records=sum(map(len,self.single_inv.values()))+sum(map(len,self.residual_inv.values())))
    def residual_pack(self,S):
        S=S&self.unknown;n=S.bit_count();c=self.unknown_count-n
        # Work estimate counts iteration and packed additions. Selector is
        # a structural operation estimate, not an exact wall-time ordering.
        f=lambda z,k:min(k*max(1,words(z)),(z.bit_length()+7)//8+k)+k*max(1,self.max_inc_words)
        other=self.unknown^S
        a=f(S,n);b=f(other,c)
        if min(a,b)<=self.group_work:
            if a<=b:return sum(self.inc[p]for p in inds(S))
            return self.full_pack-sum(self.inc[p]for p in inds(other))
        return sum(v*(S&m).bit_count()for v,m in self.group_masks)
    def single_wire(self,S):
        s=S&self.single;z=b'\0'+little(s)
        if not self.compact:return z
        # Lower bound one byte per sparse id; skip alternatives that cannot
        # beat dense. Dense wins byte ties, then positive sparse then inverse.
        if s.bit_count()+1<len(z):
            a=b'\1'+sparse_wire(s)
            if (len(a),a)<(len(z),z):z=a
        x=self.single^s
        if x.bit_count()+1<len(z):
            a=b'\2'+sparse_wire(x)
            if (len(a),a)<(len(z),z):z=a
        return z
    def key(self,S):
        if type(S)!=int or S<0 or S.bit_length()>self.P:raise ValueError("endpoint bitset")
        z=self.single_wire(S);v=self.residual_pack(S)
        return packu(len(z))+z+little(v)
    def decode(self,key):
        n,j=readu(key,0)
        if n<1 or j+n>len(key):raise ValueError("key frame")
        z=key[j:j+n];v=int.from_bytes(key[j+n:],"little")
        if z[0]==0:s=int.from_bytes(z[1:],"little")
        elif z[0]==1:s=read_sparse(z[1:])
        elif z[0]==2:s=self.single^read_sparse(z[1:])
        else:raise ValueError("key mode")
        if s&~self.single or v.bit_length()>self.width:raise ValueError("key range")
        U=tuple((v>>o)&((1<<w)-1)for o,w,d in self.fields)
        if any(x>d for x,(_,_,d)in zip(U,self.fields)):raise ValueError("residual range")
        return s,U
    def iter_occupancy(self,key):
        s,U=self.decode(key);b=little(s)
        for known,j,g,d in self.decode_rows:
            v=sum(w for p,w in known if p//8<len(b)and b[p//8]>>(p%8)&1)
            if j is not None:v+=g*U[j]
            yield F(v,d)if d else F(0)
    def occupancy(self,key):return tuple(self.iter_occupancy(key))
    def iter_active(self,key):
        """Exact positive observation occupancies only, sorted by obs id."""
        s,U=self.decode(key);num=defaultdict(int)
        # Positive numerator contributions only; no cancellation or omitted row.
        for p in inds(s):
            for i,w in self.single_inv[p]:num[i]+=w
        for j,v in enumerate(U):
            if v:
                for i,g in self.residual_inv[j]:num[i]+=g*v
        for i,v in sorted(num.items()):
            if v:yield i,F(v,self.decode_rows[i][3])
    def groups(self,key,include_zero=False):
        """Group equal exact e by observation-ID mask; default positive only."""
        g=defaultdict(list);all_active=[]
        for i,e in self.iter_active(key):g[e].append(i);all_active.append(i)
        out=[(e,mask(ids))for e,ids in sorted(g.items())]
        if include_zero:
            z=((1<<len(self.decode_rows))-1)^mask(all_active)
            if z:out.insert(0,(F(0),z))
        return tuple(out)
    def payload_bytes(self,key):return len(key)
    def factors(self,key,bits,tickets):
        D=1<<bits;T=tuple(tickets);K=sum(T)
        if len(T)!=self.D.C or any(type(x)!=int or x<0 for x in T)or not 0<K<D:raise ValueError("proper tickets")
        for (B,y,I,n),e in zip(self.D.obs,self.iter_occupancy(key)):
            yield 1+e*F(T[y]/B[y]-K,D),n

class CompactBank:
    """Retain only actual min action wire per exact observed occupancy.
    No raw or checkpoint optimizer. Caller decodes chosen wire; no dense E/A copies.
    A cap refusal is incomplete bank, never exclusion of unknown candidates.
    """
    def __init__(self,C,byte_cap=None):
        self.C=C;self.cap=byte_cap;self.bank={};self.payload=0;self.objects=0;self.offers=0;self.collisions=0
    def offer_key(self,k,w):
        self.offers+=1
        if not isinstance(k,bytes)or not isinstance(w,bytes):raise ValueError("keys/wires")
        old=self.bank.get(k)
        if old is not None:
            self.collisions+=1
            if (len(old),old)<=(len(w),w):return False
            dp=len(w)-len(old);do=getsizeof(w)-getsizeof(old)
        else:dp=len(k)+len(w);do=getsizeof(k)+getsizeof(w)
        # Exact shallow retained object sizes after insertion, not process RSS.
        self.bank[k]=w
        if self.cap is not None and self.objects+do+getsizeof(self.bank)>self.cap:
            if old is not None:self.bank[k]=old
            else:del self.bank[k]
            # Dict allocation can persist; caller must charge even refused insert.
            raise MemoryError("compact bank shallow bytes")
        self.payload+=dp;self.objects+=do
        return True
    def offer(self,S,w):
        return self.offer_key(self.C.key(S),w)
    def stats(self):
        return dict(unique=len(self.bank),offers=self.offers,collisions=self.collisions,payload_bytes=self.payload,
                    shallow_bytes=self.objects+getsizeof(self.bank))
