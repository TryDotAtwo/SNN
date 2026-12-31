"""Lossless bank snapshots. No predictive pooling/inferred probabilities.
Only exact count/ticket values and canonical encodings; actual byte prices."""
from math import comb
from collections import Counter
from fractions import Fraction as F

def width(n):return max(1,(int(n).bit_length()+7)//8)
def bits(n):assert n>=1;return (n-1).bit_length()
def var(n):
    assert isinstance(n,int)and n>=0
    z=bytearray()
    while n>=128:z.append((n&127)|128);n>>=7
    z.append(n);return bytes(z)
def unvar(b,p):
    n=0;sh=0
    while True:
        if p>=len(b):raise ValueError('truncated varint')
        q=b[p];p+=1;n|=(q&127)<<sh
        if q<128:
            if sh and q==0:raise ValueError('noncanonical varint')
            return n,p
        sh+=7
def take(b,p,n):
    assert 0<=p<=p+n<=len(b)
    return int.from_bytes(b[p:p+n],'little'),p+n
def rank_subset(S):
    assert tuple(S)==tuple(sorted(set(S))) and all(x>=0 for x in S)
    return sum(comb(x,i+1)for i,x in enumerate(S))
def unrank_subset(A,k,z):
    assert 0<=k<=A and 0<=z<comb(A,k)
    S=[];h=A
    for i in range(k,0,-1):
        lo=i-1;hi=h-1
        while lo<hi:
            m=(lo+hi+1)//2
            if comb(m,i)<=z:lo=m
            else:hi=m-1
        S.append(lo);z-=comb(lo,i);h=lo
    assert z==0;return tuple(reversed(S))
def rank_comp(C):
    assert all(c>0 for c in C)
    n=sum(C);r=[];p=0
    for c in C[:-1]:p+=c;r.append(p-1)
    return rank_subset(r)
def unrank_comp(n,k,z):
    assert 1<=k<=n
    s=unrank_subset(n-1,k-1,z);V=(0,)+tuple(i+1 for i in s)+(n,)
    return tuple(b-a for a,b in zip(V,V[1:]))
def pack(Fs):
    x=0;p=0
    for v,w in Fs:assert 0<=v<(1<<w);x|=v<<p;p+=w
    return x.to_bytes((p+7)//8,'little')
def unpack_fields(b,p,ws):
    n=sum(ws);v,e=take(b,p,(n+7)//8);out=[]
    for w in ws:out.append(v&((1<<w)-1));v>>=w
    assert not v
    return tuple(out),e

class Codec:
    def __init__(self,A,D,prior):
        self.A=A;self.D=D;self.prior=tuple(prior);self.J=len(prior)
        assert A>=1 and 1<=self.J<=D and sum(prior)==D and min(prior)>0
        self.sw=width(A-1);self.tw=width(D-self.J+1);self.tb=bits(comb(D-1,self.J-1))
    def canonical(self,C,W):
        C=tuple(sorted((int(y),int(n))for y,n in C.items()if n))
        assert all(0<=y<self.A and n>0 for y,n in C) and len({y for y,n in C})==len(C)
        W=tuple(W);assert len(W)==self.J and min(W)>0 and sum(W)==self.D
        return C,W
    def count_sizes(self,C):
        A=self.A;k=len(C);n=sum(c for _,c in C)
        if not k:return {'zero':1}
        w=width(max(c for _,c in C));h=1+len(var(n))+len(var(w))
        nr=bits(comb(A,k));nc=bits(comb(n-1,k-1))
        return dict(dense=h+A*w,record=h+len(var(k))+k*(self.sw+w),bitmap=h+(A+7)//8+k*w,rank=1+len(var(n))+len(var(k))+(nr+nc+7)//8)
    def ticket_sizes(self,W):
        if W==self.prior:return {'prior':1}
        return {'direct':1+self.J*self.tw,'rank':1+(self.tb+7)//8}
    def sizes(self,C,W):
        C,W=self.canonical(C,W)
        if not C and W==self.prior:return {('implicit','prior'):0}
        return {(c,t):a+b for c,a in self.count_sizes(C).items()for t,b in self.ticket_sizes(W).items()}
    def count_blob(self,C,mode):
        A=self.A;k=len(C);n=sum(c for _,c in C)
        if mode=='zero':assert not k;return b'\0'
        assert k
        w=width(max(c for _,c in C));prefix=var(n)+var(w)
        if mode=='dense':
            D=dict(C);return b'\1'+prefix+b''.join(D.get(y,0).to_bytes(w,'little')for y in range(A))
        if mode=='record':return b'\2'+prefix+var(k)+b''.join(y.to_bytes(self.sw,'little')+c.to_bytes(w,'little')for y,c in C)
        if mode=='bitmap':
            bm=sum(1<<y for y,c in C).to_bytes((A+7)//8,'little')
            return b'\3'+prefix+bm+b''.join(c.to_bytes(w,'little')for y,c in C)
        assert mode=='rank';nr=bits(comb(A,k));nc=bits(comb(n-1,k-1))
        return b'\4'+var(n)+var(k)+pack(((rank_subset(tuple(y for y,c in C)),nr),(rank_comp(tuple(c for y,c in C)),nc)))
    def ticket_blob(self,W,mode):
        if mode=='prior':assert W==self.prior;return b'\0'
        if mode=='direct':return b'\1'+b''.join(x.to_bytes(self.tw,'little')for x in W)
        assert mode=='rank';return b'\2'+rank_comp(W).to_bytes((self.tb+7)//8,'little')
    def encode(self,C,W,key):
        C,W=self.canonical(C,W);c,t=key
        if c=='implicit':assert not C and W==self.prior;return b''
        return self.count_blob(C,c)+self.ticket_blob(W,t)
    def options(self,C,W):
        return {k:self.encode(C,W,k)for k in self.sizes(C,W)}
    def _header(self,b):
        assert b
        mode=b[0];p=1
        if mode==0:return mode,0,0,0,p,None
        n,p=unvar(b,p)
        if mode==4:
            k,p=unvar(b,p);assert 1<=k<=min(self.A,n)
            (sr,cr),p=unpack_fields(b,p,(bits(comb(self.A,k)),bits(comb(n-1,k-1))))
            return mode,n,k,0,p,(sr,cr)
        w,p=unvar(b,p);assert w>0
        if mode==1:return mode,n,self.A,w,p,None
        if mode==2:k,p=unvar(b,p);assert 1<=k<=self.A;return mode,n,k,w,p,None
        assert mode==3
        bm,p=take(b,p,(self.A+7)//8);assert bm>>self.A==0
        return mode,n,bm.bit_count(),w,p,bm
    def decode(self,b):
        if not b:return Counter(),self.prior
        mode,n,k,w,p,e=self._header(b);C=Counter()
        if mode==4:
            sr,cr=e;C.update(dict(zip(unrank_subset(self.A,k,sr),unrank_comp(n,k,cr))))
        elif mode==3:
            for y in range(self.A):
                if e>>y&1:c,p=take(b,p,w);assert c;C[y]=c
        elif mode==2:
            last=-1
            for _ in range(k):
                y,p=take(b,p,self.sw);c,p=take(b,p,w);assert last<y<self.A and c;C[y]=c;last=y
        elif mode==1:
            for y in range(self.A):
                c,p=take(b,p,w)
                if c:C[y]=c
        else:assert mode==0
        assert sum(C.values())==n
        t=b[p];p+=1
        if t==0:W=self.prior
        elif t==1:
            W=tuple(int.from_bytes(b[p+i*self.tw:p+(i+1)*self.tw],'little')for i in range(self.J));p+=self.J*self.tw
        else:
            assert t==2;z,p=take(b,p,(self.tb+7)//8);W=unrank_comp(self.D,self.J,z)
        assert p==len(b) and min(W)>0 and sum(W)==self.D
        return C,W
    def ticket(self,b):
        if not b:return self.prior
        m,n,k,w,p,e=self._header(b)
        if m==1 or m==3:p+=k*w
        elif m==2:p+=k*(self.sw+w)
        t=b[p];p+=1
        if t==0:W=self.prior
        elif t==1:W=tuple(int.from_bytes(b[p+i*self.tw:p+(i+1)*self.tw],'little')for i in range(self.J));p+=self.J*self.tw
        else:assert t==2;z,p=take(b,p,(self.tb+7)//8);W=unrank_comp(self.D,self.J,z)
        assert p==len(b) and min(W)>0 and sum(W)==self.D
        return W
    def point(self,b,y):
        """Exact local total and one count; no dense histogram reconstruction
        for dense/record/bitmap codecs. Rank codec uses exact unranking."""
        assert 0<=y<self.A
        if not b:return 0,0
        m,n,k,w,p,e=self._header(b)
        if m==0:return n,0
        if m==1:return n,take(b,p+y*w,w)[0]
        if m==3:
            if not (e>>y&1):return n,0
            j=(e&((1<<y)-1)).bit_count();return n,take(b,p+j*w,w)[0]
        if m==2:
            stride=self.sw+w;i=0;j=k
            while i<j:
                d=(i+j)//2;x=take(b,p+d*stride,self.sw)[0]
                if x<y:i=d+1
                else:j=d
            if i<k and take(b,p+i*stride,self.sw)[0]==y:return n,take(b,p+i*stride+self.sw,w)[0]
            return n,0
        sr,cr=e;S=unrank_subset(self.A,k,sr)
        return n,unrank_comp(n,k,cr)[S.index(y)]if y in S else 0
    def future_upper_bytes(self,C,W,h,mode,tmode):
        """Safe row payload for every possible continuation of <=h local
        visits, for fixed count codec and ticket format. n/k/count growth
        not predicted from observed frequency. Includes headers.
        """
        C,W=self.canonical(C,W);n=sum(c for y,c in C);k=len(C);A=self.A
        assert h>=0
        if h==0:return self.sizes(dict(C),W)[(mode,tmode)]
        nn=n+h;kk=min(A,k+h);ww=width(max((c for y,c in C),default=0)+h)
        hdr=1+len(var(nn))+len(var(ww));t=1+(self.J*self.tw if tmode=='direct' else (self.tb+7)//8 if tmode=='rank' else max(self.J*self.tw,(self.tb+7)//8))
        if mode=='dense':return hdr+A*ww+t
        if mode=='bitmap':return hdr+(A+7)//8+kk*ww+t
        if mode=='record':return hdr+len(var(kk))+kk*(self.sw+ww)+t
        if mode=='rank':
            # binom(A,k') max at k' closest A/2 over feasible range,
            # compositions binom(nn-1,k'-1) similarly, safe independent maxima.
            a=max(1,k);b=kk
            def max_closest(N,l,r):
                l=max(0,l);r=min(N,r);assert l<=r
                return comb(N,min(max(N//2,l),r))
            sr=max_closest(A,a,b);cr=max_closest(nn-1,a-1,b-1)
            return 1+len(var(nn))+len(var(kk))+(bits(sr)+bits(cr)+7)//8+t
        raise ValueError('reserve needs nonempty count codec')
