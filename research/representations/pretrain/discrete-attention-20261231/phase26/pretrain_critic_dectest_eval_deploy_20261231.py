"""Standalone raw terminal native/control deployment for NVT2 + matched arms.
No training parser/Decimal semantics. Base callback exact raw next-byte law.
"""
from fractions import Fraction as F
from dataclasses import dataclass
import re,hashlib,heapq
H=b' \t';W=b' \t\r\n\f\v';V=b'\r\n\f\v';PAD=256
TOK=re.compile(rb'\S+')
class Reader:
    def __init__(self,w):self.w=w;self.i=0
    def get(self,n):
        x=self.w[self.i:self.i+n]
        if len(x)!=n:raise ValueError('truncated')
        self.i+=n;return x
    def u(self):
        v=0;s=0
        while True:
            x=self.get(1)[0];v|=(x&127)<<s
            if x<128:return v
            s+=7
    def field(self):return self.get(self.u())
    def mode(self):
        t=self.get(1)[0]
        if t==0:return None
        if t!=1:raise ValueError('mode')
        g=self.get(1)[0];y=self.field()
        if not 0<g<256 or any(a in W for a in y):raise ValueError('mode value')
        return y,g

def cols(args,o):
    k=len(args);L=max(map(len,args),default=0);A=[]
    for i,a in enumerate(args):
        a=a[::-1] if o&(1<<i) else a;p=(PAD,)*(L-len(a))
        A.append(p+tuple(a) if o&(1<<(k+i)) else tuple(a)+p)
    return tuple(zip(*A))

@dataclass
class Terminal:
    kind:bytes;position:int;bound:bytes;key:bytes;arity:int;space:int
    o:int=0;K:int=1;T:object=None;modes:object=None
    extra:object=None;wire_sha256:str=''
    @classmethod
    def load(cls,w):
        if isinstance(w,str):w=bytes.fromhex(w)
        r=Reader(w);magic=r.get(4);pos=r.u();b,k=r.field(),r.field();a=r.u();s=r.get(1)[0]
        if not a or not b or not k or s not in H or any(x in W for x in b+k):raise ValueError('source key')
        z=cls(magic,pos,b,k,a,s,wire_sha256=hashlib.sha256(w).hexdigest())
        if magic==b'NVT2':
            o,K,n=r.u(),r.u(),r.u();T={}
            if o>=1<<(2*a) or not K:raise ValueError('topology')
            for _ in range(n):
                p=r.u();u=tuple(r.u() for i in range(a));q=r.u()
                if p>=K or q>=K or p==q or any(x>PAD for x in u) or (p,u) in T:raise ValueError('transition')
                T[p,u]=q
            z.o=o;z.K=K;z.T=T;z.modes=tuple(r.mode() for _ in range(K))
        elif magic in (b'TUP1',b'CTX1',b'POS1'):
            if magic==b'CTX1':z.extra=r.field()
            elif magic==b'POS1':
                z.o=r.u();side=r.get(1)[0];p=r.u()
                if side>1 or z.o>=1<<(2*a):raise ValueError('position')
                z.extra=(side,p)
            T={}
            for _ in range(r.u()):
                if magic==b'TUP1':key=tuple(r.field() for i in range(a))
                elif magic==b'CTX1':key=r.field()
                else:key=tuple(r.u() for i in range(a))
                if key in T:raise ValueError('duplicate lookup')
                T[key]=r.mode()
            z.T=T
        elif magic==b'CAP1':
            j=r.u();p,s0=r.field(),r.field();parts=tuple(r.field() for _ in range(r.u()));g=r.get(1)[0]
            if j>=a or len(parts)<2 or not 0<g<256:raise ValueError('capture')
            z.extra=(j,p,s0,parts,g)
        else:raise ValueError('magic')
        if r.i!=len(w):raise ValueError('extra wire')
        return z
    def mode(self,args,ctx):
        if len(args)!=self.arity:return None
        if self.kind==b'NVT2':
            s=0
            for u in cols(args,self.o):s=self.T.get((s,u),s)
            return self.modes[s]
        if self.kind==b'TUP1':return self.T.get(tuple(args))
        if self.kind==b'CTX1':return self.T.get(dict(ctx).get(self.extra,b''))
        if self.kind==b'POS1':
            side,p=self.extra;C=cols(args,self.o);u=C[-1-p if side else p] if len(C)>p else (PAD+1,)*self.arity
            return self.T.get(u)
        j,p,s,parts,g=self.extra;a=args[j]
        if len(a)<=len(p)+len(s) or not a.startswith(p) or not a.endswith(s):return None
        y=a[len(p):len(a)-len(s) if s else len(a)].join(parts)
        return (y,g) if all(x not in W for x in y) else None
    def sites(self,x,include_abstain=False):
        # Same raw byte lexer/line framing and causal consumed marker. No
        # reading result or quote normalization to choose mode.
        ctx={};off=0;out=[]
        for line in x.splitlines(keepends=True):
            T=list(TOK.finditer(line));R=[m.group() for m in T]
            if len(R)==2 and R[0].endswith(b':'):ctx[R[0]]=R[1]
            j=self.position+self.arity+1
            if j<len(T) and R[self.position]==self.key and R[j]==self.bound:
                q=T[j].end()
                if q<len(line) and line[q]==self.space:
                    args=tuple(R[self.position+1:j]);m=self.mode(args,tuple(sorted(ctx.items())))
                    if m is not None or include_abstain:out.append((off+q+1,args,m))
            off+=len(line)
        assert off==len(x)
        return out
    @staticmethod
    def atom(x,p,y,base):
        # return (end,p_native,completed); incompatible probability0.
        T=len(x);i=p;v=F(1)
        while i<T and x[i] in H:v*=F(base(x[:i],x[i]));i+=1
        if i==T:return T,v,False # leading whitespace prefix
        v*=1-sum(F(base(x[:i],a)) for a in H)
        n=min(len(y),T-i)
        if x[i:i+n]!=y[:n]:return T,F(0),False
        if T-i<=len(y):return T,v,False # y prefix, marker not observed
        e=i+len(y);m=V if not y else W
        if x[e] not in m:return T,F(0),False
        q=sum(F(base(x[:e],a)) for a in m);assert q>0
        return e+1,v*F(base(x[:e],x[e]))/q,True
    def evidence(self,x,base):
        # Sparse relative stopped-atom DAG. Between causal source starts
        # the base boundary factor stays unchanged; retain native jump
        # endpoints, not one huge Fraction at every raw byte.
        T=len(x);A=F(1);pending=F(0);cache={};jumps=[]
        for p,args,m in self.sites(x):
            if p==T:break # no observed atom byte yet; branches sum1
            while jumps and jumps[0][0]<=p:A+=heapq.heappop(jumps)[1]
            y,g=m;g=F(g,256);old=A;A*=1-g
            e,q,done=self.atom(x,p,y,base)
            if not q:continue
            b=F(1)
            for i in range(p,e):
                if i not in cache:cache[i]=F(base(x[:i],x[i]))
                b*=cache[i]
            v=old*g*q/b
            if done:heapq.heappush(jumps,(e,v))
            else:pending+=v
        return A+pending+sum(v for e,v in jumps)
    def next_law(self,x,base):
        r=self.evidence(x,base);assert r>0
        z=tuple(F(base(x,y))*self.evidence(x+bytes([y]),base)/r for y in range(256))
        assert sum(z)==1;return z

class Base:
    """Portable GBG1 exact WB byte base and deterministic raw reconstruction."""
    def __init__(self,w):
        import gzip
        r=Reader(gzip.decompress(w))
        if r.get(4)!=b'GBG1':raise ValueError('base magic')
        self.order=r.get(1)[0];self.B={};self.cache={}
        for _ in range(r.u()):
            n=r.get(1)[0];h=int.from_bytes(r.get(n),'big');C={}
            for j in range(r.u()):
                y=r.get(1)[0];v=r.u()
                if y in C or not v:raise ValueError('base count')
                C[y]=v
            self.B[n,h]=(sum(C.values()),len(C),C)
        if r.i!=len(r.w) or (0,0) not in self.B:raise ValueError('base wire')
        self.sha=hashlib.sha256(w).hexdigest()
    def __call__(self,prefix,y):
        k=min(self.order,len(prefix));h=int.from_bytes(prefix[-k:],'big') if k else 0;key=(k,h,y)
        if key in self.cache:return self.cache[key]
        n,z,C=self.B[0,0];a=F(2*C.get(y,0)+1,2*n+256)
        for j in range(1,k+1):
            row=self.B.get((j,h&((1<<(8*j))-1)))
            if row:
                n,z,C=row;a=(C.get(y,0)+z*a)/(n+z)
        self.cache[key]=a;return a
    @staticmethod
    def rebuild(docs,order=4):
        import gzip
        from collections import defaultdict,Counter
        def uv(n):
            b=bytearray()
            while n>=128:b.append((n&127)|128);n>>=7
            b.append(n);return bytes(b)
        C=defaultdict(Counter);mask=(1<<(8*order))-1
        for d in docs:
            h=0;k=0
            for y in d:
                C[0,0][y]+=1
                for j in range(1,k+1):C[j,h&((1<<(8*j))-1)][y]+=1
                h=((h<<8)|y)&mask;k=min(order,k+1)
        w=bytearray(b'GBG1'+bytes([order])+uv(len(C)))
        for (m,h),R in sorted(C.items()):
            w.extend(bytes([m])+h.to_bytes(m,'big')+uv(len(R)))
            for y,n in sorted(R.items()):w.extend(bytes([y])+uv(n))
        return gzip.compress(bytes(w),mtime=0)

