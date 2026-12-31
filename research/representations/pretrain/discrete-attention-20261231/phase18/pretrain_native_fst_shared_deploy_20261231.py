"""Portable exact NFTR/NFM1 native learned channel. No arithmetic library.
Reference CPU decoder; probability law is exact rational, not throughput claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
import hashlib,re
ABC=tuple(b'0123456789.')+(256,);AI={x:i for i,x in enumerate(ABC)};N=len(ABC)
PAD=EOS=256;PP=N*N-1;PAIR_WIDTH=max(1,((N*N-1).bit_length()+7)//8)
LEX=re.compile(rb'[0-9]+(?:\.[0-9]+)?')
class Reader:
    def __init__(self,w):self.w=w;self.i=0
    def get(self,n):
        x=self.w[self.i:self.i+n]
        if len(x)!=n:raise ValueError('truncated wire')
        self.i+=n;return x
    def u(self):
        z=s=0
        while True:
            x=self.get(1)[0];z|=(x&127)<<s
            if x<128:return z
            s+=7
    def field(self):return self.get(self.u())

def pair_views(a,b,o):
    x=a[::-1] if o&1 else a;y=b[::-1] if o&2 else b;n=max(len(x),len(y))
    A=(PAD,)*(n-len(x))+tuple(x) if o&8 else tuple(x)+(PAD,)*(n-len(x))
    B=(PAD,)*(n-len(y))+tuple(y) if o&16 else tuple(y)+(PAD,)*(n-len(y))
    return tuple(AI[x]*N+AI[y] for x,y in zip(A,B))

@dataclass
class Native:
    op:bytes;bound:bytes;left:bytes;marker:int;gate:int
    kind:str;orientation:int;noise:int;q:tuple;cells:tuple;wire_sha256:str
    @classmethod
    def load(cls,w):
        if isinstance(w,str):w=bytes.fromhex(w)
        h=hashlib.sha256(w).hexdigest();r=Reader(w)
        if r.get(4)!=b'NFTR':raise ValueError('unsupported outer wire')
        op,bound,left=(r.field() for _ in range(3));marker,gate=r.get(2)
        if not op or not bound or bound[:1]==b'.' or marker in AI or not 0<gate<256:raise ValueError('invalid source')
        rr=Reader(r.field())
        if r.i!=len(w) or rr.get(4)!=b'NFM1':raise ValueError('unsupported model')
        k=rr.get(1).decode();o,g=rr.get(2)
        if k not in ('U','P','M') or o>=32:raise ValueError('invalid model')
        Q=tuple(rr.u() for _ in range(N));den=2*sum(Q)+N;q=tuple(F(2*c+1,den) for c in Q)
        n=rr.u()
        if n<1 or k=='U' and n!=1:raise ValueError('invalid state count')
        K=n if k=='M' else 1;b=max(1,(K*(N+1)-1).bit_length());layout=rr.get(1)[0];cells=[]
        acc=bits=0;size=(b+7)//8
        for s in range(n):
            a=[N]*(N*N)
            if layout==0:
                for u in range(N*N):
                    while bits<b:acc|=rr.get(1)[0]<<bits;bits+=8
                    a[u]=acc&((1<<b)-1);acc>>=b;bits-=b
            elif layout==1:
                seen=set()
                for _ in range(rr.u()):
                    u=int.from_bytes(rr.get(PAIR_WIDTH),'little');v=int.from_bytes(rr.get(size),'little')
                    if u>=N*N or u in seen:raise ValueError('invalid sparse cell')
                    seen.add(u);a[u]=v
            else:raise ValueError('bad table layout')
            if any(z>=K*(N+1) for z in a):raise ValueError('bad cell code')
            cells.append(tuple(a))
        if rr.i!=len(rr.w) or layout==0 and acc!=0:raise ValueError('extra wire')
        return cls(op,bound,left,marker,gate,k,o,g,q,tuple(cells),h)
    def cell(self,s,u):
        d,y=divmod(self.cells[s][u],N+1)
        if self.kind=='U':d=0
        elif self.kind=='P':d=min(s+1,len(self.cells)-1)
        if y==N or self.noise==0:p=self.q
        else:p=tuple((256-self.noise)*v/256+(F(self.noise,256) if i==y else 0) for i,v in enumerate(self.q))
        return d,p
    def mode_cell(self,s,u):
        d,p=self.cell(s,u);y=max(range(N),key=lambda i:(p[i],-i));return d,ABC[y]
    def likelihood(self,a,b,c):
        if any(y not in AI for y in c):return F(0)
        v=c[::-1] if self.orientation&4 else c;U=pair_views(a,b,self.orientation);s=0;z=F(1)
        for t,y in enumerate(tuple(v)+(EOS,)):
            s,p=self.cell(s,U[t] if t<len(U) else PP);z*=p[AI[y]]
        return z
    def _cycle(self,a,b):
        U=pair_views(a,b,self.orientation);E=[];seen={};s=t=0
        while True:
            if t>=len(U):
                if s in seen:return E,seen[s],t-seen[s]
                seen[s]=t;u=PP
            else:u=U[t]
            s,p=self.cell(s,u);E.append(p);t+=1
    def prefix(self,a,b,r):
        if any(y not in AI for y in r):return F(0)
        E,m,l=self._cycle(a,b);at=lambda t:E[t] if t<len(E) else E[m+(t-m)%l]
        if not self.orientation&4:
            z=F(1)
            for i,y in enumerate(r):z*=at(i)[AI[y]]
            return z
        v=tuple(AI[y] for y in r[::-1]);S=F(1);terms=[]
        for t in range(m+l):
            z=at(t+len(v))[AI[EOS]]
            for j,y in enumerate(v):z*=at(t+j)[y]
            terms.append(S*z);S*=1-at(t)[AI[EOS]]
        rho=F(1)
        for t in range(m,m+l):rho*=1-at(t)[AI[EOS]]
        assert rho<1
        return sum(terms[:m],F(0))+sum(terms[m:],F(0))/(1-rho)
    def atom_exact(self,a,b,w):
        if not w or w[-1]!=self.marker or any(y not in AI for y in w[:-1]):return F(0)
        return self.likelihood(a,b,w[:-1])
    def atom_prefix(self,a,b,r):
        for i,y in enumerate(r):
            if y not in AI:
                return self.likelihood(a,b,r[:i]) if y==self.marker and i+1==len(r) else F(0)
        return self.prefix(a,b,r)
    def greedy(self,a,b):
        U=pair_views(a,b,self.orientation);s=t=0;seen=set();out=bytearray()
        while True:
            if t>=len(U):
                if s in seen:return None # greedy may loop, probabilistic law a.s. terminates
                seen.add(s);u=PP
            else:u=U[t]
            s,y=self.mode_cell(s,u);t+=1
            if y==EOS:return bytes(out[::-1] if self.orientation&4 else out)
            out.append(y)
    def sites(self,x):
        """All source activations known by observed raw prefix, including p=len(x)."""
        R=list(LEX.finditer(x));out=[]
        for i in range(len(R)-1):
            a,b=R[i:i+2]
            if x[a.end():b.start()]!=self.op:continue
            prev=x[R[i-1].end() if i else 0:a.start()]
            if prev.endswith(self.left) and x.startswith(self.bound,b.end()):
                out.append((b.end()+len(self.bound),a.group(),b.group()))
        assert len({p for p,a,b in out})==len(out)
        return out
    def fresh_source(self,x):
        for p,a,b in reversed(self.sites(x)):
            if p==len(x):return a,b
        return None
    def evidence(self,x,base):
        """Relative P(x)/B(x), A boundary mass and strict pending branches.
        base(prefix,byte) exact positive proper causal raw probability.
        """
        T=len(x);sites={p:(a,b) for p,a,b in self.sites(x)};g=F(self.gate,256)
        A=[F(0)]*(T+1);A[0]=F(1);pending=[];qcache={}
        def range_(p,e):
            z=F(1)
            for j in range(p,e):
                if j not in qcache:qcache[j]=F(base(x[:j],x[j]))
                q=qcache[j];assert q>0;z*=q
            return z
        for p in range(T):
            if p not in sites:A[p+1]+=A[p];continue
            a,b=sites[p];A[p+1]+=A[p]*(1-g);i=p
            while i<T and x[i] in AI:i+=1
            if i<T and x[i]==self.marker:
                z=self.likelihood(a,b,x[p:i]);A[i+1]+=A[p]*g*z/range_(p,i+1)
            elif i==T:
                # Strict pending because marker not observed yet.
                z=self.prefix(a,b,x[p:T]);w=A[p]*g/range_(p,T)
                pending.append((a,b,x[p:T],w,z))
        R=A[T]+sum(w*z for a,b,r,w,z in pending)
        return R,A[T],pending,sites.get(T)
    def next_law(self,x,base):
        """Exact raw next-byte conditional including completed/pending atoms.
        Reference evaluator; general base callback, no assumed arithmetic.
        """
        R,A,pending,fresh=self.evidence(x,base);assert R>0;g=F(self.gate,256)
        q=tuple(F(base(x,y)) for y in range(256));assert all(z>0 for z in q) and sum(q)==1
        k=A*(1-g) if fresh is not None else A
        out=[k*z for z in q]
        pending=list(pending)
        if fresh is not None:pending.append((fresh[0],fresh[1],b'',A*g,F(1)))
        for a,b,r,w,z in pending:
            for y in ABC[:-1]:out[y]+=w*self.atom_prefix(a,b,r+bytes([y]))
            out[self.marker]+=w*self.atom_prefix(a,b,r+bytes([self.marker]))
        assert sum(out)==R
        return tuple(z/R for z in out)
