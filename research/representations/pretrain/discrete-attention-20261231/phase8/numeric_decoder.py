"""Portable bit-exact causal decoder for SBN1 and SBT1 checkpoints.
All model-assigned next-byte masses are exact integers over denominator 2**64.
Reset explicitly between independent documents. No corpus, targets or candidate list enter distribution.
"""
from collections import deque,Counter
import hashlib, math, struct,sys,json,time
DEN=1<<64
class Reader:
    def __init__(self,b):self.b=b;self.p=0
    def take(self,n):
        if self.p+n>len(self.b):raise ValueError('truncated')
        x=self.b[self.p:self.p+n];self.p+=n;return x
    def u(self,n):return int.from_bytes(self.take(n),'little')
    def done(self):
        if self.p!=len(self.b):raise ValueError('trailing bytes')
def ticket(q):
    if not 1<=q<=255:raise ValueError('invalid probability ticket')
    return q
def unique(d,k,v):
    if k in d:raise ValueError('duplicate record')
    d[k]=v
def parse_sbn(raw):
    r=Reader(raw)
    if r.take(4)!=b'SBN1':raise ValueError('magic')
    mode,n=r.u(1),r.u(1)
    if mode not in range(4) or not 0<=n<=8 or (mode==0 and n!=0) or (mode==3 and n!=8):raise ValueError('mode/state width')
    bank=[]
    if mode==1:
      for j in range(n):
        B,M,G,p=[r.u(1) for _ in range(4)]
        if M>=1<<n or (M>>j&1) or p not in (0,1):raise ValueError('invalid transition row')
        bank.append((B,M,G,p))
    elif mode==2:
      for _ in range(n):
        d,m=r.u(2),r.u(1)
        if d not in range(2,10):raise ValueError('invalid delay')
        bank.append((d,m))
    q0=tuple(ticket(x) for x in r.take(255));q1={}
    for _ in range(r.u(4)):
        c,q=r.u(2),ticket(r.u(1))
        if c>=65535:raise ValueError('context')
        unique(q1,c,q)
    ext={}
    for _ in range(r.u(4)):
        c,z,q=r.u(2),r.u(1),ticket(r.u(1))
        if c>=65535 or z>=1<<n or mode==0:raise ValueError('context/state')
        unique(ext,(c,z),q)
    r.done()
    return mode,n,tuple(bank),q0,q1,ext
def parse(raw):
    if raw[:4]==b'SBN1':return parse_sbn(raw)+(None,)
    r=Reader(raw)
    if r.take(4)!=b'SBT1':raise ValueError('magic')
    base=parse_sbn(r.take(r.u(4)))
    if base[0]!=0:raise ValueError('embedded base')
    tree={}
    for _ in range(r.u(4)):
        c,k=r.u(2),r.u(1)
        if c>=65535 or k not in range(1,5):raise ValueError('context/depth')
        path=r.take(k);q=ticket(r.u(1));unique(tree,(c,path),q)
    r.done();return base+(tree,)
def parity(x):return x.bit_count()&1
class Decoder:
    def __init__(self,cp):self.mode,self.r,self.bank,self.q0,self.q1,self.ext,self.tree=parse(cp);self.reset()
    def reset(self):self.prev=256;self.state=0;self.hist=deque(maxlen=9)
    def observe(self,x):
        if not 0<=x<256:raise ValueError('byte')
        if self.mode==1:
            s=self.state;self.state=sum((parity(B&x)^parity(M&s)^((parity(G&x)^p)&(s>>j&1)))<<j for j,(B,M,G,p) in enumerate(self.bank))
        self.hist.append(x);self.prev=x
    def z(self):
        if self.mode==3:return self.hist[-2] if len(self.hist)>=2 else 0
        if self.mode==2:return sum(parity(m&self.hist[-d])<<j for j,(d,m) in enumerate(self.bank) if len(self.hist)>=d)
        return self.state
    def quants(self):
        z=self.z();off=self.prev*255;tree=self.tree
        if tree is not None:
            tail=bytes(reversed(tuple(self.hist)[:-1]))[:4]
            def q(node):
                c=off+node-1;v=self.q1.get(c,self.q0[node-1])
                for i in range(1,len(tail)+1):v=tree.get((c,tail[:i]),v)
                return v
            return q
        def q(node):
            c=off+node-1;return self.ext.get((c,z),self.q1.get(c,self.q0[node-1]))
        return q
    def mass(self,x):
        node=1;v=1;q=self.quants()
        for b in range(7,-1,-1):
            t=x>>b&1;k=q(node);v*=k if t else 256-k;node=(node<<1)|t
        return v
    def distribution(self):
        q=self.quants();layer=[1]
        for k in range(8):
            node=1<<k;out=[]
            for v in layer:
                p=q(node);out.extend((v*(256-p),v*p));node+=1
            layer=out
        assert sum(layer)==DEN
        return layer
    def greedy(self):return max(enumerate(self.distribution()),key=lambda t:(t[1],-t[0]))[0]
def mul(A,B):
    """Rows bitpacked, return A B over GF(2)."""
    out=[]
    for row in A:
        v=0
        while row:
            lo=row&-row;v^=B[lo.bit_length()-1];row^=lo
        out.append(v)
    return tuple(out)
class SuffixQueue:
    """Associative queue with exact chronological product; trim if suffix matrix zero."""
    def __init__(self,r):self.I=tuple(1<<j for j in range(r));self.front=[];self.back=[]
    def __len__(self):return len(self.front)+len(self.back)
    def add(self,A):
        self.back.append((A,mul(A,self.back[-1][1] if self.back else self.I)))
    def product(self):return mul(self.back[-1][1] if self.back else self.I,self.front[-1][1] if self.front else self.I)
    def pop(self):
        if not self.front:
            while self.back:
                A,_=self.back.pop();self.front.append((A,mul(self.front[-1][1] if self.front else self.I,A)))
        return self.front.pop()
    def forget(self):
        if any(self.product()):return None
        while len(self):
            x=self.pop()
            if any(self.product()):self.front.append(x);return len(self)
        raise AssertionError('identity nonzero for nonzero state dimension')
def audit(cp,raw,doc=4096):
    d=Decoder(cp);q=None;horiz=Counter();unforgot=0;nll=0.;check=0;t=time.perf_counter()
    if d.mode==1 and d.r:
        mats=[tuple(M^(((parity(G&x)^p)&1)<<j) for j,(B,M,G,p) in enumerate(d.bank)) for x in range(256)]
    else:mats=None
    for i,x in enumerate(raw):
        if i%doc==0:d.reset();q=SuffixQueue(d.r) if mats else None
        if i<64:
            all=d.distribution();assert all[x]==d.mass(x);check+=256
        nll+=64-math.log2(d.mass(x))
        if q is not None:
            f=q.forget()
            if f is None:unforgot+=1
            else:horiz[f]+=1
            q.add(mats[x])
        d.observe(x)
    return {'nll_bits':nll,'bpb':nll/len(raw),'bytes':len(cp),'sha256':hashlib.sha256(cp).hexdigest(),'mass_cells_checked':check,
            'erasure_horizon':dict(sorted(horiz.items())),'unforgotten_prefix_positions':unforgot,'wall_sec':time.perf_counter()-t}
if __name__=='__main__':
    raw=open(sys.argv[1],'rb').read()
    for pp in sys.argv[2:]:
        cp=open(pp,'rb').read();print(json.dumps({'path':pp,**audit(cp,raw)}),flush=True)
