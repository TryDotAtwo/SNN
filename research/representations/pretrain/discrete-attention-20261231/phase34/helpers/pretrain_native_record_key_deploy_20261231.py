"""OH2 generalization of original OH1 causal field offers, preserving all old
operations. Product keys are arbitrary tuples of source/read prior field
projections, jointly learned. Raw separator/LF only, no sports semantics.
"""
from collections import defaultdict,Counter

def vi(n):
    if not isinstance(n,int) or n<0:raise ValueError('unsigned')
    r=[]
    while n>=128:r.append(128|(n&127));n>>=7
    return bytes(r+[n])

def unpack(w):
    w=bytes(w);i=0
    def take(n):
        nonlocal i
        if i+n>len(w):raise ValueError('truncated')
        b=w[i:i+n];i+=n;return b
    def read():
        a=0;s=0;start=i
        while True:
            c=take(1)[0];a|=(c&127)<<s;s+=7
            if c<128:
                if w[start:i]!=vi(a):raise ValueError('noncanonical integer')
                return a
    magic=take(3)
    if magic not in (b'OH1',b'OH2'):raise ValueError('header')
    sep=take(1)[0]
    if sep==10:raise ValueError('separator LF')
    T=[take(read()) for _ in range(read())]
    if len(set(T))!=len(T):raise ValueError('duplicate role')
    tags={x:j+3 for j,x in enumerate(T)}
    headmagic=take(3)
    if headmagic!=(b'RO2' if magic==b'OH2' else b'RO1'):raise ValueError('head version')
    head={}
    for _ in range(read()):
        k=read(),read();o=take(1)[0]
        if o<=5:p=(o,)+tuple(read() for _ in range((1,2,2,4,4,1)[o]))
        elif o in (6,7) and magic==b'OH2':
            s,j,n=read(),read(),read()
            if n<2:raise ValueError('multi key')
            Q=tuple((read(),read()) for _ in range(n))
            if tuple(sorted(set(Q)))!=Q or any(a==j or b>=k[1] for a,b in Q):raise ValueError('invalid key projection')
            p=(o,s,j,n)+tuple(z for f in Q for z in f)
        else:raise ValueError('opcode')
        gate=take(1)[0]
        if not gate or k in head:raise ValueError('head row')
        head[k]=p,gate
    if i!=len(w):raise ValueError('trailing')
    return sep,tags,head

def pack(sep,tags,head):
    if set(tags.values())!=set(range(3,3+len(tags))):raise ValueError('role ids')
    T=tuple(sorted(tags,key=tags.get));multi=any(p[0]>=6 for p,j in head.values())
    o=bytearray((b'OH2' if multi else b'OH1')+bytes([sep])+vi(len(T)))
    for t in T:o+=vi(len(t))+t
    o+=(b'RO2' if multi else b'RO1')+vi(len(head))
    for k,(p,j) in sorted(head.items()):
        o+=vi(k[0])+vi(k[1])+bytes([p[0]])+b''.join(vi(v) for v in p[1:])+bytes([j])
    ans=bytes(o)
    if unpack(ans)!=(sep,tags,head):raise ValueError('unpack mismatch')
    return ans

def relation(p):
    o,*z=p
    if o in (1,2):s,j=z;return s,(),j,(),o==2
    if o in (3,4):
        s,a,j,b=z;return s,(a,),j,(b,),o==4
    if o in (6,7):
        s,j,n,*v=z
        if len(v)!=2*n:raise ValueError('multi args')
        return s,tuple(v[::2]),j,tuple(v[1::2]),o==7
    raise ValueError('not a record op')

def make_row(s,j,key,mode):
    key=tuple(key)
    if not key:return 1+mode,s,j
    if len(key)==1:
        a,b=key[0];return 3+mode,s,a,j,b
    return (6+mode,s,j,len(key))+tuple(x for q in key for x in q)

class Offer:
    def __init__(self,w):
        self.sep,self.tags,self.head=unpack(w);self.delimiters=(self.sep,10)
        self.writers=defaultdict(dict);self.depth=0
        for p,g in self.head.values():
            if p[0]==0:self.depth=max(self.depth,1+p[1])
            elif p[0]!=5:
                s,As,j,Bs,mode=relation(p);k=As,j
                self.writers[s][k]=self.writers[s].get(k,False) or mode
        self.reset()
    def reset(self):
        self.bank={};self.row=[];self.word=bytearray();self.tail=[];self.nfields=0;self._start()
    def _start(self):
        r=self.row;ctx=(self.tags.get(r[0],1) if r else 2,len(r));p,g=self.head.get(ctx,(None,0));v=None
        if p is not None:
            o=p[0]
            if o==0:
                j=p[1]
                if j<len(self.tail):v=self.tail[(self.nfields-1-j)%self.depth]
            elif o==5:
                j=p[1]
                if j<len(r):v=r[j]
            else:
                s,As,j,Bs,mode=relation(p)
                if all(b<len(r) for b in Bs):
                    c=self.bank.get((s,As,j,tuple(r[b] for b in Bs)))
                    if c is not None:v=c[1] if mode else c[0]
        self.atom=v;self.tickets=g if v is not None else 0;self.alive=v is not None
    def offer(self):return (self.atom,self.tickets,self.delimiters) if not self.word else None
    def pending(self):return self.atom,self.tickets,len(self.word),self.alive
    def _update(self):
        r=self.row;L=len(r)
        for tag in (0,self.tags.get(r[0],1)):
            for (As,j),mode in self.writers.get(tag,{}).items():
                if j>=L or any(a>=L for a in As):continue
                k=tag,As,j,tuple(r[a] for a in As);v=r[j]
                c=self.bank.get(k)
                if c is None:c=self.bank[k]=[None,None,Counter() if mode else None]
                c[0]=v
                if mode:
                    C=c[2];C[v]+=1;m=c[1]
                    if m is None or C[v]>C[m] or C[v]==C[m] and v<m:c[1]=v
    def observe(self,x):
        if not 0<=x<256:raise ValueError('byte')
        if x not in self.delimiters:
            i=len(self.word);self.alive=self.alive and i<len(self.atom) and x==self.atom[i]
            self.word.append(x);return
        v=bytes(self.word);self.word.clear()
        if self.depth:
            if len(self.tail)<self.depth:self.tail.append(v)
            else:self.tail[self.nfields%self.depth]=v
        self.nfields+=1;self.row.append(v)
        if x==10:self._update();self.row=[]
        self._start()
