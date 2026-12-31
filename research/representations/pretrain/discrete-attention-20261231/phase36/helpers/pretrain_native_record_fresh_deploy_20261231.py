"""Proper causal field-language extension RF1 of frozen OH2 + OB1.
No record semantics: separator/roles/key memory learned upstream, all field
onsets observable. One stopped raw lexical draw may exclude finite past
names. Native STOP uses common raw delimiter conditional. Exact rational
source rows; directed interval base posterior for long documents.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from functools import reduce
from functools import lru_cache
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_key_deploy_20261231 as O
import pretrain_native_fresh_lexical_20261231 as L

def vi(n):return O.vi(n)
class Read:
    def __init__(self,w):self.w=bytes(w);self.i=0
    def take(self,n):
        if n<0 or self.i+n>len(self.w):raise ValueError('short wire')
        z=self.w[self.i:self.i+n];self.i+=n;return z
    def u(self):
        n=0;s=0;i=self.i
        while True:
            c=self.take(1)[0];n|=(c&127)<<s;s+=7
            if c<128:
                if self.w[i:self.i]!=vi(n):raise ValueError('integer')
                return n
    def done(self):
        if self.i!=len(self.w):raise ValueError('trailing wire')

class Names:
    """Either an exact finite categorical or unifilar stopped count source.
    Count row encoding shares denominator; no hidden byte/name table."""
    def __init__(self,wire):
        R=Read(wire);k=R.take(1)[0];self.kind=k;self.wire=bytes(wire)
        if k==1:
            self.count={};n=R.u()
            for _ in range(n):
                w=R.take(R.u());c=R.u()
                if not c or w in self.count:raise ValueError('category')
                self.count[w]=c
            if not self.count:raise ValueError('empty name source')
            self.total=sum(self.count.values());self.states=1;self.source=None
            self.row_records=len(self.count);self.payload_bytes=sum(map(len,self.count))
        elif k in (3,4):
            self.words=tuple(R.take(R.u()) for _ in range(R.u()))
            if not self.words or tuple(sorted(set(self.words)))!=self.words:raise ValueError('palette')
            self.source=None;self.states=1;self.row_records=len(self.words);self.payload_bytes=sum(map(len,self.words))
            if k==4:self.count={w:1 for w in self.words};self.total=len(self.words)
        elif k==2:
            n=R.u()
            if not n:raise ValueError('states')
            C=[]
            for i in range(n):
                stop=R.u();row={None:stop} if stop else {}
                for _ in range(R.u()):
                    b=R.take(1)[0];j,c=R.u(),R.u()
                    if not c or b in row or j>=n:raise ValueError('edge')
                    row[b]=j,c
                if not row:raise ValueError('empty row')
                C.append(row)
            self.rows=tuple(C);self.states=n
            stop=[];edges=[]
            for r in C:
                d=r.get(None,0)+sum(v[1] for a,v in r.items() if a is not None)
                stop.append(F(r.get(None,0),d))
                edges.append(tuple((a,j,F(c,d)) for a,(j,c) in sorted(((a,v) for a,v in r.items() if a is not None))))
            self.source=L.Source((F(1),)+(F(0),)*(n-1),tuple(stop),tuple(edges))
            self.row_records=sum(map(len,C));self.payload_bytes=0
        else:raise ValueError('name kind')
        R.done();self.cache={}
    def alphabet(self):
        if self.kind in (1,4):return frozenset(b for w in self.count for b in w)
        if self.kind==3:return frozenset(b for w in self.words for b in w)
        return self.source.alphabet
    def both(self,w):
        """(prefix mass, exact stopped word mass)."""
        if self.kind==3:raise ValueError('palette uses dynamic incumbent law')
        w=bytes(w)
        if w in self.cache:return self.cache[w]
        if self.kind in (1,4):
            z=F(sum(c for k,c in self.count.items() if k.startswith(w)),self.total)
            e=F(self.count.get(w,0),self.total)
        else:
            z=F(1);i=0
            for b in w:
                T=self.source.table[i].get(b)
                if not T:z=F(0);break
                i,q=next(iter(T.items()));z*=q
            e=z*self.source.stop[i]
        self.cache[w]=z,e;return z,e
    def word(self,w):return self.both(w)[1]
    def mass(self,w,closed,excluded=()):
        if closed:return F(0) if w in excluded else self.word(w)
        p=self.both(w)[0]-sum((self.word(x) for x in excluded if x.startswith(w)),F(0))
        if p<0:raise AssertionError('negative conditioned prefix')
        return p
    def normalizer(self,excluded):return 1-sum((self.word(w) for w in excluded),F(0))

def category(C):
    C={w:c for w,c in C.items() if c};g=reduce(gcd,C.values())
    o=bytearray(b'\1'+vi(len(C)))
    for w,c in sorted(C.items()):o+=vi(len(w))+w+vi(c//g)
    return bytes(o)
def palette(words,uniform=False):
    V=tuple(sorted(set(words)))
    if not V:raise ValueError('empty palette')
    return bytes([4 if uniform else 3])+vi(len(V))+b''.join(vi(len(w))+w for w in V)
def rows_wire(rows):
    o=bytearray(b'\2'+vi(len(rows)))
    for R in rows:
        V=sorted((b,j,c) for b,(j,c) in ((b,v) for b,v in R.items() if b is not None) if c)
        g=reduce(gcd,[R.get(None,0)]+[c for b,j,c in V])
        if not g:raise ValueError('empty row')
        o+=vi(R.get(None,0)//g)+vi(len(V))
        for b,j,c in V:o+=bytes([b])+vi(j)+vi(c//g)
    return bytes(o)

def row_wire(key,scope,gate,source):
    k,j,av=key
    if scope not in (0,1,2) or not 1<=gate<=255 or av not in (0,1):raise ValueError('RF1 row')
    if not source and not scope:raise ValueError('empty edit')
    return vi(k)+vi(j)+bytes([av,scope,gate])+vi(len(source))+source

def pack(head,rows):
    O.unpack(head)
    if not rows:return bytes(head)
    w=b'RF1'+vi(len(head))+head+vi(len(rows))+b''.join(row_wire(k,s,g,q) for k,(s,g,q) in sorted(rows.items()))
    return w

def unpack(w):
    if w[:3]!=b'RF1':O.unpack(w);return bytes(w),{}
    R=Read(w);R.take(3);h=R.take(R.u());sep,tags,H=O.unpack(h);D={}
    for _ in range(R.u()):
        k,j=R.u(),R.u();av,s,g=R.take(3);q=R.take(R.u());key=k,j,av
        row_wire(key,s,g,q)
        if key in D:raise ValueError('duplicate edit')
        if q and Names(q).alphabet()&{sep,10}:raise ValueError('delimiter in name')
        if s==2 and ((k,j) not in H or H[k,j][0][0] in (0,5)):raise ValueError('writer namespace')
        D[key]=s,g,q
    R.done()
    if not D or pack(h,D)!=w:raise ValueError('RF1 canonical')
    return h,D

class WBMass:
    def __init__(self,bg):self.bg=bg;self.cache={};self.wordcache={};self.setcache={};self.cols=bg.S
    def next(self,c,x):
        c=bytes(c);key=c,x
        if key not in self.cache:
            n,u,nd,r=self.bg.wb.data[b''];p=F(2*r.get(x,0)+1,2*(n+128))
            for i in range(1,len(c)+1):
                z=self.bg.wb.data.get(c[-i:])
                if z:
                    n,u,nd,r=z;p=(r.get(x,0)+u*p)/(n+u)
            self.cache[key]=p
        return self.cache[key]
    def stop(self,c):return sum((self.next(c,x) for x in self.cols),F(0))
    def mass(self,c,w,closed):
        key=c,w,closed
        if key in self.wordcache:return self.wordcache[key]
        p=F(1);h=c
        for x in w:
            if x in self.cols:raise ValueError('embedded delimiter')
            p*=self.next(h,x);h=(h+bytes([x]))[-self.bg.wb.order:]
        if closed:p*=self.stop(h)
        self.wordcache[key]=p;return p

class ExactArithmetic:
    """Independent Fraction reference; long document odds may be huge."""
    one=F(1);zero=F(0)
    def point(self,x):return F(x)
    def add(self,a,b):return a+b
    def mul(self,a,b):return a*b
    def div(self,a,b):return a/b

class FieldBase:
    def __init__(self,bg,head,A=None,wb=None):
        self.bg=bg;self.A=A or ExactArithmetic();self.wb=wb or WBMass(bg);self.o=O.Offer(head)
        self.pos=defaultdict(Counter);self.typed=defaultdict(Counter);self.O=self.A.one
        self.raw=b'';self.word=b'';self.begin()
    def begin(self):
        r=self.o.row;self.ctx=(self.o.tags.get(r[0],1) if r else 2,len(r));self.start=self.raw
        self.p=self.pos[self.ctx[1]];self.t=self.typed[self.ctx]
        self.atom,j,_=self.o.offer();self.gate=F(j,256) if self.atom is not None else F(0)
        self.key=(*self.ctx,int(self.atom is not None));self._normal={}
    def scope(self,k):
        if k==0:return ()
        if k==1:return tuple(sorted(self.t))
        if k!=2:raise ValueError('scope')
        row=self.o.head.get(self.ctx)
        if row is None or row[0][0] in (0,5):raise ValueError('no relation')
        tag,As,j,Bs,mode=O.relation(row[0]);V=set()
        for key,val in self.o.bank.items():
            if key[:3]==(tag,As,j):
                V.add(val[0])
                if val[2] is not None:V.update(val[2])
        return tuple(sorted(V))
    def layer(self,w,closed,excluded):
        """Raw WB W and typed cache H on name set/cylinder minus excluded.
        No subtract of approximate interval odds; all terms nonnegative."""
        A=self.A;E=set(excluded)
        if closed and w in E:return A.zero,A.zero
        l=self.wb.mass(self.start,w,closed)
        if not closed:l-=sum((self.wb.mass(self.start,x,True) for x in E if x.startswith(w)),F(0))
        if l<0:raise AssertionError('negative WB set mass')
        p=A.point(l);h=p
        for C in (self.p,self.t):
            n=sum(C.values());u=len(C)
            if n:
                c=C[w] if closed else sum(v for x,v in C.items() if x not in E and x.startswith(w))
                h=A.div(A.add(A.point(c),A.mul(A.point(u),h)),A.point(n+u))
        return p,h
    def set_mass(self,V):
        """Exact dynamic incumbent probability of a finite stopped-name
        set, with common raw delimiter law marginalized."""
        A=self.A;S=set(V)
        if not S:return A.zero
        key=(getattr(A,'p',None),self.start,tuple(sorted(S)))
        if key not in self.wb.setcache:
            v=A.zero
            for x in sorted(S):v=A.add(v,A.point(self.wb.mass(self.start,x,True)))
            self.wb.setcache[key]=v
        l=self.wb.setcache[key];h=l
        for C in (self.p,self.t):
            n=sum(C.values());u=len(C)
            if n:
                c=sum(C[x] for x in S)
                h=A.div(A.add(A.point(c),A.mul(A.point(u),h)),A.point(n+u))
        q=A.div(A.add(l,A.mul(self.O,h)),A.add(A.one,self.O))
        if self.gate:q=A.add(A.mul(A.point(1-self.gate),q),A.point(self.gate*int(self.atom in S)))
        return q
    def mass(self,w,closed,excluded=()):
        A=self.A;l,h=self.layer(w,closed,excluded);q=A.div(A.add(l,A.mul(self.O,h)),A.add(A.one,self.O))
        if self.gate:
            a=int(self.atom not in excluded and (self.atom==w if closed else self.atom.startswith(w)))
            q=A.add(A.mul(A.point(1-self.gate),q),A.point(self.gate*a))
        return q
    def normalizer(self,scope):
        if scope not in self._normal:self._normal[scope]=self.mass(b'',False,self.scope(scope))
        return self._normal[scope]
    def finish(self,w,delim):
        if delim not in self.bg.S or self.word:raise ValueError('complete event API')
        l,h=self.layer(w,True,());self.O=self.A.mul(self.O,self.A.div(h,l))
        self.p[w]+=1;self.t[w]+=1
        for b in w+bytes([delim]):self.o.observe(b)
        self.raw=(self.raw+w+bytes([delim]))[-self.bg.wb.order:];self.begin()
    def peak(self):
        return dict(bank=len(self.o.bank),stored_role_names=sum(len(c) for c in self.typed.values()),stored_role_payload=sum(sum(map(len,c)) for c in self.typed.values()),key_payload=sum(sum(map(len,k[3])) for k in self.o.bank))

class Model:
    """Exact reference raw prefix continuation from own observed bytes.
    Per-field onset mix, no renewal inside word. Source false/missing
    normalizer fallback exactly on incumbent Q. All candidate rows use the
    same conditional WB delimiter identity; finite source excludes delimiters."""
    def __init__(self,bg,wire,A=None,wb=None):
        h,self.rows=unpack(wire)
        if O.unpack(h)[:2]!=(bg.sep,bg.tags):raise ValueError('base/head mismatch')
        self.B=FieldBase(bg,h,A,wb);self.A=self.B.A;self.sources={q:Names(q) for s,g,q in self.rows.values() if q}
        self.prefix=b'';self.reset_onset()
    def reset_onset(self):
        self.site=self.rows.get(self.B.key)
        self.native=None;self.rate=F(0);self.E=();self.Z=None;self.V=()
        if self.site:
            s,g,q=self.site;self.E=self.B.scope(s);self.rate=F(g,256);self.native=self.sources.get(q)
            if self.native and self.native.kind==3:
                self.V=tuple(w for w in self.native.words if w not in self.E)
                if not self.V:self.rate=F(0)
                else:self.Z=self.B.set_mass(self.V)
            elif self.native:
                self.Z=self.native.normalizer(self.E)
                if not self.Z:self.rate=F(0)
            else:
                # Q has positive WB component (OH2 gate<=255) and all
                # finite words, so finite excluded set never exhausts it.
                self.Z=self.B.normalizer(s)
    def event(self,w,closed):
        A=self.A;q=self.B.mass(w,closed)
        if not self.rate:return q
        if self.native and self.native.kind==3:
            if closed:n=A.div(q,self.Z) if w in self.V else A.zero
            else:n=A.div(self.B.set_mass(tuple(x for x in self.V if x.startswith(w))),self.Z)
        elif self.native:n=A.point(self.native.mass(w,closed,self.E)/self.Z)
        else:n=A.div(self.B.mass(w,closed,self.E),self.Z)
        return A.add(A.mul(A.point(1-self.rate),q),A.mul(A.point(self.rate),n))
    def next_law(self):
        A=self.A;w=self.prefix;z=self.event(w,False);h=(self.B.start+w)[-self.B.bg.wb.order:]
        stop=A.div(self.event(w,True),z);out={}
        for b in range(256):
            if b in self.B.bg.S:out[b]=A.mul(stop,A.point(self.B.wb.next(h,b)/self.B.wb.stop(h)))
            else:out[b]=A.div(self.event(w+bytes([b]),False),z)
        return out
    def observe(self,b):
        if b in self.B.bg.S:self.B.finish(self.prefix,b);self.prefix=b'';self.reset_onset()
        else:self.prefix+=bytes([b])
    def whole_field(self,w,closed,delim=None):
        if self.prefix:raise ValueError('whole-field onset')
        p=self.event(w,closed)
        if closed:self.B.finish(w,delim);self.reset_onset()
        else:self.prefix=w
        return p
