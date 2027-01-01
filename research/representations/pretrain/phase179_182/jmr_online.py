"""Online exact JPP1/JMR1/JXA1 raw field model.

Phase170's actual adaptive grammar+SAME adaptive PPM-C byte reserve.
STOP is an actual predicted symbol (256), never a known target length.
Uses owner's Grammar parser only AFTER input STOP, and actual frozen
RTA/Bare answer row only AFTER source and query STOP. No data or fit.

Fractions are exact reference arithmetic; no speed or RSS claim.
Caller hard AS and external wall guards remain authoritative.
"""
from array import array
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd,isfinite
from numbers import Rational
from time import perf_counter
from secrets import randbits
import struct,sys
from causal_native_package import u,blob,Reader as Code,finish
from raw_typed_grammar import Grammar,Scheme
from raw_typed_answer import Model as AnswerModel,Bare,AnswerRow,compact_scheme_wire,compact_scheme_read
from predictive_state_operations import Refused,ticks

STOP=256;U32=(1<<32)-1;U64=(1<<64)-1
BAS=(0,);END=(4,)

def nbytes(x):return max(1,(abs(x).bit_length()+7)//8)
def qbytes(q):return nbytes(q.numerator)+nbytes(q.denominator)
def ulen(n):return max(1,(n.bit_length()+6)//7)
def blen(n):return ulen(n)+n
def sym(y):
    if type(y)is not int or not 0<=y<=256:raise ValueError("actual byte or STOP")
    return y

class Limits:
    """Named packet geometry; Python objects/allocator and bigint
    scratch separately require actual process AS. Work is logical
    visits, not CPU cycles. Limits are caller resource contracts."""
    def __init__(self,bytes_cap,bits,work,seconds):
        if any(type(x)is not int or x<1 for x in (bytes_cap,bits,work))or not isfinite(seconds)or seconds<=0:
            raise ValueError("actual online field resources")
        self.cap=bytes_cap;self.bits=bits;self.work=work;self.end=perf_counter()+seconds
        self.n=0;self.peak=0;self.resident=0;self.stats=Counter()
    def check(self,n=0,extra=0,kind="actual field work"):
        if min(n,extra)<0:raise ValueError("actual nonnegative work/geometry")
        b=self.resident+extra
        if b>self.cap or self.n+n>self.work or perf_counter()>=self.end:raise Refused("actual field work/packet/deadline")
        self.n+=n;self.peak=max(self.peak,b);self.stats[kind]+=n
    def at(self,n):
        self.resident=n;self.check()
    def integer(self,n):
        if abs(n).bit_length()>self.bits:raise Refused("actual integer bit cap")
        return n
    def q(self,x):
        if isinstance(x,bool)or not isinstance(x,Rational):raise ValueError('actual exact rational, not float')
        x=F(x);self.integer(x.numerator);self.integer(x.denominator);return x
    def add(self,a,b):return self.q(a+b)
    def mul(self,a,b):return self.q(a*b)
    def div(self,a,b):
        if not b:raise ValueError("actual positive divisor")
        return self.q(F(a)/F(b))
    def receipt(self):
        return dict(work=self.n,peak_named_bytes=self.peak,cap=self.cap,integer_bits=self.bits,stages=dict(self.stats))


def uniform(n,L,entropy):
    if type(n)is not int or n<1:raise ValueError("actual positive integer choice")
    L.integer(n);k=(n-1).bit_length()
    while True:
        L.check(1,kind="actual uniform entropy draw");x=entropy(k)if k else 0;L.check()
        if type(x)is not int or not 0<=x<1<<k:raise ValueError("actual uniform entropy")
        if x<n:return x

def categorical(A,L,entropy):
    """Positive exact weights, arbitrary shared denominator. Avoid
    constructing a whole-LCM ticket vector. No failed-sample redraw."""
    A=tuple((y,q)for y,q in A if q)
    if not A or any(q<0 for y,q in A):raise ValueError("actual positive categorical choice")
    rem=F(0)
    for y,q in A:rem=L.add(rem,q)
    for y,q in A:
        p=L.div(q,rem)
        if p==1 or uniform(p.denominator,L,entropy)<p.numerator:return y
        rem=L.add(rem,-q)
    raise ArithmeticError("actual complete categorical draw")

@dataclass(frozen=True)
class PPMConfig:
    depth:int
    cap:int
    length:tuple
    def __post_init__(self):
        if type(self.depth)is not int or not 0<=self.depth<=U32 or type(self.cap)is not int or not 3<=self.cap//12<=U32:
            raise ValueError("actual old PPM ABI")
        if len(self.length)!=2 or any(len(z)!=2 or type(z[0])is not int or type(z[1])is not int or z[0]<1 or z[1]<0 or gcd(*z)!=1 for z in self.length):
            raise ValueError("actual primitive geometric length law")
    def wire(self):return b"JPP1"+u(self.depth)+u(self.cap)+b"".join(u(x)for z in self.length for x in z)
    @classmethod
    def read(cls,cp):
        R=Code(cp)
        if R.raw(4)!=b"JPP1":raise ValueError("actual adaptive PPM CP")
        d,c=R.uint(),R.uint();X=cls(d,c,tuple((R.uint(),R.uint())for _ in range(2)));finish(R,X.wire());return X

def compact_grammar(G):
    a=b"\0"+G.wire();b=b"\1"+compact_scheme_wire(Scheme(G,0,1,0))
    return min((a,b),key=lambda w:(len(w),w))

def grammar_read(w):
    if not w:raise ValueError("actual compact grammar tag")
    if w[0]==0:G=Grammar.read(w[1:])
    elif w[0]==1:
        R=Code(w[1:]);S=compact_scheme_read(R)
        if S.mode or S.value_mode or S.max_nodes!=1 or S.max_scope or S.core_map:
            raise ValueError("actual identity bare grammar scheme")
        if R.i!=len(R.z):raise ValueError("actual compact grammar trailing bytes")
        G=S.G
    else:raise ValueError("actual compact grammar flag")
    if compact_grammar(G)!=w:raise ValueError("actual canonical compact grammar")
    return G

@dataclass(frozen=True)
class Spec:
    P:PPMConfig
    G:object=None
    gate:F=F(0)
    answer:object=None
    def __post_init__(self):
        if not isinstance(self.P,PPMConfig)or not isinstance(self.gate,F)or not 0<=self.gate<=1:raise ValueError("actual field mixture")
        if self.G is None:
            if self.gate or self.answer is not None:raise ValueError("actual pure PPM model")
        elif not isinstance(self.G,Grammar)or self.gate<=0:raise ValueError("actual positive grammar gate")
        if self.answer is not None and not isinstance(self.answer,(Bare,AnswerModel)):raise ValueError("actual answer decoder contract")
        if isinstance(self.answer,AnswerModel)and self.answer.scheme.G.wire()!=self.G.wire():raise ValueError("actual shared input/answer grammar")
    def wire(self):
        p=self.P.wire();a,b=self.gate.numerator,self.gate.denominator
        if self.G is None:return p
        if self.answer is None:return b"JMR1"+blob(p)+blob(b"JAG1"+blob(self.G.wire()))+u(a)+u(b)
        head=b"JXA1"+blob(p)+u(a)+u(b)
        if isinstance(self.answer,Bare):return head+b"\0"+blob(compact_grammar(self.G))+blob(self.answer.wire())
        return head+b"\1"+blob(self.answer.wire())
    @classmethod
    def read(cls,cp):
        if type(cp)is not bytes:raise ValueError("actual portable CP")
        if cp.startswith(b"JPP1"):return cls(PPMConfig.read(cp))
        R=Code(cp);tag=R.raw(4);P=PPMConfig.read(R.blob())
        if tag==b"JMR1":
            A=Code(R.blob())
            if A.raw(4)!=b"JAG1":raise ValueError("actual adaptive grammar seed")
            G=Grammar.read(A.blob())
            if A.i!=len(A.z):raise ValueError("actual grammar seed trailing bytes")
            a,b=R.uint(),R.uint();X=cls(P,G,F(a,b))
        elif tag==b"JXA1":
            a,b=R.uint(),R.uint();f=R.raw(1)[0]
            if f==0:
                G=grammar_read(R.blob());M=Bare.read(R.blob())
            elif f==1:
                M=AnswerModel.read(R.blob())
                if not isinstance(M,AnswerModel):raise ValueError("actual reasoning answer model")
                G=M.scheme.G
            else:raise ValueError("actual joint answer flag")
            X=cls(P,G,F(a,b),M)
        else:raise ValueError("actual joint field tag")
        finish(R,X.wire());return X

class PPM:
    """Exact same allocation/drop order and exclusion as
    ppm_interval_copy.cpp. Lazy physical record allocation preserves
    the encoded native capacity (floor(cap/12)), not a new PPM law.
    Root1, sentinel0, records interleaved edge,count,total uint32."""
    def __init__(self,C,L):
        if array("I").itemsize!=4:raise Refused("actual uint32 host ABI")
        self.C=C;self.L=L;self.A=array("I",[0]*6);self.h=b"";self.dropped=0;self.n=0
    @property
    def used(self):return len(self.A)//3
    @property
    def named(self):return 12*self.used+len(self.h)+nbytes(self.n)+nbytes(self.dropped)
    def rec(self,i):
        j=3*i;return self.A[j],self.A[j+1],self.A[j+2]
    def children(self,p):
        k=self.A[3*p]
        while k:
            self.L.check(1,kind="actual PPM context arc")
            e,c,y=self.rec(k);yield y,c;k=e
    def child(self,p,y):
        for a,c in self.children(p):
            if a==y:return c
        return 0
    def counts(self,p,excluded):
        k=self.A[3*p+1];A=[]
        while k:
            self.L.check(1,24*len(A),kind="actual PPM symbol record")
            e,c,y=self.rec(k)
            if not excluded>>y&1:A.append((y,c))
            k=e
        return A
    def path(self):
        A=[1]
        for y in reversed(self.h):
            self.L.check(1,8*len(A),kind="actual PPM suffix context")
            p=self.child(A[-1],y)
            if not p:break
            A.append(p)
        return A
    def target(self,y):
        if not 0<=y<256:raise ValueError("actual old byte target")
        L=self.L;z=F(1);excluded=0;k=256
        for p in reversed(self.path()):
            A=self.counts(p,excluded);d=len(A)
            if not d:continue
            n=sum(c for a,c in A)
            for a,c in A:
                if a==y:return L.mul(z,F(c,n+(0 if d==k else d)))
            if d>=k:raise ArithmeticError("actual PPM escape")
            z=L.mul(z,F(d,n+d));k-=d
            for a,c in A:excluded|=1<<a
        if not k or excluded>>y&1:raise ArithmeticError("actual PPM fallback")
        return L.div(z,k)
    def law(self):
        L=self.L;Q=[F(0)]*256;z=F(1);excluded=0;k=256
        for p in reversed(self.path()):
            A=self.counts(p,excluded);d=len(A)
            if not d:continue
            n=sum(c for a,c in A);den=n+(0 if d==k else d)
            for a,c in A:
                Q[a]=L.mul(z,F(c,den));excluded|=1<<a
            k-=d
            if not k:break
            z=L.mul(z,F(d,n+d))
        if k:
            v=L.div(z,k)
            for a in range(256):
                if not excluded>>a&1:Q[a]=v
        L.check(256,sum(16+qbytes(v)for v in Q),"actual full PPM law")
        if min(Q)<=0 or sum(Q)!=1:raise ArithmeticError("actual proper PPM-C law")
        return tuple(Q)

    def sample(self,entropy=randbits):
        """Exact hierarchical PPM-C count/escape sample and its
        actual marginal p(y). No 256-Fraction row needed."""
        L=self.L;z=F(1);excluded=0;k=256
        for p in reversed(self.path()):
            A=self.counts(p,excluded);d=len(A)
            if not d:continue
            n=sum(c for y,c in A);den=n+(0 if d==k else d)
            x=uniform(den,L,entropy)
            if x<n:
                for y,c in A:
                    if x<c:return y,L.mul(z,F(c,den))
                    x-=c
                raise ArithmeticError("actual PPM count ticket")
            z=L.mul(z,F(d,den));k-=d
            for y,c in A:excluded|=1<<y
        if not k:raise ArithmeticError("actual PPM escape complement")
        x=uniform(k,L,entropy)
        for y in range(256):
            if not excluded>>y&1:
                if not x:return y,L.div(z,k)
                x-=1
        raise ArithmeticError("actual PPM uniform fallback")
    def observe(self,y,extra=0):
        """One old update per committed input byte. Journal existing
        records; rollback on failure. Full allocator failure is
        fail-stop at caller even if rollback itself cannot finish."""
        L=self.L;A=self.A;b=len(A);old_drop=self.dropped;J={}
        h=(self.h+bytes((y,)))[-self.C.depth:]if self.C.depth else b""
        nn=L.integer(self.n+1);made=0
        L.check(1,extra+2*len(self.h)+len(h),"actual PPM update begin")
        def guard(n=1):
            L.check(n,extra+12*(self.used-b//3)+32*len(J)+len(h),"actual PPM transactional scratch")
        def setrec(i,e,c,t):
            if 3*i<b and i not in J:
                L.check(1,extra+12*(self.used-b//3)+32*(len(J)+1)+len(h),'actual PPM journal record')
                J[i]=self.rec(i)
            A[3*i]=e;A[3*i+1]=c;A[3*i+2]=t
        def alloc(e,c,t):
            if self.used>=self.C.cap//12:return 0
            guard();k=self.used
            L.check(0,extra+12*(k+1-b//3)+32*len(J)+len(h),"actual PPM appended record")
            A.extend((e,c,t));return k
        def update(p):
            e,k,t=self.rec(p);a=k
            while a:
                guard();f,c,v=self.rec(a)
                if v==y:
                    if c==U32 or t==U32:raise Refused("actual PPM count overflow")
                    setrec(a,f,c+1,v);setrec(p,e,k,t+1);return
                a=f
            a=alloc(k,1,y)
            if a:setrec(p,e,a,(t+1)&U32)
            else:self.dropped=(self.dropped+1)&U64
        try:
            p=1;update(p)
            for v in reversed(self.h):
                k=self.child(p,v)
                if not k:
                    if self.used+2>self.C.cap//12:
                        self.dropped=(self.dropped+1)&U64;break
                    k=alloc(0,0,0);e,c,t=self.rec(p);a=alloc(e,k,v)
                    if not k or not a:raise ArithmeticError("actual paired PPM allocation")
                    setrec(p,a,c,t)
                p=k;update(p)
            guard(0)
        except BaseException:
            for i,(e,c,t)in J.items():A[3*i]=e;A[3*i+1]=c;A[3*i+2]=t
            del A[b:];self.dropped=old_drop;raise
        self.h=h;self.n=nn
    def wire(self):
        A=self.A
        if sys.byteorder!="little":A=array("I",A);A.byteswap()
        return u(self.used)+u(self.n)+u(self.dropped)+blob(self.h)+A.tobytes()
    @classmethod
    def read(cls,C,L,w):
        R=Code(w);X=cls(C,L);n,N,d=R.uint(),R.uint(),R.uint();h=R.blob()
        if not 2<=n<=C.cap//12 or d>U64 or len(h)!=min(C.depth,N):raise ValueError("actual PPM continuation extent")
        L.check(0,24*n+len(h),'actual PPM continuation copy and records')
        X.A=array("I");X.A.frombytes(R.raw(12*n))
        if sys.byteorder!="little":X.A.byteswap()
        if R.i!=len(w)or X.rec(0)!=(0,0,0):raise ValueError("actual PPM continuation sentinel")
        X.h=h;X.n=L.integer(N);X.dropped=d
        # Validate complete record roles and linked tree, including
        # native uint32 total wrap on a new count record.
        seen={0};todo=[(1,0)]
        def occupy(p):
            if not 0<p<n or p in seen:raise ValueError("actual PPM unique record role")
            seen.add(p)
        while todo:
            p,depth=todo.pop();occupy(p);e,c,t=X.rec(p);B=set()
            while e:
                occupy(e);a,k,y=X.rec(e)
                if y>255 or y in B or depth>=C.depth:raise ValueError("actual PPM context tree")
                B.add(y);todo.append((k,depth+1));e=a
            B=set();s=0
            while c:
                occupy(c);a,k,y=X.rec(c)
                if y>255 or y in B or not k:raise ValueError("actual PPM symbol count")
                B.add(y);s+=k;c=a
            if s&U32!=t:raise ValueError("actual PPM native total")
            L.check(1,12*n+16*len(seen)+16*len(todo),"actual PPM state validation")
        if len(seen)!=n:raise ValueError("actual PPM all allocated records")
        return X

class Trie:
    """Exact incremental subtree tickets of owner's adaptive atom
    law. No per-capture enumeration of every atom at every cut."""
    def __init__(self,L):
        self.L=L;self.children=[{}];self.term=[0];self.total=[0];self.named=50
    def add(self,w,extra=0):
        L=self.L;p=0;start=self.named
        def inc(V,i):
            a=V[i];v=L.integer(a+1);d=nbytes(v)-nbytes(a)
            L.check(0,extra+self.named-start+d,'actual atom ticket limb growth');self.named+=d;V[i]=v
        inc(self.total,0)
        for y in w:
            Q=self.children[p];j=Q.get(y)
            if j is None:
                j=len(self.term);L.check(1,extra+self.named-start+66,"actual new atom trie node")
                self.children.append({});self.term.append(0);self.total.append(0)
                Q[y]=j;self.named+=66
            p=j;inc(self.total,p)
            L.check(1,extra+self.named-start,"actual atom trie update")
        inc(self.term,p)
    def wire(self):
        R=[u(len(self.term))]
        for t,C in zip(self.term,self.children):
            R.append(u(t)+u(len(C))+b"".join(bytes((y,))+u(v)for y,v in sorted(C.items())))
        return b"".join(R)
    @classmethod
    def read(cls,L,w):
        R=Code(w);n=R.uint()
        if n<1:raise ValueError("actual atom trie root")
        L.check(0,50*n,"actual atom trie restore")
        X=cls(L);X.term=[];X.children=[];X.total=[0]*n;parents=[0]*n;named=0
        for i in range(n):
            t=L.integer(R.uint());m=R.uint();C={};last=-1
            if m>256:raise ValueError("actual atom alphabet")
            for _ in range(m):
                y=R.raw(1)[0];v=R.uint()
                if y<=last or not i<v<n:raise ValueError("actual ordered causal atom trie")
                last=y;parents[v]+=1;C[y]=v
            X.term.append(t);X.children.append(C);named+=48+nbytes(t)+16*m
            L.check(1+m,named+16*n,"actual atom trie node restore")
        if any(v!=1 for v in parents[1:])or R.i!=len(w):raise ValueError("actual atom tree identity")
        for i in range(n-1,-1,-1):
            X.total[i]=L.integer(X.term[i]+sum(X.total[j]for j in X.children[i].values()))
            if i and not X.total[i]:raise ValueError("actual positive learned atom node")
            named+=nbytes(X.total[i])
        X.named=named;return X

class GrammarState:
    def __init__(self,G,L):
        self.G=G;self.L=L
        self.rows=tuple(([1]*len(G.templates),[1]*(1+len(A)))for A in(G.source_delims,G.query_delims))
        self.trie=Trie(L)
    @property
    def named(self):
        return self.trie.named+sum(8+nbytes(v)for t,d in self.rows for v in(*t,*d))
    def update(self,w,j):
        """Identical canonical post-field count update as Adaptive.
        No grammar reparse at byte cuts, no label, no canonical
        segmentation substituted for marginal likelihood."""
        L=self.L;t,d=self.rows[j];start=self.named;growth=0
        # Owner tokenization may retain two n-entry token lists and
        # at most n span triples plus their pointer table. Listed
        # logical slots, not interpreter/allocator bytes.
        scratch=48*len(w)
        L.check(1+len(w)*(1+len(self.G.tok.merges)),scratch,'actual completed field tokenizer work upper')
        for b,k in self.G.blocks(w,bool(j)):
            L.check(1+len(b)*len(self.G.templates),growth+scratch+len(b),'actual canonical completed field block proxy')
            i,A=self.G.parse(b)
            t[i]=L.integer(t[i]+1);d[k]=L.integer(d[k]+1)
            for a in A:
                growth=max(0,self.named-start);self.trie.add(a,growth+scratch+len(b))
            growth=max(0,self.named-start);L.check(0,growth+scratch,'actual after-field count growth')
    def wire(self):
        return b"".join(u(v)for t,d in self.rows for v in(*t,*d))+blob(self.trie.wire())
    @classmethod
    def read(cls,G,L,w):
        R=Code(w);X=cls(G,L)
        for t,d in X.rows:
            for Q in(t,d):
                for i in range(len(Q)):
                    Q[i]=L.integer(R.uint())
                    if Q[i]<1:raise ValueError("actual positive grammar row count")
        X.trie=Trie.read(L,R.blob())
        if R.i!=len(w):raise ValueError("actual grammar continuation trailing bytes")
        return X

class Program:
    """Fixed acyclic epsilon closure order B, template gates, E.
    Only positive-length delimiter byte edges return to B."""
    def __init__(self,G,L):
        self.G=G;self.words=[];D={};self.gates=[None];self.starts=[]
        def word(w):
            if w not in D:D[w]=len(self.words);self.words.append(w)
            return D[w]
        ends=[]
        for T in G.templates:
            self.starts.append(len(self.gates))
            for i,a in enumerate(T.anchors):
                if i:self.gates.append((1,0,len(self.gates)+1)) # capture
                self.gates.append((0,word(a),len(self.gates)+1))
            ends.append(len(self.gates)-1)
        self.end=len(self.gates);self.gates.append(None)
        for i in ends:
            kind,w,_=self.gates[i];self.gates[i]=(kind,w,self.end)
        self.delims=tuple(tuple(word(G.tok.words[i])for i in d)for d in(G.source_delims,G.query_delims))
        if any(not self.words[i]for d in self.delims for i in d):raise ValueError("actual positive delimiter extent")
        self.named=56+sum(8+len(w)for w in self.words)+32*len(self.gates)+8*sum(map(len,self.delims))
        L.check(0,self.named,"actual grammar closure program")

class Bank:
    """Projective ready/gate mass map with explicit named rational
    payload. Dict node/allocator is not claimed by this byte model."""
    def __init__(self,L,other=lambda:0):
        self.L=L;self.other=other;self.D={};self.named=0
    def put(self,k,q):
        q=self.L.q(q)
        if q<=0:raise ValueError("actual positive frontier mass")
        old=self.D.get(k);n=16+8*len(k)+qbytes(q)
        z=n if old is None else qbytes(q)-qbytes(old)
        self.L.check(1,self.other()+self.named+max(0,z),"actual frontier mass record")
        self.D[k]=q;self.named+=z
    def add(self,k,q):
        if q:
            if q<0:raise ValueError("actual nonnegative epsilon edge")
            self.put(k,self.L.add(self.D.get(k,F(0)),q))
    def get(self,k):return self.D.get(k,F(0))

class Closure:
    """Ready keys: (0,) old length continue; (1,next) raw capture;
    (2,word,offset,next) literal; (3,next,trieNode) atom coefficient;
    (4,) field STOP. Atom coefficient is per subtree ticket, NOT
    its total mass. Raw ready includes its internal continue half."""
    def __init__(self,P,G,L,j,base_extra=0):
        self.P=P;self.G=G;self.L=L;self.j=j;self.base_extra=base_extra
        self.V=Bank(L);self.E=Bank(L)
        self.V.other=lambda:self.E.named+base_extra;self.E.other=lambda:self.V.named+base_extra
        self.T=G.trie if G is not None else None
    def gate(self,i,a):
        self.E.add((i,),a)
    def atom(self,g,i,a):
        if not a:return
        T=self.T;L=self.L;t=T.term[i];z=T.total[i]
        if t:self.gate(g,L.mul(a,t))
        if z>t:self.V.add((3,g,i),a)
    def raw(self,g,a):
        if a:
            a=self.L.div(a,2);self.gate(g,a);self.V.add((1,g),a)
    def lit(self,w,k,g,a):
        if not a:return
        if k==len(self.P.words[w]):self.gate(g,a)
        else:self.V.add((2,w,k,g),a)
    def base(self,a,P):
        if not a:return
        L=self.L;n,d=P.length[self.j];s=n+d
        self.V.add(END,L.mul(a,F(n,s)))
        if d:self.V.add(BAS,L.mul(a,F(d,s)))
    def close(self):
        if self.P is not None:
            P,G,L=self.P,self.G,self.L;T=self.T;t,d=G.rows[self.j]
            tt=sum(t);dd=sum(d);C=1+T.total[0]
            for i in range(len(P.gates)):
                self.L.check(1,self.V.named+self.E.named+self.base_extra,"actual acyclic epsilon gate")
                a=self.E.get((i,))
                if not a:continue
                if i==0:
                    for g,c in zip(P.starts,t):self.gate(g,L.mul(a,F(c,tt)))
                elif i==P.end:
                    self.V.add(END,L.mul(a,F(d[0],dd)))
                    for w,c in zip(P.delims[self.j],d[1:]):self.lit(w,0,0,L.mul(a,F(c,dd)))
                else:
                    kind,w,g=P.gates[i]
                    if kind==0:self.lit(w,0,g,a)
                    else:
                        q=L.div(a,C);self.raw(g,q);self.atom(g,0,q)
        z=mass(self.V,self.T,self.L)
        if not z:raise ArithmeticError("actual positive prefix support")
        # Projective ratio update is normalized exactly by one
        # common scalar, not separate grammar branch normalization.
        for k in self.V.D:self.V.put(k,self.L.div(self.V.D[k],z))
        self.V.other=lambda:0
        return self.V,z

def mass(V,T,L):
    z=F(0)
    for k,q in V.D.items():
        if k[0]==3:q=L.mul(q,T.total[k[2]]-T.term[k[2]])
        z=L.add(z,q)
    return z

class Answer:
    """Actual frozen stopped AnswerRow, active support only; no
    second source graph call, unknown answer length."""
    def __init__(self,M,row,L,n=0,active=None):
        self.M=M;self.row=row;self.L=L;self.n=n
        self.active=tuple(row.extra)if active is None else tuple(active)
    @property
    def named(self):return 48+sum(16+nbytes(t)for i,t in self.active)
    def law(self):
        L=self.L;r=self.row.reserve
        if not self.active:return tuple([F(1,512)]*256+[F(1,2)])
        D={}
        for i,t in self.active:
            w=self.M.answers[i];y=STOP if len(w)==self.n else w[self.n]
            D[y]=L.integer(D.get(y,0)+t)
        k=9*self.n+9
        # Explicit weights, same owner prefix law. No huge shift
        # if all literal support already absent.
        if any(t.bit_length()+k>L.bits for t in D.values()):raise Refused("actual explicit answer prefix limb extent")
        A=[r+(D.get(y,0)<<k)for y in range(256)]+[(r<<8)+(D.get(STOP,0)<<k)]
        z=L.integer(sum(A));Q=tuple(L.q(F(t,z))for t in A)
        L.check(len(self.active)+256,sum(16+qbytes(q)for q in Q)+24*len(D),"actual answer prefix law")
        return Q
    def advance(self,y):
        A=tuple((i,t)for i,t in self.active if len(self.M.answers[i])>self.n and self.M.answers[i][self.n]==y)
        self.L.check(len(self.active),48+sum(16+nbytes(t)for i,t in A),"actual active answer support")
        return Answer(self.M,self.row,self.L,self.n+1,A)

class Reader:
    """Actual joint causal online state. JMR/JPP alternate source,
    query; JXA inserts actual stopped answer. No global frame count
    model: caller controls number of complete frames. PPM sees only
    the chronological source+query bytes, never STOP or answers."""
    def __init__(self,cp,L,answer_work=None,_open=True,_external=0):
        self.L=L;self.answer_work=answer_work;self.external=_external;L.at(len(cp)+_external);t=perf_counter()
        self.cp=cp;self.M=Spec.read(cp);self.P=PPM(self.M.P,L);self.phase=0;self.inputs=0;self.answers=0
        self.prefix=bytearray();self.source=None;self.answer=None;self.V=None;self.poison=False
        self.oldrow=None;self.oldtarget=None;self.ansrow=None;self.stats=Counter();self.telemetry_incomplete=False
        G=self.M.G;self.G=None if G is None else GrammarState(G,L)
        self.static=len(cp)+(0 if G is None else sum(8+len(w)for w in G.tok.words)+sum(32+sum(map(len,T.anchors))for T in G.templates))
        A=self.M.answer
        if A is not None:
            self.static+=sum(8+len(w)for w in A.answers)
            if isinstance(A,AnswerModel):
                # Explicit decoded owner table payload estimates;
                # not full object heap. Physical AS remains needed.
                self.static+=len(A.wire())+sum(16+len(w)for X in(A.value_types,A.op_types)for w in X.D)
            else:self.static+=len(A.wire())
        self.C=None if G is None else Program(G,L)
        self.decode_seconds=perf_counter()-t
        self.ready()
        if _open:self.V=self.start(0);self.ready()
    def named(self):
        return self.external+self.static+self.P.named+(0 if self.C is None else self.C.named+self.G.named)+len(self.prefix)+(0 if self.source is None else len(self.source))+(0 if self.V is None else self.V.named)+(0 if self.answer is None else self.answer.named)+(0 if self.oldrow is None else sum(16+qbytes(x)for x in self.oldrow))+(0 if self.ansrow is None else sum(16+qbytes(x)for x in self.ansrow))+(0 if self.oldtarget is None else 16+qbytes(self.oldtarget[1]))
    def record(self,k,v=1):
        try:self.stats[k]+=v
        except MemoryError:self.telemetry_incomplete=True
    def ready(self):
        if self.poison:raise Refused("actual reader fail-stop; cannot resume without verified state")
        self.L.at(self.named())
    def start(self,j):
        C=Closure(self.C,self.G,self.L,j);C.base(1-self.M.gate,self.M.P)
        if self.M.gate:C.gate(0,self.M.gate)
        V,z=C.close()
        if z!=1:raise ArithmeticError("actual proper initial field mass")
        return V
    def remember_target(self,y,p):
        if self.named()+16+qbytes(p)<=self.L.cap:self.oldtarget=(y,p)
    def old(self,y=None):
        if self.oldrow is not None:return self.oldrow if y is None else self.oldrow[y]
        if y is not None:
            if self.oldtarget is not None and self.oldtarget[0]==y:return self.oldtarget[1]
            self.record("old_target_queries");p=self.P.target(y);self.remember_target(y,p)
            self.ready();return p
        x=self.P.law();self.oldrow=x;self.oldtarget=None;self.record("old_full_queries");self.ready();return x
    def grammar_parts(self,y=None):
        L=self.L;r=F(0);A={}if y is None else F(0);anamed=0;T=None if self.G is None else self.G.trie
        def add(c,q):
            nonlocal A,anamed
            if y is None:
                old=A.get(c);v=L.add(F(0)if old is None else old,q)
                anamed+=16+qbytes(v)if old is None else qbytes(v)-qbytes(old)
                L.check(1,anamed,'actual sparse byte correction map');A[c]=v
            elif c==y:A=L.add(A,q)
        for k,q in self.V.D.items():
            L.check(1,kind="actual ready frontier query")
            t=k[0]
            if t in(0,1):r=L.add(r,q)
            elif t==2:add(self.C.words[k[1]][k[2]],q)
            elif t==3:
                if y is None:
                    for c,v in T.children[k[2]].items():add(c,L.mul(q,T.total[v]))
                else:
                    v=T.children[k[2]].get(y)
                    if v is not None:add(y,L.mul(q,T.total[v]))
        return r,A
    def law(self):
        self.ready();L=self.L
        if self.phase==2:
            if self.ansrow is None:self.ansrow=self.answer.law();self.ready()
            return self.ansrow
        B=self.old()if any(k[0]in(0,1)for k in self.V.D)else (F(0),)*256
        r,A=self.grammar_parts()
        Q=tuple(L.add(L.mul(r,p),A.get(y,F(0)))for y,p in enumerate(B))+(self.V.get(END),)
        L.check(256,sum(16+qbytes(q)for q in Q)+sum(16+qbytes(v)for v in A.values()),'actual marginal byte/STOP law')
        if min(Q)<0 or sum(Q)!=1:raise ArithmeticError("actual normalized prefix law")
        return Q
    def probability(self,y):
        sym(y);self.ready()
        if self.phase==2:return self.law()[y]
        if y==STOP:return self.V.get(END)
        r,d=self.grammar_parts(y);return self.L.add(self.L.mul(r,self.old(y))if r else F(0),d)
    def next_input(self,y):
        L=self.L;C=Closure(self.C,self.G,L,self.phase,1);p=self.old(y);T=None if self.G is None else self.G.trie
        # Likelihood-ratio coordinates: divide new prefix mass by
        # ONE actual old p. Raw continuation cancels it; forced
        # literal/atom byte edges multiply inverse p once.
        for k,q in self.V.D.items():
            L.check(1,C.V.named+C.E.named+1,"actual marginal ready transition")
            t=k[0]
            if t==0:C.base(q,self.M.P)
            elif t==1:C.raw(k[1],q)
            elif t==2:
                _,w,i,g=k
                if self.C.words[w][i]==y:C.lit(w,i+1,g,L.div(q,p))
            elif t==3:
                _,g,i=k;v=T.children[i].get(y)
                if v is not None:C.atom(g,v,L.div(q,p))
        V,z=C.close();q=L.mul(p,z)
        if not 0<q<=1:raise ArithmeticError("actual relative prefix probability")
        return V,q
    def observe(self,y):
        sym(y);self.ready();L=self.L
        if y==STOP:return self.stop()
        if self.phase==2:
            q=self.law()[y]
            if not q:raise ValueError("actual impossible answer symbol")
            A=self.answer.advance(y);L.check(0,A.named+1,"actual answer commit")
            self.prefix.append(y);self.answer=A;self.ansrow=None;self.record("answer_bytes")
            return q
        # A read-only probability query must not update PPM. Build
        # complete next grammar state, then commit PPM exactly once.
        V,q=self.next_input(y);L.check(0,V.named+1,"actual input commit admission")
        self.prefix.append(y)
        try:self.P.observe(y,V.named+1)
        except BaseException:
            self.prefix.pop();self.poison=True;raise
        self.V=V;self.oldrow=None;self.oldtarget=None;self.record("input_bytes")
        return q
    def stop(self):
        L=self.L;q=self.probability(STOP)
        if not q:raise ValueError("actual impossible field STOP")
        # Canonical update can have arbitrary owner parser/resource
        # scratch. Any failure during this stateful commit is
        # fail-stop, never a silently different adaptive state.
        t0=perf_counter();w=b''
        if self.phase!=2:
            L.check(0,len(self.prefix),'actual completed field bytes');w=bytes(self.prefix)
        try:
            if self.phase==2:
                V=self.start(0);self.phase=0;self.answers+=1;self.answer=None;self.ansrow=None;self.V=V
            else:
                j=self.phase;A=None;M=self.M.answer
                if j==1 and M is not None:
                    if self.source is None:raise ArithmeticError("actual completed source field")
                    r=M.row(self.source,w,self.answer_work);A=Answer(M,r,L)
                L.at(self.named()+len(w)+(0 if A is None else A.named))
                if self.G is not None:self.G.update(w,j)
                # Reprice changed grammar count/trie while old
                # ready state/field bytes are still live.
                L.at(self.named()+len(w)+(0 if A is None else A.named))
                if j==0:
                    V=self.start(1);self.source=w if M is not None else None;self.phase=1;self.V=V
                elif M is None:
                    self.V=self.start(0);self.phase=0
                else:
                    self.phase=2;self.answer=A;self.source=None;self.V=None
                self.inputs+=1
            self.prefix=bytearray();self.record('field_stops');self.ready();self.record('field_stop_seconds',perf_counter()-t0)
        except BaseException:
            self.poison=True;raise
        return q
    def greedy(self):
        self.ready()
        if self.phase==2:
            Q=self.law();return max(range(257),key=lambda y:(Q[y],-y))
        L=self.L;B=self.old()if any(k[0]in(0,1)for k in self.V.D)else None
        r,A=self.grammar_parts();V=set(A);best=STOP;z=self.V.get(END)
        if B is not None:V.add(max(range(256),key=lambda y:(B[y],-y)))
        for y in V:
            q=L.add(A.get(y,F(0)),L.mul(r,B[y])if B is not None else F(0))
            if q>z or q==z and y<best:best=y;z=q
        self.record("greedy_candidates",len(V)+1);L.check();return best
    def sample(self,entropy=randbits):
        self.ready();L=self.L
        if self.phase==2:return categorical(enumerate(self.law()),L,entropy)
        r,A=self.grammar_parts();d=F(0)
        for q in A.values():d=L.add(d,q)
        y=categorical(((0,self.V.get(END)),(1,r),(2,d)),L,entropy)
        if y==0:return STOP
        if y==2:return categorical(sorted(A.items()),L,entropy)
        del A
        if self.oldrow is not None:return categorical(enumerate(self.oldrow),L,entropy)
        y,p=self.P.sample(entropy);self.remember_target(y,p);self.record("old_hierarchical_samples")
        # Cache only one selected old mass; next_input uses it without
        # another old query. No old update performed yet.
        L.check();return y
    def generate_field(self,horizon,mode="greedy",entropy=randbits):
        """Continue this field, no known length. Return newly emitted
        prefix (not necessarily whole existing field) and explicit
        refusal/horizon; no forced or fabricated STOP."""
        if type(horizon)is not int or horizon<0 or mode not in("greedy","sample"):
            raise ValueError("actual free generation resources")
        out=bytearray();external=self.external
        try:
            while True:
                self.ready()
                # A sampled field at horizon has no entropy draw
                # beyond the committed prefix (resumable). Greedy
                # may still deterministically discover STOP there.
                if mode=='sample' and len(out)==horizon:return dict(complete=False,answer=bytes(out),status='actual horizon')
                y=self.greedy()if mode=='greedy'else self.sample(entropy)
                if y==STOP:
                    self.observe(y);return dict(complete=True,answer=bytes(out),status="STOP")
                if len(out)==horizon:return dict(complete=False,answer=bytes(out),status="actual horizon")
                # Output is external caller resource too; check
                # concurrent returned bytes, append before commit.
                self.L.check(0,2,'actual generated output buffer and final copy')
                out.append(y);self.external=external+2*len(out)
                try:self.observe(y)
                except BaseException:out.pop();self.external=external+2*len(out);raise
        except Refused as e:return dict(complete=False,answer=bytes(out),status=str(e))
        finally:self.external=external
    def receipt(self):
        return dict(cp_bytes=len(self.cp),decode_seconds=self.decode_seconds,phase=self.phase,input_fields=self.inputs,
            answer_fields=self.answers,old_bytes=self.P.n,old_used_bytes=12*self.P.used,old_capacity_bytes=12*(self.M.P.cap//12),
            old_dropped=self.P.dropped,atom_nodes=0 if self.G is None else len(self.G.trie.term),
            atom_tickets=0 if self.G is None else self.G.trie.total[0],ready_records=0 if self.V is None else len(self.V.D),
            current_named=self.named(),stats=dict(self.stats),limits=self.L.receipt(),poisoned=self.poison,telemetry_incomplete=self.telemetry_incomplete)


# Continuation checkpoint (private, actual mutable state; distinct
# from the original CP tariff). Canonical stream components avoid
# materializing every historical input byte or replaying PPM.
def ppm_size(P):
    return ulen(P.used)+ulen(P.n)+ulen(P.dropped)+blen(len(P.h))+12*P.used

def ppm_parts(P):
    yield u(P.used);yield u(P.n);yield u(P.dropped);yield u(len(P.h));yield P.h
    if sys.byteorder=="little":yield memoryview(P.A).cast("B")
    else:
        for i in range(P.used):yield struct.pack("<III",*P.rec(i))

def trie_size(T):
    return ulen(len(T.term))+sum(ulen(t)+ulen(len(C))+sum(1+ulen(j)for j in C.values())for t,C in zip(T.term,T.children))

def trie_parts(T):
    yield u(len(T.term))
    for t,C in zip(T.term,T.children):
        yield u(t);yield u(len(C))
        for y,j in sorted(C.items()):yield bytes((y,));yield u(j)

def grammar_size(G):
    return sum(ulen(v)for t,d in G.rows for v in(*t,*d))+blen(trie_size(G.trie))

def grammar_parts(G):
    for t,d in G.rows:
        for v in(*t,*d):yield u(v)
    yield u(trie_size(G.trie));yield from trie_parts(G.trie)

def frontier_size(V):
    return ulen(len(V.D))+sum(1+sum(ulen(i)for i in k[1:])+ulen(q.numerator)+ulen(q.denominator)for k,q in V.D.items())

def frontier_parts(V):
    yield u(len(V.D))
    for k in sorted(V.D):
        yield bytes((k[0],))
        for i in k[1:]:yield u(i)
        q=V.D[k];yield u(q.numerator);yield u(q.denominator)

def snapshot_parts(X,row):
    yield b"JMS1";yield u(len(X.cp));yield X.cp
    yield u(X.phase);yield u(X.inputs);yield u(X.answers)
    yield u(ppm_size(X.P));yield from ppm_parts(X.P)
    if X.G is None:yield u(0)
    else:yield u(grammar_size(X.G));yield from grammar_parts(X.G)
    yield u(len(X.prefix));yield memoryview(X.prefix)
    yield bytes((X.source is not None,))
    if X.source is not None:yield u(len(X.source));yield X.source
    if X.phase==2:yield u(len(row));yield row
    else:yield u(frontier_size(X.V));yield from frontier_parts(X.V)

def snapshot_size(X,row):
    s=4+blen(len(X.cp))+ulen(X.phase)+ulen(X.inputs)+ulen(X.answers)+blen(ppm_size(X.P))
    s+=blen(0 if X.G is None else grammar_size(X.G))+blen(len(X.prefix))+1
    if X.source is not None:s+=blen(len(X.source))
    return s+blen(len(row)if X.phase==2 else frontier_size(X.V))

def snapshot(X):
    X.ready();L=X.L
    row=b""if X.phase!=2 else X.answer.row.wire();n=snapshot_size(X,row)
    # Exact coexistent full output bytearray + returned bytes; sort
    # slots for one actual atom child list or frontier keys, plus
    # original selected answer row encoding if any. Allocator and
    # bigint temporaries are external hard AS, not included.
    S=0 if X.G is None else 16*max(map(len,X.G.trie.children),default=0)
    if X.V is not None:S=max(S,8*len(X.V.D))
    extra=2*n+S+len(row)
    L.check(0,extra,"actual portable continuation output admission")
    A=bytearray(n);p=0
    for b in snapshot_parts(X,row):
        try:
            L.check(1,extra,"actual continuation encode component")
            j=p+len(b)
            if j>n:raise ArithmeticError("actual continuation extent")
            A[p:j]=b;p=j
        finally:
            if isinstance(b,memoryview):b.release()
    if p!=n:raise ArithmeticError("actual complete continuation extent")
    L.check(0,extra,"actual continuation final bytes")
    return bytes(A)

def _phase_check(X):
    j=X.phase;a=X.answers;n=X.inputs;M=X.M
    if M.answer is None:
        if j not in(0,1)or a or j!=n%2 or X.source is not None:raise ValueError("actual alternating input continuation")
    elif j not in(0,1,2)or n!=2*a+j or (X.source is not None)!=(j==1):
        raise ValueError("actual source/query/answer continuation")
    if j!=2:
        N=len(X.prefix)+(0 if X.source is None else len(X.source))
        if X.P.n<N:raise ValueError("actual input prefix extent")
        D=X.M.P.depth;tail=bytes(X.prefix[-D:])if D else b""
        if D>len(tail)and X.source is not None:
            tail=X.source[-(D-len(tail)):]+tail
        if not X.P.h.endswith(tail):raise ValueError("actual old PPM suffix consistency")
    if X.G is not None:
        h=0
        for k,(t,d)in enumerate(X.G.rows):
            expected=(n+1-k)//2
            if d[0]-1!=expected or sum(t)-len(t)!=sum(d)-len(d):
                raise ValueError("actual completed-field grammar counts")
            h+=sum((v-1)*(len(T.anchors)-1)for v,T in zip(t,X.M.G.templates))
        if h!=X.G.trie.total[0]:raise ValueError("actual complete adaptive capture ticket count")

def read_frontier(X,w):
    L=X.L;R=Code(w);V=Bank(L);n=R.uint()
    if not n:raise ValueError("actual nonempty normalized frontier")
    C=X.C;T=None if X.G is None else X.G.trie
    last=None
    for _ in range(n):
        a=R.raw(1)[0]
        if a>4:raise ValueError("actual ready state tag")
        k=(a,)+tuple(R.uint()for _ in range((0,1,3,2,0)[a]))
        if last is not None and k<=last:raise ValueError("actual canonical frontier order")
        last=k
        p,q=R.uint(),R.uint()
        if not p or not q or gcd(p,q)!=1:raise ValueError("actual primitive frontier rational")
        if a==0 and X.M.gate==1:raise ValueError("actual inactive old field branch")
        if a in(1,2,3):
            if C is None:raise ValueError("actual inactive grammar frontier")
            if a==1:
                if not any(g[0]==1 and k[1]==g[2]for g in C.gates if g is not None):raise ValueError("actual raw capture successor")
            elif a==2:
                _,i,j,g=k
                if not 0<=i<len(C.words)or not 0<=j<len(C.words[i]):raise ValueError("actual literal cursor extent")
                if g==0:
                    if i not in C.delims[X.phase]:raise ValueError("actual delimiter cursor")
                elif not any(z[0]==0 and(z[1],z[2])==(i,g)for z in C.gates if z is not None):
                    raise ValueError("actual anchor cursor")
            else:
                _,g,i=k
                if not any(z[0]==1 and g==z[2]for z in C.gates if z is not None)or not 0<=i<len(T.term)or T.total[i]<=T.term[i]:
                    raise ValueError("actual atom capture cursor")
        V.put(k,L.q(F(p,q)))
    if R.i!=len(w)or mass(V,T,L)!=1:raise ValueError("actual normalized continuation frontier")
    return V

def restore(w,L,answer_work=None):
    """Trusted private continuation codec: structurally validate all
    resident data, caps and exact normalized frontier. This does
    NOT assert arbitrary external state is an authentic history.
    No PPM replay, no past answer/source beyond required current
    field and source conditioning bytes."""
    if type(w)is not bytes:raise ValueError("actual private continuation bytes")
    t=perf_counter();L.at(len(w));R=Code(w)
    if R.raw(4)!=b"JMS1":raise ValueError("actual continuation CP tag")
    def part():
        n=R.uint();L.check(0,n,"actual continuation component copy");return R.raw(n)
    cp=part();X=Reader(cp,L,answer_work,_open=False,_external=len(w))
    X.phase=R.uint();X.inputs=L.integer(R.uint());X.answers=L.integer(R.uint());X.ready()
    z=part();L.at(X.named()+len(z));X.P=PPM.read(X.M.P,L,z);del z;X.ready()
    z=part()
    if X.M.G is None:
        if z:raise ValueError("actual pure old grammar state")
    else:
        L.at(X.named()+2*len(z));X.G=GrammarState.read(X.M.G,L,z)
    del z;X.ready()
    z=part();L.check(0,2*len(z),"actual continuation field input copies");X.prefix=bytearray(z);del z;X.ready()
    flag=R.raw(1)[0]
    if flag not in(0,1):raise ValueError("actual source availability")
    X.source=part()if flag else None;X.ready();_phase_check(X)
    z=part();L.at(X.named()+len(z))
    if X.phase==2:
        M=X.M.answer;r=AnswerRow.read(z)
        if M is None or not(r==M.default or isinstance(M,AnswerModel)and any(r==q for s,A in M.readouts for a,q in A)):
            raise ValueError("actual selected decoded answer row")
        b=bytes(X.prefix);A=tuple((i,t)for i,t in r.extra if M.answers[i].startswith(b))
        L.check(len(r.extra),len(b)+sum(16+nbytes(t)for i,t in A),"actual restored active answer support")
        X.answer=Answer(M,r,L,len(b),A);X.V=None
    else:X.V=read_frontier(X,z)
    if R.i!=len(w):raise ValueError("actual continuation trailing bytes")
    del z;X.external=0;X.ready();X.record("restore_seconds",perf_counter()-t)
    return X

Reader.snapshot=snapshot
Reader.restore=staticmethod(restore)


def geometry(X,horizon):
    """Conservative exact named geometry for at most horizon MORE
    bytes in CURRENT field (not a target length; not a wall/RSS
    guarantee). Explicitly no future fields/new adaptive state.
    Uses actual positive closure and native PPM denominator bounds.
    """
    if type(horizon)is not int or horizon<0:raise ValueError("actual remaining field horizon")
    X.ready();P=X.P;N=len(X.prefix)+horizon;D=X.M.P.depth
    R=dict(current_named=X.named(),field_prefix=len(X.prefix),declared_additional_horizon=horizon,
        actual_old_used=12*P.used,encoded_old_capacity=12*(X.M.P.cap//12))
    if X.phase==2:
        A=X.answer
        # Active literals can survive at most max actual length;
        # then base law has fixed 512 denominator. Safe bound for
        # explicit numerator/denominator at any offered cut.
        H=max((len(A.M.answers[i])for i,t in A.active),default=0)
        T=A.row.total.bit_length()+9*min(N,H)+10
        R.update(answer_support=len(A.active),answer_law_bits_upper=max(10,T),old_state_growth=0)
        return R
    # Nonempty observed contexts exclude disjoint symbol sets;
    # at most min(depth+1,256) denominator factors, each <=2^40.
    # Also product d_i <=2^(256-m) for d_i positive, since d_i<=2^(d_i-1).
    m=min(D+1,256);Pbits=1+min(40*m+8,31*m+256)
    a,b=X.M.P.length[X.phase];S=(a+b).bit_length()
    K=0;C=S;raw=literal=atom=E=0;J=0
    if X.G is not None:
        M=X.M.G;A=X.G;K=max(len(t.anchors)-1 for t in M.templates);t,d=A.rows[X.phase]
        C+=sum(t).bit_length()+sum(d).bit_length()+K*(1+A.trie.total[0]).bit_length()+K+1
        raw=len({g[2]for g in X.C.gates if g is not None and g[0]==1})
        literal=sum(len(w)for T in M.templates for w in T.anchors)+sum(len(X.C.words[i])for i in X.C.delims[X.phase])
        J=sum(bool(z)for z in A.trie.children)
        # A trie cursor at current prefix is determined by a suffix
        # of its observed bytes, including the empty prefix.
        atom=raw*min(J,N+1)
        E=len(X.C.gates)
    H=2+raw+literal+atom
    B=X.M.gate.denominator.bit_length()+(N+1)*C+N*Pbits
    W=B+C+2*Pbits+2 # conservative working rational bit bound
    q=2*((W+7)//8);packet=2*H*(48+q)+E*(24+q)
    R.update(template_max_captures=K,raw_ready_upper=raw,literal_ready_upper=literal,atom_internal_nodes=J,
        atom_ready_upper=atom,ready_upper=H,epsilon_gates=E,ppm_den_bits_upper=Pbits,
        closure_den_bits_upper=C,prefix_state_bits_upper=B,transition_result_bits_upper=W,
        old_new_frontier_and_gate_named_upper=packet,
        old_used_after_bytes_upper=12*min(X.M.P.cap//12,P.used+horizon*(3*D+1)),
        current_field_only=True)
    return R
Reader.geometry=geometry

