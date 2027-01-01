"""Reference-independent compiled positive ready-state contraction.

Consumes actual acyclic continuation program (HGM Compiler ABI or
plain RCR compiler) and exact provider row launches. Owner alone
commits observed old bytes, public delimiter writes and whole-field
STOP. No source IO, no old model duplication, no new stochastic law.

Primitive strict atom class is a finite weighted suffix language;
coefficient absorbs all integer subtree scale and launch denominator.
An atom launch never rereads a changed provider row. Ready raw/fresh
states similarly retain launch mass only. Literal/atom next terms
are sparse; old byte and fresh shared content law have a scalar mass.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hgm_primitive_trie import Pool,ZERO
from collections import Counter

OLD=0;RAW=1;LIT=2;ATOM=3;STOP=4
OLDKEY=(OLD,);STOPKEY=(STOP,);RAWSTOP=256

def _limb(x):return max(1,(x.bit_length()+63)//64)
def _qcells(q):return _limb(q.numerator)+_limb(q.denominator)
def _nat(x):return type(x)is int and x>=0

class Exact:
    def __init__(self,L):self.L=L;self.zero=F(0);self.one=F(1);self.half=F(1,2)
    def q(self,x):
        q=F(x);self.L.charge()
        if q<0:raise ValueError("actual nonnegative grammar coefficient")
        if self.L.bits is not None and max(q.numerator.bit_length(),q.denominator.bit_length())>self.L.bits:
            raise Refused("actual exact grammar coefficient limb cap")
        return q
    def add(self,x,y):return self.q(x+y)
    def mul(self,x,y):return self.q(x*y)
    def div(self,x,y):
        if not y:raise Refused("actual positive prefix denominator")
        return self.q(x/y)

class Values:
    def __init__(self,A):
        self.A=A;self.L=A.L;self.H=Arena(self.L);self.D={};self.closed=False
    def add(self,k,q):
        if not q:return
        A=self.A;old=self.D.get(k)
        if old is None:self.H.add(3+len(k)+_qcells(q));self.D[k]=q
        else:
            z=A.add(q,old);d=_qcells(z)-_qcells(old)
            if d>0:self.H.add(d)
            self.D[k]=z
            if d<0:self.H.drop(-d)
    def pop(self,k):
        q=self.D.pop(k,None)
        if q is None:return self.A.zero
        self.H.drop(3+len(k)+_qcells(q));return q
    def get(self,k):return self.D.get(k,self.A.zero)
    def close(self):
        if not self.closed:self.closed=True;self.D.clear();self.H.close()

class Stage:
    def __init__(self,E):
        self.E=E;self.A=E.A;self.L=E.L;self.ready=Values(E.A);self.pending=Values(E.A)
        self.valid=True;self.z=E.A.zero;self.stats=Counter()
    def close(self):
        self.valid=False
        if self.ready is not None:self.ready.close();self.ready=None
        self.pending.close()
    def gate(self,i,p):self.pending.add((i,),p)
    def literal(self,w,k,d,p):
        if not p:return
        if k==len(self.E.words[w]):self.gate(d,p)
        else:self.ready.add((LIT,w,k,d),p)
    def raw(self,d,p):
        q=self.A.mul(p,self.A.half);self.gate(d,q);self.ready.add((RAW,d),q)
    def atom(self,d,h,p):
        if not p or h==ZERO:return
        A=self.A;t,s,k=self.E.P.landing(h)
        if t:self.gate(d,A.mul(p,t))
        if s:self.ready.add((ATOM,d,s),A.mul(p,k))
    def expand(self):
        """All pending gates at one actual raw prefix AFTER owner's
        completed-delimiter writes. Strict descending continuation IDs.
        Nonempty outer delimiters return to root only after emission.
        """
        E=self.E;A=self.A;B=E.B;C=E.C
        for i in reversed(range(len(C.nodes))):
            self.L.charge();p=self.pending.pop((i,))
            if not p:continue
            N=C.nodes[i];self.stats["epsilon_gates"]+=1
            if N.kind==0:
                a,D=B.end();self.ready.add(STOPKEY,A.mul(p,a))
                for w,q in D:self.literal(E.ids[w],0,C.root,A.mul(p,q))
            elif N.kind==1:self.literal(E.ids[N.value],0,N.dest[0],p)
            elif N.kind==2:
                r,R=B.leaf(N.value)
                if r:self.raw(N.dest[0],A.mul(p,r))
                for h,w in R:self.atom(N.dest[0],h,A.mul(p,w))
            elif N.kind in(3,4,5):
                W=B.tickets(N)
                if len(W)!=len(N.dest):raise ValueError("actual choice row extent")
                for j,q in zip(N.dest,W):self.gate(j,A.mul(p,q))
            else:raise ValueError("actual supported continuation kind")
        if self.pending.D:raise ArithmeticError("actual epsilon acyclic closure")
    def finish(self):
        if not self.valid or self.z<=0:raise ValueError("actual positive unpublished target stage")
        self.expand();A=self.A;E=self.E;z=E.mass(self.ready)
        if z!=self.z:raise ArithmeticError("actual proper target transition mass")
        # Exact normalization. Directed native variant instead uses
        # a common exact gauge and separately enclosed total.
        V=Values(A)
        try:
            for k,q in self.ready.D.items():V.add(k,A.div(q,z))
            if E.mass(V)!=1:raise ArithmeticError("actual normalized ready state")
            old=E.V;E.V=V;V=None;old.close();E.stats.update(self.stats)
        finally:
            if V is not None:V.close()
            self.close()

class Field:
    """Same actual one-field grammar/old mixture, exact point law.

    Program C has .nodes/.root; kinds/destination order match owner.
    Provider B returns actual normalized row launch weights and
    immutable primitive atom handles; .end() returns (STOP,delimiter
    rows). Owner may change B at public prefix cuts, not existing V.
    """
    def __init__(self,C,B,P,L,lam,*,owner_certified=False):
        if owner_certified is not True or type(P)is not Pool or not 0<=lam<=1:
            raise ValueError("actual same whole-field causal generator")
        self.C=C;self.B=B;self.P=P;self.L=L;self.A=Exact(L);self.H=Arena(L);self.V=Values(self.A)
        self.valid=False;self.pin=None;self.stats=Counter()
        try:
            if P.L is not L:raise ValueError("actual same class arena resource")
            self.pin=P.pin();W=set()
            if not 0<=C.root<len(C.nodes):raise ValueError("actual root continuation")
            for i,N in enumerate(C.nodes):
                L.charge()
                if N.kind not in range(6)or any(not 0<=j<i for j in N.dest):raise ValueError("actual acyclic epsilon continuation")
                if N.kind==1:
                    if type(N.value)is not bytes or not N.value:raise ValueError("actual positive literal")
                    W.add(N.value)
            a,D=B.end()
            if not a>0 or any(type(w)is not bytes or not w or q<=0 for w,q in D):raise ValueError("actual proper positive outer STOP/delimiter row")
            W.update(w for w,q in D);self.words=tuple(sorted(W));self.ids={w:i for i,w in enumerate(self.words)}
            self.H.add(sum(3+len(w)for w in self.words));self.valid=True
            S=Stage(self)
            try:S.ready.add(OLDKEY,self.A.q(1-lam));S.gate(C.root,self.A.q(lam));S.z=self.A.one;S.finish()
            finally:S.close()
        except BaseException:self.close();raise
    def close(self):
        self.valid=False
        if self.V is not None:self.V.close();self.V=None
        if self.pin is not None:self.pin.close();self.pin=None
        self.H.close()
    def check(self):
        if not self.valid:raise ValueError("actual live ready field")
        self.P.check()
    def mass(self,V):
        A=self.A;z=A.zero
        for k,q in V.D.items():
            self.L.charge()
            if k[0]==ATOM:q=A.mul(q,self.P.strict[k[2]].total)
            z=A.add(z,q)
        return z
    def parts(self,y=None):
        """Sparse forced-byte corrections plus two actual raw-law
        coefficients: stopped old PPM and byte-only fresh."""
        self.check();A=self.A;r=A.zero;B={}if y is None else A.zero;H=Arena(self.L)
        try:
            def add(c,q):
                nonlocal B
                if y is None:
                    if c not in B:H.add(3+_qcells(q));B[c]=q
                    else:
                        z=A.add(B[c],q);d=_qcells(z)-_qcells(B[c])
                        if d>0:H.add(d)
                        B[c]=z
                        if d<0:H.drop(-d)
                elif c==y:B=A.add(B,q)
            for k,q in self.V.D.items():
                self.L.charge();t=k[0]
                if t==RAW:r=A.add(r,q)
                elif t==LIT:add(self.words[k[1]][k[2]],q)
                elif t==ATOM:
                    if y is None:
                        for c,h,n in self.P.next(k[2]):add(c,A.mul(q,n))
                    else:
                        h=self.P.step(k[2],y)
                        if h!=ZERO:add(y,A.mul(q,self.P.mass(h)))
            return self.V.get(OLDKEY),r,B,self.V.get(STOPKEY)
        finally:H.close()
    def probability(self,y,p,h):
        A=self.A;self.check()
        if type(y)is not int or not 0<=y<=RAWSTOP or not 0<h<1 or p<=0:raise ValueError("actual old stopped target probability")
        if y==RAWSTOP:return A.add(A.mul(self.V.get(OLDKEY),h),self.V.get(STOPKEY))
        o,r,z,s=self.parts(y);return A.add(A.add(A.mul(o,p),A.mul(r,A.div(p,1-h))),z)
    def law(self,P):
        A=self.A;self.check()
        if len(P)!=257 or min(P)<=0 or sum(P)!=1:raise ValueError("actual normalized old byte/STOP row")
        o,r,D,s=self.parts();h=P[RAWSTOP];g=A.add(o,A.div(r,1-h));V=tuple(A.add(A.mul(g,p),D.get(y,A.zero))for y,p in enumerate(P[:RAWSTOP]))+(A.add(A.mul(o,h),s),)
        if min(V)<=0 or sum(V)!=1:raise ArithmeticError("actual complete positive grammar mixture row")
        return V
    def advance(self,y,p,h):
        """Pure target stage. Owner commits old/public observed state
        and THEN calls stage.finish; on precommit refusal exact V alive."""
        A=self.A;self.check()
        if type(y)is not int or not 0<=y<RAWSTOP or not 0<h<1 or p<=0:raise ValueError("actual old stopped byte target")
        b=A.div(p,1-h);S=Stage(self);z=A.zero
        try:
            for k,q in self.V.D.items():
                self.L.charge();t=k[0];x=A.zero
                if t==OLD:x=A.mul(q,p);S.ready.add(OLDKEY,x)
                elif t==RAW:x=A.mul(q,b);S.raw(k[1],x)
                elif t==LIT:
                    if self.words[k[1]][k[2]]==y:x=q;S.literal(k[1],k[2]+1,k[3],q)
                elif t==ATOM:
                    v=self.P.step(k[2],y)
                    if v!=ZERO:x=A.mul(q,self.P.mass(v));S.atom(k[1],v,q)
                if x:z=A.add(z,x)
            if not z:raise ArithmeticError("actual strict old reserve/positive target")
            S.z=z;return S
        except BaseException:S.close();raise
    def receipt(self):
        self.check();D=Counter(k[0]for k in self.V.D)
        return dict(self.stats,ready=len(self.V.D),kinds=dict(D),ready_named_cells=self.V.H.n,
                    static_words_named_cells=self.H.n,primitive=self.P.receipt())

