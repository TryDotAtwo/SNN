"""Exact input-fragment donor over actual first delimiter-or-STOP cuts.

Prior nonempty completed source fragment bodies with physical integer
multiplicity, frozen at query launch. At each query fragment start:
body law (1-g)*old first-cut body + g*empirical source body. Conditional
terminator is the same actual old cut row after the observed body.
One causal old shadow advances on every raw observation. No targets
used in dictionary/launch selection.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import Counter
from raw_substring_donor import Exact,Arena,Refused,STOP,nat,cells

def integers(D):
    D=tuple(D)
    if any(type(y)is not int or not 0<=y<STOP for y in D)or len(set(D))!=len(D):raise ValueError("actual raw delimiter set")
    return frozenset(D)

def icells(n):return 1+(n.bit_length()+63)//64

def count(L,n):
    if L.bits is not None and n.bit_length()>L.bits:raise Refused("actual fragment count limb cap")
    return n

class Bank:
    """Actual observed prior complete nonempty fragments. Optional
    trie is derived later; this complete dictionary is exact fallback."""
    def __init__(self,L,delimiters,*,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual causal prior source")
        self.L=L;self.D=integers(delimiters);self.cut=self.D|{STOP};self.C={};self.first=Counter();self.total=0;self.rev=0;self.H=Arena(L);self.live=True
        try:self.H.add(icells(0))
        except BaseException:self.close();raise
    def check(self):
        if not self.live:raise ValueError("actual live source fragment bank")
    def add(self,w,n=1):
        self.check()
        if type(w)is not bytes or not w or any(y in self.D for y in w)or not nat(n)or not n:raise ValueError("actual nonempty prior first-cut body")
        L=self.L;L.charge(len(w)+1);old=self.C.get(w);c=count(L,(old or 0)+n);f0=self.first.get(w[0]);f=count(L,(f0 or 0)+n);N=count(L,self.total+n)
        q=(2+len(w)+icells(c)if old is None else icells(c)-icells(old))+(2+icells(f)if f0 is None else icells(f)-icells(f0))+icells(N)-icells(self.total)
        self.H.add(q)
        try:self.C[w]=c;self.first[w[0]]=f;self.total=N;self.rev+=1
        except BaseException:self.close();raise
    def close(self):
        if not self.live:return
        self.live=False;self.C.clear();self.first.clear();self.H.close()
    def receipt(self):
        self.check();return dict(unique_bodies=len(self.C),physical_nonempty_fragments=self.total,unique_body_bytes=sum(map(len,self.C)),named_cells=self.H.n)

class Node:
    def __init__(self):self.total=0;self.term=0;self.child={}

class Trie:
    """Pure complete index over same prior dictionary, no source
    duplication requirement beyond the optional trie representation."""
    def __init__(self,B):
        B.check();self.B=B;self.rev=B.rev;self.H=Arena(B.L);self.N=[];self.live=False
        try:
            self._new()
            for w,c in B.C.items():
                j=0;self._inc(j,c)
                for y in w:
                    B.L.charge();k=self.N[j].child.get(y)
                    if k is None:
                        k=self._new();self.H.add(2);self.N[j].child[y]=k
                    j=k;self._inc(j,c)
                x=self.N[j];n=count(B.L,x.term+c);self.H.add(icells(n)-icells(x.term));x.term=n
            if self.N[0].total!=B.total or self.N[0].term:raise AssertionError("actual complete nonempty donor trie")
            self.live=True
        except BaseException:self.close();raise
    def _new(self):
        self.H.add(3+2*icells(0));self.N.append(Node());return len(self.N)-1
    def _inc(self,j,c):
        self.B.L.charge();x=self.N[j];n=count(self.B.L,x.total+c);self.H.add(icells(n)-icells(x.total));x.total=n
    def check(self):
        self.B.check()
        if not self.live or self.B.rev!=self.rev:raise ValueError("actual same immutable prior trie")
    def close(self):self.live=False;self.N=[];self.H.close()

class Plan:
    """Frozen complete prior law. Optional trie refused before any
    current target observation; direct dictionary remains exact.
    Without actual amortization evidence auto makes no extra probe."""
    def __init__(self,B,*,mode="auto",owner_certified=False):
        if owner_certified is not True or mode not in("auto","direct","trie"):raise ValueError("actual immutable donor launch")
        B.check();self.B=B;self.rev=B.rev;self.L=B.L;self.total=B.total;self.T=None;self.live=True;self.mode="direct";self.refused=False
        if mode=="trie" and B.total:
            try:self.T=Trie(B);self.mode="trie"
            except (Refused,MemoryError):self.refused=True
    def check(self):
        self.B.check()
        if not self.live or self.B.rev!=self.rev:raise ValueError("actual same immutable prior fragment law")
        if self.T is not None:self.T.check()
    def cursor(self):
        self.check()
        if not self.total:raise ValueError("actual positive prior donor mass")
        return Cursor(self)
    def close(self):
        self.live=False
        if self.T is not None:self.T.close();self.T=None
    def receipt(self):
        self.check();return dict(mode=self.mode,optional_refused=self.refused,prior=self.B.receipt(),
            trie_nodes=0 if self.T is None else len(self.T.N),trie_cells=0 if self.T is None else self.T.H.n)

@dataclass(frozen=True)
class Pick:
    owner:object;revision:int;y:int;weight:int;child:object

class Cursor:
    """One retained latent prior body posterior under current prefix.
    Trie is local node state; direct route computes a complete next
    integer row from all prior words matching the current prefix."""
    def __init__(self,P):
        self.P=P;self.L=P.L;self.live=True;self.rev=0;self.W=P.total;self.i=0;self.p=b"";self.H=Arena(self.L);self.R=Arena(self.L);self.cached=None;self.pending=None;self.stats=Counter()
    def check(self):
        self.P.check()
        if not self.live or not self.W:raise ValueError("actual positive donor prefix")
    def _row(self):
        self.check()
        if self.P.T is not None:
            x=self.P.T.N[self.i];return x.term,{y:self.P.T.N[j].total for y,j in x.child.items()}
        if not self.p:return 0,self.P.B.first
        if self.cached is not None:return self.cached
        C={};t=0;m=len(self.p)
        try:
            for w,n in self.P.B.C.items():
                self.L.charge(1+min(m,len(w)));self.stats["direct_word_visits"]+=1
                if not w.startswith(self.p):continue
                if len(w)==m:t=count(self.L,t+n)
                else:
                    y=w[m];old=C.get(y);q=count(self.L,(old or 0)+n)
                    self.R.add(2+icells(q)if old is None else icells(q)-icells(old));C[y]=q
            if t+sum(C.values())!=self.W:raise AssertionError("actual complete direct next count row")
            self.R.add(icells(t));self.cached=(t,C);return self.cached
        except BaseException:self.R.close();self.cached=None;raise
    def prepare(self,y):
        self.check()
        if not nat(y)or y>STOP:raise ValueError("actual raw donor symbol")
        if self.pending is not None and self.pending.y==y:return self.pending
        self.L.charge()
        if self.P.T is not None:
            x=self.P.T.N[self.i]
            if y in self.P.B.cut:Q=Pick(self,self.rev,y,x.term,None)
            else:
                j=x.child.get(y);Q=Pick(self,self.rev,y,0 if j is None else self.P.T.N[j].total,j)
        else:
            t,H=self._row();Q=Pick(self,self.rev,y,t if y in self.P.B.cut else H.get(y,0),None)
        self.pending=Q;return Q
    def row(self):return self._row()
    def commit(self,P):
        self.check()
        if type(P)is not Pick or P is not self.pending or P.owner is not self or P.revision!=self.rev or not P.weight or P.y in self.P.B.cut:
            raise ValueError("actual same positive nonterminal donor prefix")
        try:
            if self.P.T is not None:self.i=P.child
            else:self.H.add(1);self.p+=bytes((P.y,));self.R.close();self.cached=None
            self.W=P.weight;self.rev+=1;self.pending=None
        except BaseException:self.close();raise
    def close(self):
        self.live=False;self.H.close();self.R.close();self.cached=None;self.pending=None;self.p=b""

class Fragment:
    """One stopped fragment; actual old branch and donor branch mix
    at fragment launch. Per-symbol posterior, not resampling branch."""
    def __init__(self,old,P,gate,stop_floor,*,owner_certified=False,verify=False):
        if owner_certified is not True or type(verify)is not bool:raise ValueError("actual same proper first-cut old law")
        P.check();self.old=old;self.P=P;self.L=P.L;self.A=A=Exact(P.L);g=A.f(gate);self.floor=A.f(stop_floor)
        if not g<1 or not 0<self.floor<=1:raise ValueError("actual strict old reserve and uniform STOP floor")
        self.a=1-g if P.total else F(1);self.C=P.cursor()if self.a<1 else None;self.cut=P.B.cut
        self.pending=None;self.B=None;self.H=Arena(self.L);self.live=True;self.done=False;self.verify=verify
    def check(self):
        self.P.check()
        if not self.live or self.done:raise ValueError("actual live fragment")
    def close(self):
        self.live=False;self.pending=None;self.B=None;self.H.close()
        if self.C is not None:self.C.close();self.C=None
    def _old(self,y):
        if not nat(y)or y>STOP:raise ValueError("actual raw symbol")
        b=self.B[y]if self.B is not None else self.A.f(self.old.probability(y))
        if not 0<b<=1 or y==STOP and b<self.floor:raise ValueError("actual old positive row/floor")
        return b
    def _cut_mass(self):
        A=self.A;z=F(0)
        for y in sorted(self.cut):z=A.add(z,self._old(y))
        if not 0<z<=1:raise ValueError("actual proper old cut row")
        return z
    def prepare(self,y):
        self.check()
        if self.pending is not None and self.pending[0]==y:return self.pending
        self.pending=None;A=self.A;b=self._old(y);d=F(0);Q=None
        if self.C is not None:
            Q=self.C.prepare(y)
            if Q.weight:
                d=A.div(F(Q.weight),F(self.C.W))
                if y in self.cut:d=A.mul(d,A.div(b,self._cut_mass()))
        z=A.add(A.mul(self.a,b),A.mul(1-self.a,d));a=A.div(A.mul(self.a,b),z)
        self.pending=(y,b,Q,z,a);return self.pending
    def probability(self,y):return self.prepare(y)[3]
    def law(self):
        self.check();self.pending=None;A=self.A;B=self.B
        if B is None:
            B=tuple(map(A.f,self.old.law()))if hasattr(self.old,"law")else tuple(self._old(y)for y in range(257))
            if len(B)!=257 or any(not b for b in B)or sum(B)!=1 or B[STOP]<self.floor:raise ValueError("actual full proper old row")
            self.H.add(sum(cells(b)for b in B));self.B=B
        if self.C is None:return B
        t,H=self.C.row();W=self.C.W;T=self._cut_mass();D=[F(0)]*257
        for y,n in H.items():D[y]=A.div(F(n),F(W))
        if t:
            q=A.div(F(t),F(W))
            for y in self.cut:D[y]=A.mul(q,A.div(B[y],T))
        if sum(D)!=1:raise AssertionError("actual normalized donor conditional cut row")
        Q=tuple(A.add(A.mul(self.a,b),A.mul(1-self.a,d))for b,d in zip(B,D))
        if sum(Q)!=1:raise AssertionError("actual normalized fragment mixture")
        return Q
    def observe(self,y):
        _,b,P,z,a=self.prepare(y)
        try:
            v=self.old.observe(y)
            if self.verify and F(v)!=b:raise ArithmeticError("actual old observation parity")
            self.a=a;self.pending=None;self.B=None;self.H.close()
            if y in self.cut:
                self.done=True
                if self.C is not None:self.C.close();self.C=None
            elif self.C is not None:
                if a==1:self.C.close();self.C=None
                else:self.C.commit(P)
            return z
        except BaseException:self.close();raise

class Frame:
    """Generic observed K-field clock. Source phases collect actual
    nonempty prior cut bodies; disjoint active query phases use frozen
    prior plan. All other fields are exactly old. No new stored state
    at true frame reset; physical CP/old snapshot is caller-owned."""
    def __init__(self,L,old,K,delimiters,source_phases,gates,stop_floors,*,mode="auto",owner_certified=False,verify=False,phase=None,at_boundary=None):
        if owner_certified is not True or not nat(K)or not K or len(gates)!=K or len(stop_floors)!=K or type(verify)is not bool or mode not in("auto","direct","trie"):
            raise ValueError("actual causal fragment clock/model")
        self.L=L;A=Exact(L);self.A=A;self.old=old;self.K=K;self.D=integers(delimiters);self.cut=self.D|{STOP}
        self.src=frozenset(source_phases);self.gates=tuple(map(A.f,gates));self.floors=tuple(map(A.f,stop_floors));self.mode=mode;self.verify=verify;self.phase_fn=phase
        if any(not nat(j)or j>=K or self.gates[j]for j in self.src)or any(g>=1 or g and not 0<f<=1 for g,f in zip(self.gates,self.floors)):
            raise ValueError("actual disjoint source/active query and strict stop proof")
        self.j=0;self.fields=0;self.offset=0;self.raw=bytearray();self.H=Arena(L);self.B=None;self.P=None;self.F=None;self.live=True
        try:
            self._clock()
            if at_boundary is not None and not at_boundary(self.old):raise ValueError("actual old complete frame reset")
            self.B=Bank(L,self.D,owner_certified=True);self._start()
        except BaseException:self.close();raise
    def _clock(self):
        if self.phase_fn is not None and self.phase_fn(self.old)!=self.j:raise ValueError("actual same old field phase")
    def _start(self):
        self._clock()
        if self.gates[self.j] and self.B.total:
            self.P=Plan(self.B,mode=self.mode,owner_certified=True)
            self._fragment()
    def _fragment(self):
        if self.P is not None:
            self.F=Fragment(self.old,self.P,self.gates[self.j],self.floors[self.j],owner_certified=True,verify=self.verify)
    def _drop_field(self):
        if self.F is not None:self.F.close();self.F=None
        if self.P is not None:self.P.close();self.P=None
    def close(self):
        self.live=False;self._drop_field();self.H.close();self.raw.clear()
        if self.B is not None:self.B.close();self.B=None
    def check(self):
        if not self.live:raise ValueError("actual live fragment frame")
        self._clock()
    def probability(self,y):
        self.check();return self.F.probability(y)if self.F is not None else self.old.probability(y)
    def law(self):
        self.check();return self.F.law()if self.F is not None else self.old.law()
    def observe(self,y):
        self.check()
        if not nat(y)or y>STOP:raise ValueError("actual raw byte+STOP")
        writing=self.j in self.src
        if writing and y not in self.cut:self.H.add(1) # reserve observed body byte before public commit
        try:
            z=self.F.observe(y)if self.F is not None else self.old.observe(y)
            if writing:
                if y in self.cut:
                    if self.raw:self.B.add(bytes(self.raw))
                    self.raw.clear();self.H.close()
                else:self.raw.append(y)
            if y==STOP:
                self._drop_field();self.fields+=1;self.offset=0;self.j=(self.j+1)%self.K
                if not self.j:
                    self.B.close();self.B=Bank(self.L,self.D,owner_certified=True)
                self._start()
            elif y in self.D and self.F is not None:
                self.F.close();self.F=None;self._fragment() # same frozen prior, new mixture
            if y!=STOP:self.offset+=1
            return z
        except BaseException:self.close();raise
    def reset_boundary(self):
        self.check();return self.j==0 and not self.offset and not self.raw and not self.B.total and self.F is None and self.P is None
    def receipt(self):
        self.check();return dict(phase=self.j,fields=self.fields,offset=self.offset,prior=self.B.receipt(),plan=None if self.P is None else self.P.receipt(),source_pending_bytes=len(self.raw))

