"""Exact proper variable-length raw substring donor.

Actual prior completed raw fields, starts 0..len(s) inclusive of
right boundary, arbitrary nonnegative decoded start tickets (uniform,
piecewise or explicit), one complete denominator. Before each byte,
geometric STOP hazard h; at donor end STOP forced. No cross-field
substrings. Source target-only overlapping KMP postings and online
pointer prefix pushforward are SAME law. Actual old reserve handled
once per raw observation, no target-derived start selection.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
from collections import Counter
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

STOP=256
def nat(x):return type(x)is int and x>=0
def cells(x):return 2+(abs(x.numerator).bit_length()+63)//64+(x.denominator.bit_length()+63)//64

class Exact:
    def __init__(self,L):self.L=L
    def f(self,x):
        z=F(x)
        if z<0:raise ValueError("actual nonnegative donor weight")
        if self.L.bits is not None and max(z.numerator.bit_length(),z.denominator.bit_length())>self.L.bits:raise Refused("actual donor rational limb cap")
        return z
    def add(self,x,y):self.L.charge();return self.f(x+y)
    def sub(self,x,y):self.L.charge();return self.f(x-y)
    def mul(self,x,y):self.L.charge();return self.f(x*y)
    def div(self,x,y):
        if not y:raise ValueError("actual positive denominator")
        self.L.charge();return self.f(x/y)
    def power(self,x,n):
        if not nat(n):raise ValueError("actual observed prefix length")
        z=F(1)
        while n:
            if n&1:z=self.mul(z,x)
            n>>=1
            if n:x=self.mul(x,x)
        return z

class Snapshot:
    """Borrow actual complete immutable prior fields. Their raw
    storage belongs to actual owner (pinned for snapshot lifetime).
    No future field reader or target included."""
    def __init__(self,L,words,*,owner_certified=False):
        if owner_certified is not True or type(words)is not tuple or any(type(w)is not bytes for w in words):raise ValueError("actual prior completed raw donor fields")
        self.L=L;self.A=Exact(L);self.H=Arena(L);self.words=words;self.valid=False
        try:self.H.add(1+len(words));self.starts=sum(len(w)+1 for w in words);self.valid=True
        except BaseException:self.close();raise
    def close(self):self.valid=False;self.words=();self.H.close()
    def check(self):
        if not self.valid:raise ValueError("actual immutable donor prior lease")
    def receipt(self):
        self.check();return dict(fields=len(self.words),starts=self.starts,borrowed_raw_bytes=sum(map(len,self.words)),named_cells=self.H.n)

@dataclass(frozen=True)
class Run:
    lo:int;hi:int;weight:F

class Plan:
    """Complete start ticket distribution, no target. Per-field runs
    disjoint, contiguous partition of [0,len(s)+1), including endpoint.
    Exact cumulative weights support arbitrary learned positive runs.
    """
    def __init__(self,S,rows,*,owner_certified=False):
        if owner_certified is not True or type(S)is not Snapshot:raise ValueError("actual pretarget learned start distribution")
        S.check();self.S=S;self.L=S.L;self.A=S.A;self.H=Arena(S.L);self.valid=False;self.rows=[];self.ends=[];self.cum=[];self.total=F(0);self.uniform=None
        if type(rows)is not tuple or len(rows)!=len(S.words):raise ValueError("actual complete start weight field extent")
        try:
            U=[]
            for s,R in zip(S.words,rows):
                if type(R)is not tuple or not R:raise ValueError("actual full inclusive start partition")
                D=[];E=[];C=[F(0)];p=0
                for q in R:
                    if type(q)is not tuple or len(q)!=3:raise ValueError("actual exact weighted interval")
                    a,b,w=q;w=self.A.f(w)
                    if not nat(a)or not nat(b)or a!=p or not a<b<=len(s)+1:raise ValueError("actual disjoint complete start interval")
                    self.L.charge();z=self.A.add(C[-1],self.A.mul(w,b-a))
                    self.H.add(5+cells(w)+cells(z));D.append(Run(a,b,w));E.append(b);C.append(z);p=b;U.append(w)
                if p!=len(s)+1:raise ValueError("actual complete all physical starts")
                self.total=self.A.add(self.total,C[-1]);self.rows.append(tuple(D));self.ends.append(tuple(E));self.cum.append(tuple(C))
            self.rows=tuple(self.rows);self.ends=tuple(self.ends);self.cum=tuple(self.cum);self.uniform=U[0]if U and all(x==U[0]for x in U)else None;self.valid=True
        except BaseException:self.close();raise
    @classmethod
    def uniform_plan(cls,S,w=1,*,owner_certified=False):
        return cls(S,tuple(((0,len(s)+1,F(w)),)for s in S.words),owner_certified=owner_certified)
    @classmethod
    def explicit(cls,S,weight,*,owner_certified=False):
        """Actual deterministic pretarget callable; evaluate EVERY
        physical start once, run compress equal adjacent weights."""
        if owner_certified is not True or not callable(weight):raise ValueError("actual pure decoded start ticket operation")
        S.check();A=S.A;H=Arena(S.L);R=[]
        try:
            for j,s in enumerate(S.words):
                q=[];a=0;prev=None
                for p in range(len(s)+1):
                    S.L.charge();w=A.f(weight(j,p))
                    if prev is None:prev=w
                    elif w!=prev:H.add(3+cells(prev));q.append((a,p,prev));a=p;prev=w
                H.add(3+cells(prev));q.append((a,len(s)+1,prev));R.append(tuple(q))
            return cls(S,tuple(R),owner_certified=True)
        finally:H.close()
    def close(self):self.valid=False;self.rows=();self.ends=();self.cum=();self.H.close()
    def check(self):
        self.S.check()
        if not self.valid:raise ValueError("actual immutable start ticket plan")
    def point(self,j,p):
        self.check()
        if not nat(j)or j>=len(self.rows)or not nat(p)or p>=self.ends[j][-1]:raise ValueError("actual physical start")
        self.L.charge();return self.uniform if self.uniform is not None else self.rows[j][bisect_right(self.ends[j],p)].weight
    def _prefix(self,j,p):
        self.L.charge()
        if p==self.ends[j][-1]:return self.cum[j][-1]
        k=bisect_right(self.ends[j],p);r=self.rows[j][k];return self.A.add(self.cum[j][k],self.A.mul(r.weight,p-r.lo))
    def mass(self,j,a,b):
        self.check()
        if not nat(j)or j>=len(self.rows)or not nat(a)or not nat(b)or not a<=b<=self.ends[j][-1]:raise ValueError("actual start range")
        if self.uniform is not None:return self.A.mul(self.uniform,b-a)
        return self.A.sub(self._prefix(j,b),self._prefix(j,a))
    def starts(self,j):
        for r in self.rows[j]:
            if r.weight:
                for p in range(r.lo,r.hi):yield p,r.weight
    def receipt(self):
        self.check();return dict(runs=sum(map(len,self.rows)),uniform=self.uniform is not None,total=self.total,named_cells=self.H.n)

@dataclass(frozen=True)
class Target:
    hit:F;terminal:F;total:F;mass:F;matched_slots:int;terminal_slots:int

class Occurrences:
    """Actual target-only source posting acquisition (overlapping KMP).
    Empty target represented by all start intervals, no Cartesian
    substring list. This is likelihood evaluation only, not runtime
    candidate formation or deployed target data."""
    def __init__(self,S,w,*,owner_certified=False):
        if owner_certified is not True or type(S)is not Snapshot or type(w)is not bytes:raise ValueError("actual observed target for same-law likelihood")
        S.check();self.S=S;self.L=S.L;self.H=Arena(S.L);self.w=w;self.hits=[];self.terminal=[];self.valid=False
        H=Arena(S.L);m=len(w)
        try:
            if m:
                H.add(m);pi=[0]*m;j=0
                for i in range(1,m):
                    self.L.charge()
                    while j and w[j]!=w[i]:self.L.charge();j=pi[j-1]
                    if w[j]==w[i]:j+=1
                    pi[i]=j
            for s in S.words:
                if not m:
                    self.H.add(2);self.hits.append(range(len(s)+1));self.terminal.append(len(s));continue
                q=[];j=0
                for i,b in enumerate(s):
                    self.L.charge()
                    while j and w[j]!=b:self.L.charge();j=pi[j-1]
                    if w[j]==b:j+=1
                    if j==m:self.H.add(1);q.append(i+1-m);j=pi[j-1]
                self.H.add(2);self.hits.append(tuple(q));self.terminal.append(q[-1]if q and q[-1]+m==len(s)else None)
            self.hits=tuple(self.hits);self.terminal=tuple(self.terminal);self.valid=True
        except BaseException:self.close();raise
        finally:H.close()
    def close(self):self.valid=False;self.hits=();self.terminal=();self.H.close()
    def check(self,P):
        self.S.check();P.check()
        if not self.valid or P.S is not self.S:raise ValueError("actual same complete prior occurrence/weight snapshot")
    def weighted(self,P,h):
        self.check(P);A=P.A;L=P.L;h=A.f(h)
        if h>1:raise ValueError("actual geometric STOP hazard")
        H=T=F(0);n=z=0;m=len(self.w)
        for j,(Q,t)in enumerate(zip(self.hits,self.terminal)):
            n+=len(Q)
            if t is not None:T=A.add(T,P.point(j,t));z+=1
            if not m:H=A.add(H,P.cum[j][-1]);continue
            if P.uniform is not None:H=A.add(H,A.mul(P.uniform,len(Q)));continue
            # Same exact weighted sum by sorted interval postings or
            # direct point lookup; choose lower named comparison upper,
            # not claimed wall-cost dominance.
            nr=len(P.rows[j]);nq=len(Q)
            pc=1+nr.bit_length();rc=2*(nq.bit_length()+1)
            if nq*pc<=nr*rc:
                for p in Q:H=A.add(H,P.point(j,p))
            else:
                for r in P.rows[j]:
                    L.charge();k=bisect_left(Q,r.hi)-bisect_left(Q,r.lo)
                    if k and r.weight:H=A.add(H,A.mul(r.weight,k))
        if not 0<=T<=H<=P.total:raise AssertionError("actual complete weighted donor hits")
        v=F(0)if not P.total else A.div(A.mul(A.power(1-h,m),A.add(T,A.mul(h,A.sub(H,T)))),P.total)
        return Target(H,T,P.total,v,n,z)

@dataclass(frozen=True)
class Stage:
    owner:object;revision:int;y:int;prob:F
    rows:object;mass:F;terminal:F

class Cursor:
    """Exact online prefix pointer state. Initially all starts as
    weight runs, thereafter only actual compatible physical starts.
    Prepare one observed symbol's conditional law and child before
    commit, no target-dependent pre-law. Full law one histogram scan.
    """
    def __init__(self,S,P,h,*,owner_certified=False):
        if owner_certified is not True or type(P)is not Plan or P.S is not S:raise ValueError("actual immutable donor law")
        P.check();self.S=S;self.P=P;self.L=S.L;self.A=S.A;self.h=self.A.f(h)
        if self.h>1 or not P.total:raise ValueError("actual nonempty proper donor")
        self.H=Arena(S.L);self.Q=Arena(S.L);self.rows=None;self.W=P.total;self.T=F(0);self.depth=0;self.revision=0;self.pending=None;self.valid=True;self.done=False;self.stats=Counter()
        try:
            for j,s in enumerate(S.words):self.T=self.A.add(self.T,P.point(j,len(s)))
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.pending=None;self.rows=();self.H.close();self.Q.close()
    def check(self):
        self.P.check()
        if not self.valid or self.done:raise ValueError("actual live stopped donor prefix")
    def _iter(self):
        if self.rows is None:
            for j,s in enumerate(self.S.words):
                for p,w in self.P.starts(j):yield j,p,w
        else:
            for j,Q in self.rows:
                for p in Q:yield j,p,self.P.point(j,p)
    def _clear(self):self.pending=None;self.Q.close()
    def prepare(self,y):
        self.check()
        if not nat(y)or y>STOP:raise ValueError("actual raw byte+STOP")
        if self.pending is not None and self.pending.y==y:return self.pending
        self._clear();A=self.A;L=self.L
        try:
            if not self.W:p=F(0);R=();z=t=F(0)
            elif y==STOP:p=A.div(A.add(self.T,A.mul(self.h,A.sub(self.W,self.T))),self.W);R=None;z=t=F(0)
            elif self.h==1:p=F(0);R=();z=t=F(0)
            else:
                R=[];z=t=F(0);j0=-1;Q=None
                for j,k,w in self._iter():
                    L.charge();self.stats["pointer_visits"]+=1;s=self.S.words[j];i=k+self.depth
                    if i>=len(s)or s[i]!=y:continue
                    if j!=j0:
                        self.Q.add(3);Q=[];R.append((j,Q));j0=j
                    self.Q.add(1);Q.append(k);z=A.add(z,w)
                    if i+1==len(s):t=A.add(t,w)
                R=tuple((j,tuple(Q))for j,Q in R);p=A.div(A.mul(1-self.h,z),self.W)
            self.pending=Stage(self,self.revision,y,p,R,z,t);return self.pending
        except BaseException:self._clear();raise
    def probability(self,y):return self.prepare(y).prob
    def law(self):
        self.check();A=self.A;R=[F(0)]*(STOP+1)
        if not self.W:return tuple(R) # dead branch, outer mass zero
        if self.h==1:R[STOP]=F(1);return tuple(R)
        for j,p,w in self._iter():
            self.L.charge();self.stats["histogram_visits"]+=1;s=self.S.words[j];i=p+self.depth
            if i<len(s):R[s[i]]=A.add(R[s[i]],w)
        if sum(R)!=self.W-self.T:raise AssertionError("actual full prefix continuation weight")
        for y in range(STOP):R[y]=A.div(A.mul(1-self.h,R[y]),self.W)
        R[STOP]=A.div(A.add(self.T,A.mul(self.h,A.sub(self.W,self.T))),self.W)
        if sum(R)!=1:raise AssertionError("actual proper stopped donor row")
        return tuple(R)
    def commit(self,y,P=None):
        self.check();P=self.prepare(y)if P is None else P
        if type(P)is not Stage or P is not self.pending or P.owner is not self or P.revision!=self.revision or P.y!=y:raise ValueError("actual same prepared pointer prefix")
        try:
            if y==STOP:self.done=True;self._clear();self.H.close();self.rows=()
            else:
                self.H.close();self.H=self.Q;self.Q=Arena(self.L);self.rows=P.rows;self.W=P.mass;self.T=P.terminal;self.depth+=1;self.pending=None;self.revision+=1
            return P.prob
        except BaseException:self.close();raise
    def receipt(self):
        return dict(self.stats,depth=self.depth,active_slots=sum(r.hi-r.lo for R in self.P.rows for r in R if r.weight)if self.rows is None else sum(len(Q)for j,Q in self.rows),
            live_cells=self.H.n,pending_cells=self.Q.n,scope="actual matched physical pointers, no duplicate raw bytes")

class Reader:
    """One actual proper stopped field, strict old reserve, one old
    observation per symbol. Prior snapshot and weights immutable at
    launch; outer caller writes completed raw field only after STOP.
    """
    def __init__(self,old,S,P,h,gate,*,cursor_factory=Cursor,owner_certified=False,check_observe=False):
        if owner_certified is not True or type(check_observe)is not bool:raise ValueError("actual same proper old raw field owner")
        P.check();self.old=old;self.L=S.L;self.A=S.A;g=self.A.f(gate)
        if g>=1:raise ValueError("actual strict old reserve")
        self.a=1-g if P.total else F(1);self.C=None;self.valid=True;self.done=False;self.verify=check_observe;self.pending=None;self.Brow=None;self.H=Arena(S.L)
        if self.a<1:self.C=cursor_factory(S,P,h,owner_certified=True)
    def close(self):
        self.valid=False;self.pending=None;self.Brow=None;self.H.close()
        if self.C is not None:self.C.close();self.C=None
    def check(self):
        if not self.valid or self.done:raise ValueError("actual live stopped mixture field")
    def _old(self,y):
        if not nat(y)or y>STOP:raise ValueError("actual raw byte+STOP")
        if self.Brow is not None:return self.Brow[y]
        z=self.A.f(self.old.probability(y))
        if not 0<z<=1:raise ValueError("actual positive proper old symbol law")
        return z
    def prepare(self,y):
        self.check()
        if self.pending is not None and self.pending[0]==y:return self.pending
        self.pending=None
        A=self.A;b=self._old(y);P=None if self.C is None else self.C.prepare(y);d=F(0)if P is None else P.prob;z=A.add(A.mul(self.a,b),A.mul(1-self.a,d));a=A.div(A.mul(self.a,b),z)
        self.pending=(y,b,P,z,a);return self.pending
    def probability(self,y):return self.prepare(y)[3]
    def law(self):
        self.check();A=self.A;B=self.Brow
        if B is None:
            B=tuple(map(A.f,self.old.law()))if hasattr(self.old,"law")else tuple(self._old(y)for y in range(STOP+1))
            if len(B)!=STOP+1 or any(not b for b in B)or sum(B)!=1:raise ValueError("actual full proper old row")
            self.H.add(sum(cells(b)for b in B));self.Brow=B
        if self.C is None:return B
        D=self.C.law();Q=tuple(A.add(A.mul(self.a,b),A.mul(1-self.a,d))for b,d in zip(B,D))
        if sum(Q)!=1:raise AssertionError("actual normalized whole-field mixture prefix")
        return Q
    def observe(self,y):
        _,b,P,z,a=self.prepare(y)
        try:
            v=self.old.observe(y)
            if self.verify and F(v)!=b:raise ArithmeticError("actual old observe parity")
            if self.C is not None:self.C.commit(y,P)
            self.a=a;self.pending=None;self.Brow=None;self.H.close()
            if y==STOP:self.done=True
            if self.done or self.a==1:
                if self.C is not None:self.C.close();self.C=None
            return z
        except BaseException:self.close();raise

