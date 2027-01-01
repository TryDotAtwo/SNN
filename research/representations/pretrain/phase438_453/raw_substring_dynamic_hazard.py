"""Exact common causal prefix-varying STOP hazard on substring donor.

The same h(prefix) is applied to EVERY still compatible physical
start, before the next byte; forced donor boundary STOP unchanged.
Common past survival cancels in conditional pointer weights.
Hazard state changes only after actual observed bytes. Arbitrary
pure decoded finite state controller; no target lookahead or
per-start redraw. Same direct/index/integer native pointer backend.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from latent_rule_provenance import Arena
from raw_substring_donor import Cursor,Target,STOP,nat,cells

@dataclass(frozen=True)
class Hazard:
    initial:object
    rate:object # pure actual state -> exact common h
    advance:object # actual state,observed byte -> new state
    state_cells:object
    def __post_init__(self):
        if any(not callable(x)for x in(self.rate,self.advance,self.state_cells)):raise ValueError("actual decoded causal hazard controller")
        hash(self.initial)

class Suffix:
    """Optional exact finite suffix controller with actual physical
    ordered rule precedence. Field-start hazard separately decoded.
    Not a fixed one-suffix family; arbitrary finite ordered suffixes.
    """
    def __init__(self,default,start,rows):
        self.default=F(default);self.start=F(start);self.rows=tuple((w,F(h))for w,h in rows)
        if not 0<=self.default<=1 or not 0<=self.start<=1 or any(type(w)is not bytes or not 0<=h<=1 for w,h in self.rows):
            raise ValueError("actual exact common suffix hazard")
        self.width=max(map(lambda x:len(x[0]),self.rows),default=0)
    def rate(self,s):
        first,tail=s
        if first:return self.start
        for w,h in self.rows:
            if tail.endswith(w):return h
        return self.default
    def advance(self,s,y):
        if not nat(y)or y>=STOP:raise ValueError("actual observed donor prefix byte")
        return False,(s[1]+bytes((y,)))[-self.width:]if self.width else b""
    def controller(self):return Hazard((True,b""),self.rate,self.advance,lambda s:2+len(s[1]))

def hazard(A,H,s):
    x=A.f(H.rate(s))
    if x>1:raise ValueError("actual proper common STOP hazard")
    return x

def target(O,P,H,*,owner_certified=False):
    """Exact complete source target with actual common prefix hazard.
    Reuse actual KMP weighted H/T/W, no changed occurrence geometry."""
    if owner_certified is not True or type(H)is not Hazard:raise ValueError("actual decoded source hazard")
    Q=O.weighted(P,0);A=P.A;s=H.initial;z=F(1)
    for y in O.w:
        P.L.charge();h=hazard(A,H,s);z=A.mul(z,1-h);s=H.advance(s,y);hash(s)
    h=hazard(A,H,s)
    v=F(0)if not Q.total else A.div(A.mul(z,A.add(Q.terminal,A.mul(h,A.sub(Q.hit,Q.terminal)))),Q.total)
    return Target(Q.hit,Q.terminal,Q.total,v,Q.matched_slots,Q.terminal_slots)

@dataclass(frozen=True)
class Stage:
    owner:object;revision:int;y:int;prob:F
    child:object;advance:bool;next_state:object;next_h:object

def _backend(C):
    # Actual optional Adaptive integer pointer wraps one same-law
    # active backend. Lazy import keeps general direct dependencies.
    from raw_substring_donor import Cursor
    if type(C)is Cursor:return C
    from raw_substring_suffix_array import Indexed
    if type(C)is Indexed:return C
    from raw_substring_pointer import NativeCursor,Adaptive
    if type(C)is NativeCursor:return C
    if type(C)is Adaptive:return _backend(C.C)
    raise ValueError("actual supported exact donor pointer backend")

class Dynamic:
    def __init__(self,C,H,*,owner_certified=False):
        if owner_certified is not True or type(H)is not Hazard:raise ValueError("actual common causal hazard controller")
        self.C=C;self.D=H;U=_backend(C);self.L=U.L;self.A=U.A;self.H=Arena(self.L);self.Q=Arena(self.L);self.state=H.initial;self.h=hazard(self.A,H,self.state);self.pending=None;self.revision=0;self.valid=False;self.done=False
        try:
            if U.depth or U.h!=self.h:raise ValueError("actual same initial common hazard")
            n=H.state_cells(self.state)
            if not nat(n):raise ValueError("actual finite hazard state geometry")
            self.H.add(n+cells(self.h));self.valid=True
        except BaseException:self.close();raise
    def check(self):
        if not self.valid or self.done:raise ValueError("actual live dynamic stopped donor")
    def _clear(self):self.pending=None;self.Q.close()
    def close(self):self.valid=False;self.C.close();self.H.close();self._clear()
    def prepare(self,y):
        self.check()
        if not nat(y)or y>STOP:raise ValueError("actual raw byte+STOP")
        if self.pending is not None and self.pending.y==y:return self.pending
        self._clear()
        try:
            P=self.C.prepare(y);step=y!=STOP and P.prob>0;s=h=None
            # This post-byte controller effect is staged privately
            # BEFORE old public commit, and cannot alter current P.
            if step:
                self.L.charge();s=self.D.advance(self.state,y);hash(s);h=hazard(self.A,self.D,s);n=self.D.state_cells(s)
                if not nat(n):raise ValueError("actual finite hazard state geometry")
                self.Q.add(n+cells(h))
            self.pending=Stage(self,self.revision,y,P.prob,P,step,s,h);return self.pending
        except BaseException:self._clear();raise
    def probability(self,y):return self.prepare(y).prob
    def law(self):
        self.check();self._clear();return self.C.law()
    def commit(self,y,P=None):
        self.check();P=self.prepare(y)if P is None else P
        if type(P)is not Stage or P is not self.pending or P.owner is not self or P.revision!=self.revision or P.y!=y:
            raise ValueError("actual same prepared common hazard prefix")
        try:
            z=self.C.commit(y,P.child)
            if z!=P.prob:raise ArithmeticError("actual same current donor law")
            if y==STOP:self.done=True;self._clear();self.H.close()
            else:
                if P.advance:
                    # Actual next hazard only after current observed
                    # pointer commit, no stale prepared child.
                    U=_backend(self.C);U.h=P.next_h
                    self.H.close();self.H=self.Q;self.Q=Arena(self.L);self.state=P.next_state;self.h=P.next_h
                else:self.Q.close()
                self.pending=None;self.revision+=1
            return z
        except BaseException:self.close();raise
    def receipt(self):return dict(revision=self.revision,hazard_state_cells=self.H.n,
             current_hazard=self.h,backend=self.C.receipt(),
             scope="same common h(raw prefix), not per-pointer transport")

def factory(H,base=Cursor):
    """Actual Reader.cursor_factory. Both chosen and fallback factories
    MUST wrap the SAME decoded H; fixed-h Cursor alone changes law."""
    if type(H)is not Hazard or not callable(base):raise ValueError("actual dynamic same-law factory")
    def make(S,P,h,*,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual decoded common hazard")
        h0=hazard(P.A,H,H.initial)
        if F(h)!=h0:raise ValueError("actual launch initial hazard binding")
        C=base(S,P,h0,owner_certified=True)
        try:return Dynamic(C,H,owner_certified=True)
        except BaseException:C.close();raise
    return make

