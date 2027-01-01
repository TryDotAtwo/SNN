"""Exact copy-on-write branches of the actual JPP1/JPK1 PPM-C reader.

One owner-certified immutable base cut. Keep owner probability, PPM
exclusion, observation order, semantic record cap, drop and uint32
overflow behavior unchanged. Only mutable row access is intercepted.
Branching an existing branch shares its touched rows; no base clone
or replay. Branch-local record counters and raw suffix are independent.
"""
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction as F
from recovered_ppm_reader import Reader as PairReader,STOP
from phase416_raw_gate_reader import KReader,advance
from joint_latent_parse import Refused

def key_cells(k):return 2+(len(k)+7)//8
def row_cells(C):return 2+len(C)

class Meter:
    """Named cells/work for auxiliary branch machinery, not base PPM,
    owner probability arithmetic, total heap or process RSS."""
    def __init__(self,L=None):
        self.L=L;self.live=0;self.peak=0;self.stats=Counter()
    def take(self,n):
        if self.L is not None:self.L.take(n)
        self.live+=n;self.peak=max(self.peak,self.live)
    def drop(self,n):
        if self.L is not None:self.L.release(n)
        self.live-=n
        if self.live<0:raise AssertionError("auxiliary branch charge")
    def work(self,n=1):
        if self.L is not None:self.L.charge(n)
        self.stats["aux_work"]+=n

class Row:
    def __init__(self,M,C,extra=0):
        self.M=M;self.n=row_cells(C)+extra;M.take(self.n);self.refs=1
        try:self.C=Counter(C)
        except BaseException:M.drop(self.n);raise
    def acquire(self):self.refs+=1
    def release(self):
        self.refs-=1
        if not self.refs:self.M.drop(self.n);self.C=None
        elif self.refs<0:raise AssertionError("actual shared row ownership")
    def reserve_record(self):
        self.M.take(1);self.n+=1

class Rows(Mapping):
    """Only actual owner's row reads are exposed. Mutable writes are
    allowed solely through the intercepted COW update method and
    owner's new-empty-context assignment. No other consumers."""
    def __init__(self,M,base):
        self.M=M;self.base=base;self.D={};self.extra=0;self.live=True;M.take(1);self.meta=1
    def check(self):
        if not self.live:raise ValueError("actual live branch rows")
    def __len__(self):self.check();return len(self.base)+self.extra
    def __iter__(self):
        self.check()
        yield from self.base
        for k in self.D:
            if k not in self.base:yield k
    def __contains__(self,k):
        self.check();return k in self.D or k in self.base
    def __getitem__(self,k):
        self.check()
        r=self.D.get(k)
        return self.base[k]if r is None else r.C
    def _publish(self,k,R,new_base=False):
        """Transfer one newly owned Row to branch map."""
        old=self.D.get(k);q=0 if old is not None else key_cells(k)
        try:
            if q:self.M.take(q)
        except BaseException:R.release();raise
        try:self.D[k]=R
        except BaseException:
            if q:self.M.drop(q)
            R.release();raise
        if old is not None:old.release()
        elif new_base:self.extra+=1
        self.meta+=q
    def __setitem__(self,k,C):
        # Actual PPM owner only assigns a new empty Counter in observe.
        self.check()
        if type(k)is not bytes or k in self or type(C)is not Counter or C:
            raise ValueError("only actual new empty PPM context")
        R=Row(self.M,C);self._publish(k,R,True)
        self.M.stats["new_contexts"]+=1
    def own(self,k,y):
        self.check();r=self.D.get(k);C=self.base[k]if r is None else r.C
        new=int(y not in C)
        if r is not None and r.refs==1:
            if new:r.reserve_record()
            return r.C
        self.M.work(1+len(C))
        R=Row(self.M,C,new);self._publish(k,R)
        self.M.stats["row_clones"]+=1;self.M.stats["cloned_records"]+=len(C)
        return R.C
    def fork(self):
        self.check();B=Rows(self.M,self.base)
        try:
            for k,r in self.D.items():
                self.M.work();q=key_cells(k);self.M.take(q)
                try:B.D[k]=r
                except BaseException:self.M.drop(q);raise
                r.acquire();B.meta+=q
            B.extra=self.extra;return B
        except BaseException:B.close();raise
    def close(self):
        if not self.live:return
        self.live=False
        for r in self.D.values():r.release()
        self.D.clear();self.M.drop(self.meta);self.meta=0;self.extra=0

def scalar(P):
    return P.fields,P.offset,P.last,P.used,P.dropped

def bind(P,Q):
    Q.M=P.M;Q.cp=P.cp;Q.fields,Q.offset,Q.last,Q.used,Q.dropped=scalar(P);Q.valid=True

class _Branch:
    def _lease(self):
        if not self.valid:raise ValueError("actual live PPM branch")
        self.pool.check()
    def probability(self,y):self._lease();return super().probability(y)
    def law(self):self._lease();return super().law()
    def snapshot(self):self._lease();return super().snapshot()
    def observe(self,y):
        self._lease()
        if self.subpools:raise ValueError("close frozen child pools before advancing branch")
        return super().observe(y)
    def advance_field(self,w):
        """Actual given field observations + STOP, only state update.
        Reuse owner exact observed-transition helper, not a different law."""
        self._lease()
        if self.subpools or type(w)is not bytes:raise ValueError("actual unfrozen raw field observation")
        try:advance(self,w)
        except BaseException:self.valid=False;raise
    def _update(self,k,y):
        # Exact no-mutation saturated-record branch: owner increments
        # local dropped and returns before touching any Counter.
        C=self.C[k]
        if y not in C and self.used>=self.M.cap//12:
            return super()._update(k,y)
        self.C.own(k,y)
        return super()._update(k,y)
    def fork(self):
        self._lease();return self.pool.fork(self)
    def freeze(self):
        """Repeated independent siblings from THIS exact pretarget cut.
        Borrow current overlay itself; no O(touched) per-sibling clone."""
        self._lease();return Pool(self,self.pool.meter.L,owner_certified=True)
    def close(self):
        if getattr(self,"closed",True):return
        self.closed=True;self.valid=False
        while self.subpools:next(iter(self.subpools)).close()
        self.C.close();self.pool.branches.discard(self)
    def receipt(self):
        self._lease()
        return dict(overlay_rows=len(self.C.D),new_contexts=self.C.extra,used=self.used,dropped=self.dropped,
                    fields=self.fields,offset=self.offset,raw_suffix_bytes=len(self.last))

class PairBranch(_Branch,PairReader):pass
class KBranch(_Branch,KReader):pass

class Pool:
    """Borrow one exact PPM reader cut. Owner MUST NOT mutate its base
    rows/model/clock while pool/branches live. No mutable row handles
    exposed to untrusted consumers and no parallel thread operations.
    Close pool before advancing actual live owner.
    """
    def __init__(self,base,L=None,*,owner_certified=False):
        if owner_certified is not True or type(base)not in(PairReader,KReader,PairBranch,KBranch)or not base.valid:
            raise ValueError("actual supported immutable PPM owner cut")
        self.base=base;self.C=base.C;self.M=base.M;self.cp=base.cp;self.cut=scalar(base)
        self.config=(self.M.d,self.M.cap,self.M.h)
        self.parent=base if type(base)in(PairBranch,KBranch)else None
        if self.parent is not None:self.parent._lease()
        self.meter=Meter(L);self.cls=KBranch if type(base)in(KReader,KBranch)else PairBranch
        self.branches=set();self.valid=True
        if self.parent is not None:self.parent.subpools.add(self)
    def check(self):
        P=self.base
        if self.parent is not None:self.parent._lease()
        if (not self.valid or not P.valid or P.C is not self.C or P.M is not self.M or P.cp!=self.cp
            or scalar(P)!=self.cut or (P.M.d,P.M.cap,P.M.h)!=self.config):
            raise ValueError("actual unchanged immutable PPM owner cut")
    def fork(self,from_branch=None):
        self.check()
        if from_branch is not None and(from_branch not in self.branches or not from_branch.valid):
            raise ValueError("actual same live branch cut")
        P=self.base if from_branch is None else from_branch
        R=Rows(self.meter,self.C)if from_branch is None else P.C.fork()
        Q=None
        try:
            Q=object.__new__(self.cls);bind(P,Q);Q.pool=self;Q.C=R;Q.closed=False;Q.subpools=set()
            self.branches.add(Q);self.meter.stats["branches"]+=1;return Q
        except BaseException:
            if Q is not None:self.branches.discard(Q)
            R.close();raise
    def word(self,w,from_branch=None):
        """Actual exact old stopped word probability from pool cut;
        no supplied target in branch initialization. Empty is STOP."""
        if type(w)is not bytes:raise ValueError("actual raw stopped word")
        Q=self.fork(from_branch)
        try:
            p=F(1)
            for y in w:p*=Q.observe(y)
            return p*Q.observe(STOP)
        finally:Q.close()
    def close(self):
        if not self.valid:return
        self.valid=False
        while self.branches:next(iter(self.branches)).close()
        if self.parent is not None:self.parent.subpools.discard(self)
        if self.meter.live:raise AssertionError("actual branch resource release")
    def receipt(self):
        return dict(self.meter.stats,live_branches=len(self.branches),named_live_cells=self.meter.live,
                    named_peak_cells=self.meter.peak,base_contexts=len(self.C),
                    scope="branch layout only; base pinned; owner PPM probability/write work separate")

