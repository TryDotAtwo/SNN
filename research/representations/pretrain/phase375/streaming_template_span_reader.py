"""Portable same-law STM1/STT1 streaming reader.

Shared actual RSG old observer, actual finite field snapshot and atom
MassIndex borrowed once. Exact projective old/finite mixture posterior
at each completed-span prefix, old observer commits exactly once.
Immutable derived field/cursors never survive actual old STOP update.
Pure forward admission/refusal can select audited backward DFA
contraction on the SAME current prefix; no old state replay.
No source data/run or changed checkpoint.
"""
from fractions import Fraction as F
from collections import Counter
from causal_native_package import Reader as Code,finish
from causal_completed_span import STOP
from shared_template_span_reader import Model,Reader as Owner
from global_ppm_suffix import Model as Old,Reader as OldReader
from jmr_online import Refused,sym,categorical,qbytes
from streaming_template_frontier import Field,LeaseBudget,Hold,RowPacket
from delimiter_template_transfer import Expert as Backward,Prefix as BackwardPrefix

class CutClock:
    """Exact observation quotient of Provider for STM only. The
    finite span predictor needs first-cut/phase, not canonical
    template identity or arguments. Those are still computed by
    actual old whole-field adaptation and outer donor owner.
    No duplicate parse or separately retained span bytes."""
    def __init__(self,G,fields):
        self.G=G;self.fields=fields;self.buf=bytearray()
        self.D=tuple(tuple((j+1,G.tok.words[k])for j,k in enumerate(A))for A in (G.source_delims,G.query_delims))
        if any(not w for D in self.D for _,w in D):raise ValueError("actual nonempty delimiter")
    @property
    def phase(self):return self.fields&1
    def push(self,y):
        if y==STOP:self.fields+=1;self.buf.clear();return True
        self.buf.append(y)
        if any(self.buf.endswith(w)for _,w in self.D[self.phase]):
            self.buf.clear();return False
        return None

class Reader(Owner):
    def __init__(self,M,L,old=None,*,route="auto"):
        if not isinstance(M,Model)or route not in("auto","stream","backward"):
            raise ValueError("actual decoded STM1 execution route")
        self.M=M;self.L=L;self.old=old if old is not None else OldReader(Old.read(M.old),L);self.valid=True
        self.P=CutClock(self.old.B.R.M.G,self.old.B.R.fields)
        if self.old.offset or self.old.M.wire()!=M.old:
            raise ValueError("actual complete old field continuation")
        self.outer=self.old.external+len(M.wire())-len(M.old)
        self.route=route;self.E=self.F=self.V=self.Budget=None;self.path=None
        self.stats=Counter();self.last_field=None;self.a=F(1);self.b=self.z=F(0)
        try:self.field();self.start()
        except BaseException:self.valid=False;self._drop();raise
    @property
    def par(self):
        # No duplicate retained ordered raw span history. Owner
        # provider already holds precisely the actual pre-cut bytes.
        return tuple(self.P.buf)
    def _drop(self):
        if self.V is not None:self.V.close();self.V=None
        E=self.E;self.E=self.F=None
        if E is not None:
            try:
                if self.path=="stream":
                    self.last_field=E.receipt();self.stats.update({k:v for k,v in E.stats.items()if k!="peak_ready"})
                    self.stats["peak_ready"]=max(self.stats["peak_ready"],E.stats["peak_ready"])
            except MemoryError:pass
            finally:E.close()
        if self.Budget is not None:
            if self.Budget.named:raise ArithmeticError("actual abandoned finite field ownership")
            self.Budget=None
        self.path=None
    def prepare(self):
        if not self.valid:raise ValueError("actual streaming STM fail-stop")
        b=0 if self.Budget is None else self.Budget.named
        # Retained provider byte buffer and exact posterior rational
        # limbs; old reader accounts its own role/PPM state once.
        self.old.external=self.outer+b+len(self.P.buf)+sum(qbytes(q)for q in(self.a,self.b,self.z))
        self.old._check()
        if self.Budget is not None:self.Budget.bind()
    def _setup(self,stream):
        self.Budget=LeaseBudget(self.L);self.prepare();B=self.Budget
        R=self.old.B.R;p=self.P.phase;D=self.P.D[p]
        if R.phase!=p or R.fields!=self.P.fields:
            raise ValueError("actual shared old field chronology")
        if stream:
            self.E=Field(R,p,D,B);self.path="stream";self.F=self.E
        else:
            # Same actual borrowed immutable field role laws; generic
            # direct transfer uses original raw T/K scale, which cancels.
            # No duplicate donor reconstruction, no raw render product.
            self.E=Backward(R.M,p,D,B.work,budget=B,project=False,_laws=R.F.A.A)
            self.path="backward";self.F=BackwardPrefix(self.E,guard=self.L.q)
        self.stats[self.path+"_fields"]+=1;self.prepare()
    def field(self):
        self._drop()
        if self.route=="backward":self._setup(False);return
        try:self._setup(True)
        except Refused:
            if self.route=="stream":raise
            self.stats["forward_setup_refused"]+=1;self._drop();self._setup(False)
    def _fallback(self):
        if self.route=="stream"or self.path!="stream":raise Refused("actual forward finite prefix offer refused")
        active=bool(self.E.normal);self._drop();self.stats["forward_prefix_refused"]+=1;self._setup(False)
        if bool(self.E.normal)!=active:raise ArithmeticError("actual same finite span support under fallback")
        # a,b,z are already exact projective posterior/current normalized
        # finite prefix mass. Old observer and public bytes unchanged.
    def start(self):
        if self.P.buf:raise ValueError("actual completed prior span boundary")
        if self.V is not None:self.V.close();self.V=None
        if self.path=="stream"and self.E.normal:
            try:self.V=self.E.start()
            except Refused:self._fallback()
        self.a=self.L.q(1-self.M.rate if self.E.normal else F(1))
        self.b=self.L.q(self.M.rate if self.E.normal else F(0));self.z=F(1)if self.E.normal else F(0);self.prepare()
    def _conditional(self,z):
        if not self.b:return F(0)
        return self.L.div(z,self.z)
    def _mix(self,p,g):
        L=self.L
        return p if not self.b else L.add(L.mul(self.a,p),L.mul(self.b,g))
    def _backward_mass(self,y):
        H=Hold(self.Budget)
        try:
            H.take(8+2*(len(self.P.buf)+1))
            return self.F.mass(tuple(self.P.buf)+(y,))
        finally:H.close()
    def _child(self,y):
        """Exact normalized child cylinder, for one symbol read only."""
        if not self.b:return F(0)
        if self.path=="stream":
            R=None
            try:
                R=self.E.next(self.V,y);return self.L.div(R.D.get(y,F(0)),self.E.normal)
            except Refused:
                if R is not None:R.close();R=None
                self._fallback()
            finally:
                if R is not None:R.close()
        return self._backward_mass(y)
    def _stage(self,y):
        """Complete next finite state before touching the single old
        observer. Staging fallback is pure and keeps public prefix."""
        if not self.b:return F(0),None
        if self.path=="stream":
            U=None
            try:
                U=self.E.advance(self.V,y);z=self.L.div(U.mass,self.E.normal);return z,U
            except Refused:
                if U is not None:U.close();U=None
                self._fallback()
            except BaseException:
                if U is not None:U.close()
                raise
        return self._backward_mass(y),None
    def probability(self,y):
        sym(y);self.prepare();z=self._child(y);g=self._conditional(z)
        self.prepare();p=self.old.probability(y);q=self._mix(p,g);self.prepare();return q
    def law(self):
        self.prepare()
        if not self.b:return self.old.law()
        R=None
        try:
            if self.path=="stream":
                try:R=self.E.next(self.V)
                except Refused:self._fallback()
            if self.path=="backward":
                R=RowPacket(self.Budget)
                for y in range(257):R.add(y,self._backward_mass(y))
                den=self.z
            else:den=self.V.mass
            if not den:raise ArithmeticError("actual positive current conditional finite prefix")
            self.prepare();P=self.old.law();H=Hold(self.Budget)
            try:
                H.take(sum(16+qbytes(p)for p in P));Q=[]
                for y,p in enumerate(P):
                    g=self.L.div(R.D.get(y,F(0)),den);q=self._mix(p,g)
                    H.take(16+qbytes(q));Q.append(q)
                self.Budget.work(len(Q))
                if len(Q)!=257 or min(Q)<=0 or sum(Q)!=1:raise ArithmeticError("actual complete normalized streaming STM law")
                return tuple(Q)
            finally:H.close()
        finally:
            if R is not None:R.close()
            self.prepare()
    def observe(self,y):
        sym(y);self.prepare();U=None
        try:
            z,U=self._stage(y);g=self._conditional(z)
            # Candidate state complete. No semantic operation can be
            # retried after old/public mutation begins.
            if self.V is not None:self.V.close();self.V=None
            if U is not None:
                if U.mass and y!=STOP:self.V=U;U=None
                else:U.close();U=None
            # The old RoleReader mutates actual atom maps on STOP.
            # Release every borrowed derived field BEFORE that commit.
            if y==STOP:self._drop()
            self.prepare()
            self.L.check(1+(0 if y==STOP else sum(len(w)for _,w in self.P.D[self.P.phase])),
                         2*(len(self.P.buf)+1),"actual causal first-cut clock scratch")
            p=self.old.observe(y);q=self._mix(p,g)
            if self.b and z:
                self.a=self.L.div(self.L.mul(self.a,p),q);self.b=self.L.q(1-self.a);self.z=z
            else:self.a=F(1);self.b=self.z=F(0)
            E=self.P.push(y)
            if E is not None:
                if E:self.field()
                self.start()
            else:self.prepare()
            return q
        except BaseException:
            if U is not None:U.close()
            self.valid=False
            # Owner old observation may already have committed; fail-stop
            # rather than replay or silently switch probabilities.
            raise
    def greedy(self):
        Q=self.law();return max(range(257),key=lambda y:(Q[y],-y))
    def sample(self,entropy):return categorical(enumerate(self.law()),self.L,entropy)
    def generate(self,horizon,entropy):
        if type(horizon)is not int or horizon<0:raise ValueError("actual generation horizon")
        out=bytearray()
        for _ in range(horizon):
            y=self.sample(entropy);self.observe(y)
            if y==STOP:return bytes(out),True
            out.append(y)
        return bytes(out),False
    def snapshot(self):
        self.prepare()
        if self.P.buf or self.old.offset:raise ValueError("actual complete STM field STOP boundary")
        return self.M.trained(self.old.snapshot())
    @classmethod
    def restore(cls,w,L,*,route="auto"):
        R=Code(w)
        if R.raw(4)!=b"STT1":raise ValueError("actual STT1")
        o=R.blob();rate=F(R.uint(),R.uint());old=OldReader.restore(o,L);M=Model(old.M.wire(),rate);finish(R,M.trained(o))
        return cls(M,L,old,route=route)
    def close(self):
        self.valid=False;self._drop()
        # Own actual old reader in precisely the same CP hierarchy.
        self.old.close()
    def receipt(self):
        return dict(valid=self.valid,route=self.path,fields=self.P.fields,
                    derived_named=0 if self.Budget is None else self.Budget.named,
                    ready=0 if self.V is None else len(self.V.R.D),
                    current_field=None if self.path!="stream"else self.E.receipt(),
                    previous_field=self.last_field,**dict(self.stats))

