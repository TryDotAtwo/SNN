"""Source-only exact content-routed program schedule from actual LKS1.

The private structural packet is only acquisition/training execution.
The actual deployed LCP Reader independently extracts raw causal keys
and content Code. Every routed replacement has same public type effect,
so structural program IDs remain valid. Actual strongest old probability
ledger is separately bound by owner, explicit changed-old rebind.
"""
from hashlib import sha256
from raw_graph_language import STOP
from latent_stack_keyed import Model as Keyed
from latent_stack_content import Model,Public
from latent_stack_schedule import bind
import latent_stack_language as LSP
import latent_stack_effect_circuit as FX

def _structural(M,neutral_cp):
    """Actual structural prefix bank; cloned content-specific ops
    are not public structural scheduler definitions."""
    from latent_stack_keyed import Model as LK
    N=LK.read(neutral_cp);B=M.base.base
    k=len(N.ops)
    if len(B.ops)<k:raise ValueError("actual structural physical operation prefix")
    X=LSP.Model(B.old,B.bank,B.features,B.reset,B.segment_limit,B.types,B.initial,B.prior,B.heads,B.ops[:k],B.programs,B.rules,B.mode)
    return Keyed(X,M.base.policy)

def check(M,neutral_cp,packet,source_token,*,owner_certified=False,old_law_rebound=False,old_token=None):
    if not isinstance(M,Model):raise ValueError("actual portable content model")
    B=_structural(M,neutral_cp)
    return bind(B,neutral_cp,packet,source_token,owner_certified=owner_certified,old_law_rebound=old_law_rebound,old_token=old_token)

class Dispatch:
    def __init__(self,M,packet,L,*,record=False):
        self.actual=M;self.packet=packet;self.it=iter(packet.programs());self.events=0;self.fields=0;self.valid=True;self.P=Public(M,L);self.record=bool(record);self.last=()
        # If Code reads no prebyte Feature, no extraction at all.
        # Otherwise actual owner Clock computes complete bound Feature
        # vector as usual. Structural key recurrence still packet.
        used=set()
        for n in M.code.nodes:
            t=n.test
            if t.ref>=0:used.add(t.ref)
            if t.kind==6 and t.args[0]>=0:used.add(t.args[0])
        self.features=M.features if used else ()
    def __getattr__(self,n):return getattr(self.actual,n)
    def dispatch(self,T,V,y,L):
        if not self.valid or len(V)!=len(self.features):raise ValueError("actual source content schedule adapter")
        try:
            try:P,r=next(self.it)
            except StopIteration:raise ValueError("actual complete structural source extent")
            if y==STOP:self.fields+=1
            expected=bool(y==STOP and self.actual.reset and self.fields%self.actual.reset==0)
            if r!=expected or self.actual.shape(T,P)is None:raise ValueError("actual same structural source/reset")
            c=self.actual.code.value(V,y,L)+1;Q,C,U=self.P.plan(T,P,c,record=self.record)
            if self.actual.shape(T,Q)!=self.actual.shape(T,P):raise ArithmeticError("actual unchanged public content type transition")
            self.P.commit(C,r);self.last=U;self.events+=1;return Q
        except BaseException:self.valid=False;raise
    def complete(self):
        if not self.valid or self.events!=self.packet.events:raise ValueError("actual complete source content schedule")
        try:next(self.it);raise ValueError("extra source content event")
        except StopIteration:return True
    def close(self):
        self.valid=False;self.P.close()
        if hasattr(self.it,"close"):self.it.close()

class Engine(LSP.Engine):
    def __init__(self,M,A,neutral_cp,packet,source_token,*,owner_certified=False,old_law_rebound=False,old_token=None,record=False):
        check(M,neutral_cp,packet,source_token,owner_certified=owner_certified,old_law_rebound=old_law_rebound,old_token=old_token);self.proxy=Dispatch(M,packet,A.L,record=record)
        try:super().__init__(self.proxy,A)
        except BaseException:self.proxy.close();raise
    def complete(self):return self.proxy.complete()
    def close(self):
        try:super().close()
        finally:self.proxy.close()

class Trace(FX.Trace):
    def __init__(self,M,L,neutral_cp,packet,source_token,*,owner_certified=False,old_law_rebound=False,old_token=None):
        check(M,neutral_cp,packet,source_token,owner_certified=owner_certified,old_law_rebound=old_law_rebound,old_token=old_token);self.proxy=Dispatch(M,packet,L)
        try:super().__init__(self.proxy,L,source_token)
        except BaseException:self.proxy.close();raise
    def seal(self,expected_events):self.proxy.complete();return super().seal(expected_events)
    def close(self):
        try:super().close()
        finally:self.proxy.close()

def neutral_events(M,A,neutral_cp,packet,source_token,source,*,owner_certified=False,old_law_rebound=False,old_token=None):
    check(M,neutral_cp,packet,source_token,owner_certified=owner_certified,old_law_rebound=old_law_rebound,old_token=old_token);D=Dispatch(M,packet,A.L)
    try:yield from LSP.neutral_events(D,A,source);D.complete()
    finally:D.close()

