"""Actual private source schedule adapter for LKP1 latent learning.

One accepted neutral structure and owner-certified selected LKS1 packet
bind actual raw source event order. Typed public operation IDs are fixed
under numerical row/axis edits preserving the public type signatures.
No feature replay in source learners. Inference/selected CP verification
still uses actual causal Keyed Reader/Engine, never source packet.
"""
from hashlib import sha256
from raw_graph_language import STOP
from latent_stack_keyed import Model
from latent_key_partition import Packet
import latent_stack_language as LSP
import latent_stack_old as OLD
import latent_stack_effect_circuit as FX

def bind(M,neutral_cp,packet,source_token,*,owner_certified=False,old_law_rebound=False,old_token=None):
    if owner_certified is not True or not isinstance(M,Model)or not isinstance(packet,Packet)or packet.source!=source_token or packet.neutral!=sha256(neutral_cp).digest():raise ValueError("actual same source/neutral private schedule receipt")
    N=Model.read(neutral_cp);A=N.base;B=M.base
    def ops(X):return tuple((o.mode,o.inputs,o.output)for o in X.ops)
    # Generated unit single-route skeleton only; arbitrary new public
    # operation dispatch or route/metadata changes need actual replay.
    from latent_stack_keyed import neutral_model
    if len(N.policy.routes)!=1 or N.wire()!=neutral_model(A.old,A.bank,A.features,N.policy.routes[0],reset=A.reset,segment_limit=A.segment_limit).wire():
        raise ValueError("actual generated unit key structure")
    if A.old!=B.old and (old_law_rebound is not True or old_token!=sha256(B.old).digest()or OLD.jml(A.old)!=OLD.jml(B.old)):
        raise ValueError("actual changed old law needs explicit same-JML new target ledger receipt")
    if (A.G.wire()!=B.G.wire()or A.bank.wire()!=B.bank.wire()or A.features!=B.features or A.reset!=B.reset or A.segment_limit!=B.segment_limit or len(A.types)!=len(B.types)or A.initial!=B.initial or ops(A)!=ops(B)or A.programs!=B.programs or A.rules!=B.rules or N.policy!=M.policy):
        raise ValueError("actual unchanged public operation/type signature and key law; replay required")
    return N

class Dispatch:
    """Per-instance immutable source schedule. Empty feature bank for
    owner Clock execution only; actual structural() remains complete
    decoded public provider law for candidate compatibility."""
    def __init__(self,M,P):
        self.actual=M;self.packet=P;self.it=iter(P.programs());self.events=0;self.fields=0;self.features=();self.valid=True
    def __getattr__(self,n):return getattr(self.actual,n)
    def dispatch(self,T,V,y,L):
        if not self.valid or V:raise ValueError("actual source schedule adapter")
        try:
            try:P,r=next(self.it)
            except StopIteration:raise ValueError("actual source schedule exhausted")
            if y==STOP:self.fields+=1
            expected=bool(y==STOP and self.actual.reset and self.fields%self.actual.reset==0)
            if r!=expected or self.actual.shape(T,P)is None:raise ValueError("actual same source reset and typed operation chronology")
            self.events+=1;L.charge(1+len(P));return P
        except BaseException:self.valid=False;raise
    def complete(self):
        if not self.valid or self.events!=self.packet.events:raise ValueError("actual complete same-source event extent")
        try:next(self.it);raise ValueError("extra source schedule event")
        except StopIteration:return True
    def close(self):
        self.valid=False
        if hasattr(self.it,"close"):self.it.close()

class Engine(LSP.Engine):
    """Same exact full/detached/hard chain, source only; actual private
    operation packet replaces redundant public feature computation."""
    def __init__(self,M,A,neutral_cp,packet,source_token,*,owner_certified=False,old_law_rebound=False,old_token=None):
        bind(M,neutral_cp,packet,source_token,owner_certified=owner_certified,old_law_rebound=old_law_rebound,old_token=old_token);self.proxy=Dispatch(M,packet)
        try:super().__init__(self.proxy,A)
        except BaseException:self.proxy.close();raise
    def complete(self):return self.proxy.complete()
    def close(self):
        try:super().close()
        finally:self.proxy.close()

class Trace(FX.Trace):
    """Same exact positive matrix effect DAG; source packet only avoids
    re-extracting the actual causal key/features at each numerical edit."""
    def __init__(self,M,L,neutral_cp,packet,source_token,*,owner_certified=False,old_law_rebound=False,old_token=None):
        bind(M,neutral_cp,packet,source_token,owner_certified=owner_certified,old_law_rebound=old_law_rebound,old_token=old_token);self.proxy=Dispatch(M,packet)
        try:super().__init__(self.proxy,L,source_token)
        except BaseException:self.proxy.close();raise
    def seal(self,expected_events):
        self.proxy.complete();return super().seal(expected_events)
    def close(self):
        try:super().close()
        finally:self.proxy.close()

def neutral_events(M,A,neutral_cp,packet,source_token,source,*,owner_certified=False,old_law_rebound=False,old_token=None):
    """Source all-use weighted neutral marginals on same actual public
    operation schedule, direct training adapter. Caller must consume the
    whole iterator before claiming complete source posterior."""
    bind(M,neutral_cp,packet,source_token,owner_certified=owner_certified,old_law_rebound=old_law_rebound,old_token=old_token);D=Dispatch(M,packet)
    try:
        yield from LSP.neutral_events(D,A,source)
        D.complete()
    finally:D.close()

