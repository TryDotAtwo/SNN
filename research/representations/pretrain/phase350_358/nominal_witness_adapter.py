"""Actual nominal_binding_kernel.Selector callback adapter.

Owner streams the same pure selector twice to normalize an emission or
effect. Keep ONLY its last completed factorized query; reuse projection
and hidden elimination, not unverified rendered word filtering. Output
types are the actual effect signature even when Pattern.types is None.
No model/data IO, no sampling, no graph mutation.
"""
from factorized_binding import Index
from rooted_pattern_contract import Pattern
from nominal_binding_kernel import Selector
from joint_latent_parse import Refused
from latent_rule_provenance import Arena

class Witnesses:
    def __init__(self,*,cache_cells=0,mode="auto",retain=True):
        if type(retain)is not bool:raise ValueError("actual witness retention policy")
        self.cap=cache_cells;self.mode=mode;self.retain=retain;self.I=self.Q=self.key=self.H=None
        self.active=False;self.closed=False;self.hits=self.builds=self.fallbacks=0
    def _drop(self):
        if self.Q is not None:self.Q.close();self.Q=None
        if self.I is not None:self.I.close();self.I=None
        self.key=None
        if self.H is not None:self.H.close();self.H=None
    def invalidate(self):
        if self.active:raise ValueError("actual active witness iterator")
        self._drop()
    def close(self):
        if self.active:raise ValueError("actual active witness iterator")
        self._drop();self.closed=True
    def __enter__(self):return self
    def __exit__(self,*e):self.close()
    def _same(self,S,P,W,args,types,L):
        if self.key is None:return False
        s,p,g,a,t,l=self.key
        return p is P and g is W.graph and l is L and s==S and a==args and t==types
    def _build(self,S,P,W,args,types,L):
        self._drop()
        try:
            if self.retain:
                # A cached plan keeps the actual Graph alive even if the
                # owner frontier has since retired it. Conservative pin
                # price; caller may disable retention to avoid double pin.
                self.H=Arena(L);self.H.add(W.graph.cells+len(args)+len(types)+4)
            self.I=Index(W.graph,L,cache_cells=self.cap,owner_certified=True)
            Q=P.patterns[S.pattern];T=list(Q.types);roots=tuple(r.index for r in S.outputs if r.kind)
            for r,t in zip(S.outputs,types):
                if r.kind:
                    if T[r.index] is not None and T[r.index]!=t:raise ValueError("actual typed selector output")
                    T[r.index]=t
            B=tuple((v,args[j])for v,j in S.bindings)
            self.Q=self.I.plan(Pattern(tuple(T),Q.edges,Q.roots),B,roots,distinct=not S.multiplicity,
                               mode=self.mode,consumer="enumerate")
            self.key=S,P,W.graph,args,types,L;self.builds+=1
        except BaseException:self._drop();raise
    def __call__(self,S,P,W,args,types,L):
        if self.closed or not isinstance(S,Selector):raise ValueError("actual nominal witness callback")
        args=tuple(args);types=tuple(types)
        # Owner contract checks unavailable relevant arguments before the
        # callback; keep the same explicit empty behavior for direct use.
        if any(args[j] is None for v,j in S.bindings)or any(not r.kind and args[r.index]is None for r in S.outputs):
            return
        if S.pattern is None:
            yield tuple(args[r.index]for r in S.outputs),1;return
        if self.active:
            # A nested independent request must not close an active plan.
            yield from S.witnesses(P,W,args,types,L);return
        count=0;complete=False;self.active=True
        try:
            try:
                if not self._same(S,P,W,args,types,L):self._build(S,P,W,args,types,L)
                else:self.hits+=1
                it=self.Q.rows()
                try:
                    for X,w in it:
                        j=iter(X);out=tuple(next(j)if r.kind else args[r.index]for r in S.outputs)
                        count+=1;yield out,w
                finally:it.close()
                complete=True
            except Refused:
                self._drop()
                if count:raise # don't replay a published prefix of a witness set
                self.fallbacks+=1;yield from S.witnesses(P,W,args,types,L);complete=True
        finally:
            self.active=False
            if not complete or not self.retain:self._drop()
    def receipt(self):
        return {"builds":self.builds,"same_selector_reuses":self.hits,"direct_fallback":self.fallbacks,
                "current":None if self.Q is None else self.Q.receipt()}

