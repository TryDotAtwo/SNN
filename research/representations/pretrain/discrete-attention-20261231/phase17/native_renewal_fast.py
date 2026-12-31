"""Semantics-preserving residual merge and exact greedy candidate restriction.
The reference logarithmic Model remains fallback.
"""
import math
from native_renewal_deploy import Model,lse
class Fast(Model):
    def __init__(self,w):
        super().__init__(w);self.argmax_cache={}
    def observe(self,y):
        z=super().observe(y)
        groups={}
        for w,s,S in self.open:groups.setdefault((s,S),[]).append(w)
        self.open=[(lse(ws),s,S) for (s,S),ws in groups.items()]
        return z
    def greedy(self):
        # deepest existing context identifies all base ancestor rows.
        k=self.k;h=self.h
        while k and (k,h&((1<<(8*k))-1)) not in self.B:k-=1
        K=(k,h&((1<<(8*k))-1))
        if K not in self.argmax_cache:
            self.argmax_cache[K]=max(range(256),key=lambda y:(self.base(y),-y))
        C={self.argmax_cache[K]}
        b,O=self.next()
        for w,s,S in O:
            if w==-math.inf:continue
            if s:C.add(s[0])
            elif S:C.update(S)
        # Common positive base coefficient outside C, all increments nonnegative.
        return max(C,key=lambda y:(self.logp(y),-y))
