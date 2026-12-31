"""CMG1 native exact factor stream. Reference fallback on checked native failure."""
from fractions import Fraction as F
from math import lcm
import ctypes as C
import json, pathlib
from causal_macro_deploy import Decoder

def _integer(s):
    # Avoid the interpreter's decimal digit limit without changing process policy.
    a=0
    for i in range(0,len(s),9):
        z=s[i:i+9];a=a*10**len(z)+int(z)
    return a

class NativeDecoder:
    def __init__(self,cp,*,state_cap=None,fallback=True,fallback_cap=None,library=None):
        self.cp=bytes(cp);self.state_cap=state_cap;self.fallback=fallback;self.fallback_cap=fallback_cap
        self.raw=bytearray();self.ref=None;self.handle=None;self.failures=0
        if state_cap is not None and (not isinstance(state_cap,int) or state_cap<=0):raise ValueError("positive native state cap")
        self.lib=None
        try:
            self.lib=C.CDLL(str(library or pathlib.Path(__file__).with_name("cmg_factor_kernel.so")))
            abi={
              "cmg_new":([C.c_void_p,C.c_size_t,C.c_size_t],C.c_void_p),
              "cmg_free":([C.c_void_p],None),
              "cmg_stringfree":([C.c_void_p],None),
              "cmg_reset":([C.c_void_p],C.c_int),
              "cmg_prob":([C.c_void_p,C.c_uint32],C.c_void_p),
              "cmg_vec":([C.c_void_p],C.c_void_p),
              "cmg_greedy":([C.c_void_p],C.c_int),
              "cmg_consume":([C.c_void_p,C.c_uint32],C.c_int),
              "cmg_stats":([C.c_void_p],C.c_void_p)}
            for name,(args,ret) in abi.items():
                fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=ret
            self.handle=self.lib.cmg_new(C.c_char_p(self.cp),len(self.cp),state_cap or 0)
        except (OSError,AttributeError):
            if not fallback:raise
        if not self.handle:self._switch()
    def _release(self):
        if getattr(self,'handle',None):self.lib.cmg_free(self.handle);self.handle=None
    def close(self):self._release();self.ref=None
    def __del__(self):self._release()
    def _switch(self):
        self._release()
        if not self.fallback:raise RuntimeError("native exact kernel refused")
        self.failures+=1
        R=Decoder(self.cp,state_cap=self.fallback_cap)
        for x in self.raw:R.observe(x)
        self.ref=R
    def _byte(self,y):
        if not isinstance(y,int) or not 0<=y<256:raise ValueError("byte")
    def _str(self,fn,*args):
        p=fn(self.handle,*args)
        if not p:return None
        try:return C.string_at(p).decode("ascii")
        finally:self.lib.cmg_stringfree(p)
    def prob(self,y):
        self._byte(y)
        if self.handle:
            s=self._str(self.lib.cmg_prob,y)
            if s is not None:
                a,b=map(_integer,s.split());return F(a,b)
            self._switch()
        return self.ref.prob(y)
    def vec(self):
        if self.handle:
            s=self._str(self.lib.cmg_vec)
            if s is not None:
                d,*ns=map(_integer,s.split())
                if len(ns)!=256 or sum(ns)!=d:raise RuntimeError("native vector ABI")
                return tuple(F(n,d)for n in ns)
            self._switch()
        return self.ref.vec()
    def greedy(self):
        if self.handle:
            y=self.lib.cmg_greedy(self.handle)
            if 0<=y<256:return y
            self._switch()
        return self.ref.greedy()
    def consume(self,y):
        self._byte(y)
        if self.handle:
            if self.lib.cmg_consume(self.handle,y):
                self.raw.append(y);return
            self._switch()
        self.ref.observe(y);self.raw.append(y)
    def observe(self,y):
        p=self.prob(y);self.consume(y);return p
    def prefill(self,raw):
        for y in raw:self.consume(y)
    def step(self):
        y=self.greedy();self.consume(y);return y
    def sample(self,rng):
        v=self.vec();D=lcm(*(x.denominator for x in v));a=rng.randrange(D)
        for y,p in enumerate(v):
            a-=p.numerator*(D//p.denominator)
            if a<0:self.consume(y);return y
        raise AssertionError("mass")
    def reset(self):
        # Native failure during reset cannot expose a partial old state.
        if self.handle and not self.lib.cmg_reset(self.handle):
            self._release()
            if not self.fallback:raise RuntimeError("native reset refusal")
            self.raw.clear();self._switch()
        elif self.ref:self.ref.reset()
        self.raw.clear()
    def stats(self):
        out={"native":bool(self.handle),"fallbacks":self.failures,"wrapper_history_bytes":len(self.raw)}
        if self.handle:
            s=self._str(self.lib.cmg_stats)
            if s is not None:out.update(json.loads(s))
        elif self.ref:out.update({"reference":dict(self.ref.log),"ppm_used":self.ref.base.used,"ppm_dropped":self.ref.base.dropped})
        return out
