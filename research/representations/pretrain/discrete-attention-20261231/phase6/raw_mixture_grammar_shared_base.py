"""One shared byte-level base for a mixture of causal record programs.

Construct Shared(components); on raw x call observe(x, base_logp_x), then advance
the base on the same x ONCE. It is permissible for the external base itself to
carry arbitrary causal state. A base-free decision from a certificate does not
make subsequent decoder-state propagation or observed base scores free.
"""
import math
from record_fold import read
from record_fold_deploy import ladd
from raw_mixture_grammar import unpackprogram
def lsum(a):
    x=-math.inf
    for v in a:x=ladd(x,v)
    return x
class Cursor:
    def __init__(self,wire):
        self.schema=unpackprogram(wire) if wire else None;self.mem={};self.row=bytearray();self.clear()
    def clear(self):
        self.target=None;self.off=0;self.lc=-math.inf;self.lb=0.
    def masses(self):
        return self.lb,(None if self.target is None else self.target[self.off]),self.lc
    def score(self,x,lp):
        return ladd(self.lb+lp,self.lc) if self.target is not None and self.target[self.off]==x else self.lb+lp
    def advance(self,x,lp,p):
        if self.target is not None and self.target[self.off]==x:
            self.lc-=p;self.lb+=lp-p;self.off+=1
            if self.off==len(self.target):self.clear()
        else:self.clear()
        if self.schema:
            s,g,pol=self.schema;o,i,a,ki,v,f=s
            if x!=o:self.row.append(x);return
            row=tuple(z for z in bytes(self.row).split(bytes([i])) if z);self.row.clear()
            key=tuple(row[j] for j in ki) if len(row)==a else None
            def put():
                if key is not None:
                    if pol&2:self.mem.setdefault(key,row[v])
                    else:self.mem[key]=row[v]
            if not pol&1:put()
            y,_=read(self.mem,row,f,len(ki))
            if pol&1:put()
            rate=g[int(key is not None)]
            if rate and y is not None:
                self.target=y+bytes([o]);self.off=0;self.lc=math.log(rate/4);self.lb=math.log1p(-rate/4)
            else:self.clear()
class Summary:
    def __init__(self,lb,added):self.lb,self.added=lb,added
    def logp(self,x,base_logp_x):
        return ladd(self.lb+base_logp_x,self.added.get(x,-math.inf))
    def vec(self,base_vector):
        b=math.exp(self.lb);u={x:math.exp(v) for x,v in self.added.items()}
        return [b*p+u.get(x,0.) for x,p in enumerate(base_vector)]
    def guaranteed(self):
        # A sufficient algebraic certificate for any unrestricted proper base; binary64
        # only in this implementation. For strict ties fall back, use outward intervals
        # if decisions near equality must be formally guaranteed.
        if not self.added:return None
        a,v=max(self.added.items(),key=lambda z:(z[1],-z[0]))
        other=max((w for x,w in self.added.items() if x!=a),default=-math.inf)
        return a if v>ladd(self.lb,other) else None
    def greedy(self,base_mode,base_logp):
        # base_mode() must be the smallest-ID argmax under the common base.
        a=self.guaranteed()
        if a is not None:return a
        ids=set(self.added);ids.add(base_mode())
        return max(ids,key=lambda x:(self.logp(x,base_logp(x)),-x))
class Shared:
    def __init__(self,components):
        d=sum(k for k,_ in components)
        if not d or any(k<=0 for k,w in components):raise ValueError('positive prior')
        self.logw=[math.log(k/d) for k,_ in components];self.experts=[Cursor(w) for k,w in components]
    def summary(self):
        base=[];atoms={}
        for w,e in zip(self.logw,self.experts):
            lb,x,lc=e.masses();base.append(w+lb)
            if x is not None:atoms[x]=ladd(atoms.get(x,-math.inf),w+lc)
        return Summary(lsum(base),atoms)
    def observe(self,x,base_logp_x):
        lp=base_logp_x
        if not math.isfinite(lp) or lp>0:raise ValueError('a strictly positive causal base probability is required')
        a=[e.score(x,lp) for e in self.experts];joint=[w+p for w,p in zip(self.logw,a)];z=lsum(joint)
        for e,p in zip(self.experts,a):e.advance(x,lp,p)
        self.logw=[w-z for w in joint]
        return z
