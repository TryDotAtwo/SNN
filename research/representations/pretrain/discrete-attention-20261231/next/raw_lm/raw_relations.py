"""Exact open raw-span relation memory for discrete causal pretraining. Python >=3.9.
Public semantics: one document pool with immutable bytes appended causally, structural
hypotheses share its content IDs and its functional dictionary roots. IDs are opaque.
JSON program instructions: h i = ith most recently closed span, t i = native fixed tag,
g relation_expr source_expr = latest write's destination; None means absent. Writes
are [source_expr,relation_expr,destination_expr] evaluated simultaneously on old root
and just-closed history, then applied in list order (later wins). Missing operands skip.
A guarded copy compares *already consumed* bytes; all other observations use base.
"""
class Content:
    def __init__(self):
        self.raw=bytearray(); self.at={}; self.half={}; self.keys={(0,):0}; self.reps=[(0,0)]
    def push(self,b):
        if type(b)!=int or not 0<=b<256: raise ValueError("expected raw byte")
        self.raw.append(b)
    def _id(self,j,i):
        if not j: return self.raw[i]
        key=(j,i)
        if key not in self.at:
            h=1<<(j-1); pair=(j,self._id(j-1,i),self._id(j-1,i+h))
            val=self.half.setdefault(pair,len(self.half)); self.at[key]=val
        return self.at[key]
    def key(self,lo,hi):
        if not 0<=lo<=hi<=len(self.raw): raise ValueError("noncausal span or invalid bounds")
        n=hi-lo
        if n==0: return 0
        j=n.bit_length()-1; h=1<<j; k=(n,self._id(j,lo),self._id(j,hi-h))
        z=self.keys.get(k)
        if z is None:
            z=len(self.reps); self.keys[k]=z; self.reps.append((lo,hi))
        elif hi<self.reps[z][1]: self.reps[z]=(lo,hi)  # equal content, earlier observed witness
        return z
    def continuation(self,key,lo,hi):
        if key is None or key<0: return None
        a,b=self.reps[key]; n=hi-lo
        if not 0<=lo<=hi<=len(self.raw): raise ValueError("invalid prefix")
        return self.raw[a+n] if n<b-a and self.key(a,a+n)==self.key(lo,hi) else None

class Banks:
    """Hash-consed, canonical compressed binary tries. No probabilistic fingerprints.
    All node IDs belong to this arena and are valid while the arena is retained."""
    def __init__(self):
        self.pos={};self.node=[None];self.rep=[None];self.unique={}
    def _node(self,entry,rep):
        v=self.unique.get(entry)
        if v is None:
            v=len(self.node);self.node.append(entry);self.rep.append(rep);self.unique[entry]=v
        return v
    def _leaf(self,k,v):return self._node((-1,k,v),k)
    def _fork(self,bit,l,r):
        if not l:return r
        if not r:return l
        return self._node((bit,l,r),self.rep[l])
    def get(self,root,rel,src):
        k=self.pos.get((rel,src))
        if k is None:return None
        n=root
        while n:
            b,u,v=self.node[n]
            if b<0:return v if u==k else None
            n=v if (k>>b)&1 else u
        return None
    def edit(self,root,rel,src,val):
        k=self.pos.get((rel,src))
        if k is None:
            if val is None:return root
            k=len(self.pos);self.pos[(rel,src)]=k
        def go(n):
            if not n:return 0 if val is None else self._leaf(k,val)
            bit,l,r=self.node[n]; split=(k^self.rep[n]).bit_length()-1
            if split>bit:
                if val is None:return n
                t=self._leaf(k,val)
                return self._fork(split,n,t) if ((k>>split)&1) else self._fork(split,t,n)
            if bit<0:return 0 if val is None else self._leaf(k,val)
            return self._fork(bit,l,go(r)) if ((k>>bit)&1) else self._fork(bit,go(l),r)
        return go(root)

class RawRelations:
    """Deterministic state, latent-compatible emissions. No trained parser is presumed.
    Each explicit byte in delimiters closes the current nonempty span; learn this row
    jointly if using this boundary proposal, or call apply on spans from other parsers."""
    def __init__(self,config,content=None,banks=None):
        self.C=content if content is not None else Content()
        self.B=banks if banks is not None else Banks()
        self.cfg=config;self.delims=frozenset(config["delimiters"]);self.writes=config["writes"];self.read=config["read"]
        def need(e):
            op=e[0]
            if op in ("h","t"):
                if type(e[1])!=int or e[1]<0: raise ValueError("invalid index/tag")
                return e[1]+1 if op=="h" else 0
            if op!="g" or len(e)!=3: raise ValueError("invalid expression")
            return max(need(e[1]),need(e[2]))
        self.width=max([need(self.read)]+[need(e) for w in self.writes for e in w])
        if any(type(b)!=int or not 0<=b<256 for b in self.delims):raise ValueError("invalid delimiter")
        
    def initial(self):return (0,(),0,0)
    def _eval(self,e,h,r):
        op=e[0]
        if op=="h":return h[e[1]] if e[1]<len(h) else None
        if op=="t":return -1-e[1]
        rel=self._eval(e[1],h,r);src=self._eval(e[2],h,r)
        return None if rel is None or src is None else self.B.get(r,rel,src)
    def apply(self,r,h,new_value):
        h=((new_value,)+h)[:self.width];old=r
        for src_e,rel_e,v_e in self.writes:
            src=self._eval(src_e,h,old);rel=self._eval(rel_e,h,old);v=self._eval(v_e,h,old)
            if src is not None and rel is not None and v is not None:r=self.B.edit(r,rel,src,v)
        return r,h
    def emission_byte(self,state):
        r,h,start,t=state;ref=self._eval(self.read,h,r)
        if ref is not None and ref>=0 and self.C.reps[ref][1]>t: raise ValueError("reference not yet closed")
        return self.C.continuation(ref,start,t)
    def emissions(self,state,ctx):
        c=self.emission_byte(state)
        if c is None:return [(None,())]
        gate=self.cfg.get("mix_gate","relation-copy")
        return [(None,((gate,tuple(ctx),0),)),(c,((gate,tuple(ctx),1),))]
    def transitions(self,state,x,ctx):
        r,h,start,t=state;c=self.C
        if t>len(c.raw):raise ValueError("input prefix missing")
        if t==len(c.raw):c.push(x)
        elif c.raw[t]!=x:raise ValueError("fresh kernel/pool required for a different document")
        if x in self.delims:
            if start<t:r,h=self.apply(r,h,c.key(start,t))
            start=t+1
        return [((r,h,start,t+1),())]
    def step(self,state,x,ctx):
        e=self.emissions(state,ctx);st=self.transitions(state,x,ctx)[0][0];return st,e

def from_config(config): return RawRelations(config)

# Diagnostic fixture, NOT trained, not a claimed good natural-text parser.
# Edges X --R--> Y derive solely from the raw most recent three captured spans.
# At a query, execute R2(R1(X)) for the most recent slots (X,R1,R2) newest-first.
SAMPLE_TWO_HOP={"delimiters":[32],"writes":[[["h",2],["h",1],["h",0]]],
    "read":["g",["h",2],["g",["h",1],["h",0]]],"mix_gate":"relation-copy"}