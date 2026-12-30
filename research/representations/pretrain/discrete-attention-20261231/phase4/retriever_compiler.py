"""Static, data-independent evidence-bearing rewrites for pure raw capture banks.
Only enacts algebraically justified rewrites; fallback preserves arbitrary existing IR.
For exact structural training recompile each allowed edit. A semantics-preserving
inference rewrite does not authorize dropping an entire future edit neighborhood.
"""
def derive(op):
    raw=op.get('read');ws=op.get('writes')
    if not isinstance(raw,(list,tuple)) or raw[0]!='g' or not ws or 'decoder_blob_hex' in op:return None
    def field(v):return (isinstance(v,(list,tuple)) and len(v)==2 and v[0]=='h'
                        and type(v[1]) is int and v[1]>=0)
    if not all(field(e) for w in ws for e in w) or not field(raw[1]) or not field(raw[2]):return None
    rel,src=raw[1][1],raw[2][1]
    triples=[tuple(v[1] for v in w) for w in ws];n0=1+max(rel,src)
    for dim in (0,1):
        # Invariant for all possible aliases/overwrites: payload is key coordinate.
        if not all(p==w[dim] for w in triples for p in [w[2]]):continue
        for i,j,l in triples:
            delay=src-i
            if delay==rel-j and delay>=0 and 1+max(i,j,l)+delay<=n0:
                return dict(kind='lag',guard=n0,lag=(src,rel)[dim],delimiters=sorted(set(op['delimiters'])))
    # Shared diagonal image, not an assumption about actual token names.
    if len(triples)==1 and rel==src and triples[0][0]==triples[0][1]:
        key,_,val=triples[0]
        return dict(kind='unary',key_lag=key,payload_lag=val,read_lag=rel,delimiters=sorted(set(op['delimiters'])))
    return None

class Compiled:
    def __init__(self,cfg):
        self.c=cfg;self.d=frozenset(cfg['delimiters']);self.span=bytearray();self.t=self.start=0;self.h=[]
        self.m={} if cfg['kind']=='unary' else None;self.n=0
        self.width=(cfg['lag']+1 if self.m is None else 1+max(cfg[k] for k in ('key_lag','payload_lag','read_lag')))
    def source(self):
        c=self.c
        if self.m is None:return None if self.n<c['guard'] else self.h[c['lag']]
        return self.m.get(self.h[c['read_lag']]) if len(self.h)>c['read_lag'] else None
    def observe(self,b):
        self.t+=1
        if b not in self.d:self.span.append(b);return
        self.start=self.t
        if not self.span:return
        val=bytes(self.span);self.span.clear();self.h.insert(0,val);del self.h[self.width:]
        if self.m is None:self.n=min(self.n+1,self.c['guard'])
        else:
            k,v=self.c['key_lag'],self.c['payload_lag']
            if len(self.h)>max(k,v):self.m[self.h[k]]=self.h[v]
def compiled_sources(op,doc):
    c=derive(op)
    if c is None:
        from segment_adapter import sources
        return sources(op,doc)
    run=Compiled(c);rs=[];start=[]
    for b in doc:
        rs.append(run.source());start.append(run.start);run.observe(b)
    return rs,start
