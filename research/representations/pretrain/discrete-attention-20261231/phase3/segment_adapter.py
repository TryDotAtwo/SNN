"""Causal one-byte/background versus whole retrieved-segment emission.
Memory is a deterministic function of the observed prefix, not a latent parse.
This stage consumes fixed raw structures; no refit of the parser, writes or read.
"""
import math
from raw_relations import RawRelations

def _la(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    if a<b:a,b=b,a
    return a+math.log1p(math.exp(b-a))

def sources(cfg,doc):
    if cfg.get('decoder_blob_hex') is not None:raise ValueError('only direct-copy retrieval heads supported')
    k=RawRelations(cfg);st=k.initial();memo={};out=[];anchors=[]
    for x in doc:
        bank,h,start,t=st;ref=k._eval(k.read,h,bank)
        if ref is None or ref<0:out.append(None)
        else:
            if ref not in memo:
                lo,hi=k.C.reps[ref]
                if not lo<hi<=t:raise ValueError("noncausal reference")
                memo[ref]=bytes(k.C.raw[lo:hi])
            out.append(memo[ref])
        anchors.append(start)
        st=k.transitions(st,x,())[0][0]
    return out,anchors

def lcp_bounds(x,refs):
    limit=len(x);out=[]
    for s,r in enumerate(refs):
        t=s
        if r:
            until=min(limit,s+len(r))
            while t<until and x[t]==r[t-s]:t+=1
        out.append(t-s)
    return out

def full_logprob(x,q,refs,g,lcps=None):
    """Fixed observed prefix, NOT an EOS-conditioned complete document.
    Visits <=2 edges per start once retrieval and LCP have been prepared.
    q[t] is the strict-prefix proper background probability of observed x[t].
    """
    if not 0<=g<1:raise ValueError('requires fully supported byte background weight')
    if len(x)!=len(q) or len(q)!=len(refs):raise ValueError('shape mismatch')
    T=len(x);f=[-math.inf]*(T+1);f[0]=0.;pending=-math.inf
    lcps=lcp_bounds(x,refs) if lcps is None else lcps
    if g==0:return math.fsum(map(math.log,q))
    a,b=math.log1p(-g),math.log(g)
    for s,(r,match) in enumerate(zip(refs,lcps)):
        z=f[s]
        f[s+1]=_la(f[s+1],z+math.log(q[s])+(a if r else 0.))
        if r and match==len(r): f[s+match]=_la(f[s+match],z+b)
        elif r and s+match==T: pending=_la(pending,z+b)
    return _la(f[-1],pending)

class Online:
    """Exact posterior over boundary and nonempty unread tails.
    This literal checked reference slices bytes; not a constant-cost suffix ID.
    Use Fraction inputs for exact arithmetic; a float measurement is not a proof.
    """
    def __init__(self):self.boundary=1;self.tail={}
    def vector(self,q,r,g):
        if not r:g=0
        p=[self.boundary*(1-g)*v for v in q]
        if r:p[r[0]]+=self.boundary*g
        for u,w in self.tail.items():p[u[0]]+=w
        return p
    def observe(self,x,qx,r,g):
        if not r:g=0
        end=self.boundary*(1-g)*qx;tmp={}
        def add(rem,v):
            nonlocal end
            if not rem:end+=v
            else:tmp[rem]=tmp.get(rem,0)+v
        if r and r[0]==x and g:add(r[1:],self.boundary*g)
        for u,w in self.tail.items():
            if x==u[0]:add(u[1:],w)
        z=end+sum(tmp.values())
        if z<=0:raise ValueError('observation has zero probability')
        self.boundary=end/z;self.tail={u:w/z for u,w in tmp.items()}
        return z

def bytes_proposed(x,refs,starts,kind):
    if kind not in ('strict','kmp'):raise ValueError('invalid readout')
    out=[];pis={};prev=object();j=0
    for t,(r,s) in enumerate(zip(refs,starts)):
        if kind=='strict':
            i=t-s
            out.append(r[i] if r and i<len(r) and x[s:t]==r[:i] else None)
            continue
        if not r:out.append(None);prev=None;continue
        if r not in pis:
            pi=[0]*len(r);k=0
            for i in range(1,len(r)):
                while k and r[i]!=r[k]:k=pi[k-1]
                if r[i]==r[k]:k+=1
                pi[i]=k
            pis[r]=pi
        pi=pis[r]
        def adv(j,b):
            while j and b!=r[j]:j=pi[j-1]
            if b==r[j]:j+=1
            return pi[-1] if j==len(r) else j
        if prev!=r:
            j=0
            for b in x[max(0,t-len(r)+1):t]:j=adv(j,b)
        out.append(r[j]);j=adv(j,x[t]);prev=r
    return out

def byte_score(doc,q,proposals,g):
    return math.fsum(math.log(z if y is None else (1-g)*z+g*(x==y)) for x,z,y in zip(doc,q,proposals))
