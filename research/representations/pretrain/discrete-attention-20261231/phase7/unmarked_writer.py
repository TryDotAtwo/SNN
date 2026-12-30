"""Apply a raw-likelihood discovered source priority as an unmarked typed writer; no capitalization test."""
from functools import lru_cache
from affix_edges import dec,applyrule
from source_role import feat,links,score as rolescore
from typed_writer import baseevents,measurements,gate
from lexical_edges import closed
import numpy as np,math
class Writer:
    def __init__(self,config):
        self.role,self.aff,self.normal=config;self.S=set(self.role['bytes']);self.pos=self.role['axis']
        self.strip=tuple(r for rr,k in self.aff['layers'] for r in (dec(rr),) if r[:2]!=(b'',b'') and r[2:]==(b'',b''))
        self.known=set();self.prev=self.last=self.word=None;self.body=[]
    def options(self,w):
        return {v for r in self.strip for v in (applyrule(r,w),) if v is not None}
    def normal_form(self,w):
        if not self.normal:return w
        work=[w];seen={w};end=None
        while work:
            u=work.pop();zz=self.options(u)
            if not zz:
                if end is not None and u!=end:return w
                end=u
            for v in zz:
                if v not in seen:seen.add(v);work.append(v)
        return end
    def see(self,w):
        if not w:return []
        self.word=w
        c=self.normal_form(w)
        if (feat(w,self.pos) not in self.S) and c not in self.known:
            if self.last is not None:self.body.append(w)
            return []
        out=[(self.last,term,c) for term in self.body] if self.last is not None else []
        self.body.clear();self.known.add(c);self.prev,self.last=self.last,c;return out
def events(aff,role,variant,doc):
    wr=Writer((role,aff,variant))
    for t,x in closed(doc,aff['mask']):
        for a,l,b in wr.see(x):yield t,a,l,b
def scan(ds,B,a,role):
    X=links(ds,B,a);ll=X[-1]+rolescore(X,role);ev,_=baseevents(ds,B,a)
    out=[]
    for v in (0,1):
        progs,q,act,z=measurements((role,a,v),ev,ll,Writer)
        for i,pr in enumerate(progs):
            k,g=gate(q[i,act[i]]-1);out.append(dict(gain=g,prank=i,keys=len(pr[1]),program=pr,normal=v,gate=k,active=int(act[i].sum()),triples=z[0]))
    return out
def apply(ds,B,a,role,hd):
    X=links(ds,B,a);ll=X[-1]+rolescore(X,role);ev,_=baseevents(ds,B,a)
    p,q,flags,z=measurements((role,a,hd['normal']),ev,ll,Writer)
    i=hd['prank'];take=flags[i]
    return float(np.log1p(hd['gate']/256*(q[i,take]-1)).sum()),z
