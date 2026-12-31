"""Causal full-offer compiler for shared fresh-prompt native cylinder assay.
Never calls target-matched launch_rows. No data read by module itself.
"""
from fractions import Fraction as F
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
from causal_schema_rpr import starts
from raw_semantic_deploy import Semantic
from raw_lexical_odds import put
from raw_record_schema import field
class Refused(RuntimeError):pass
def encq(x):
    x=F(x)
    if x<0:raise ValueError("nonnegative probability")
    return field(str(x.numerator).encode())+field(str(x.denominator).encode())
class Trie:
    def __init__(self,words):
        self.words=tuple(words);self.child=[{}];self.term=[None];self.parent=[(-1,0)]
        if not self.words or len(set(self.words))!=len(self.words)or any(type(w)!=bytes or not w for w in self.words):raise ValueError("candidate raw cylinders")
        for i,w in enumerate(self.words):
            j=0
            for b in w:
                k=self.child[j].get(b)
                if k is None:k=len(self.child);self.child[j][b]=k;self.child.append({});self.term.append(None);self.parent.append((j,b))
                j=k
            self.term[j]=i
        self.prefix_free=all(v is None or not self.child[j] for j,v in enumerate(self.term))
@dataclass(frozen=True)
class Case:
    prompt:bytes
    pre:tuple # (raw before-byte t, full class PMF) t<len(prompt)
    branch:tuple # (candidate trie node id, full class PMF)
    stats:dict
class Compiler:
    def __init__(self,wire):
        self.M=Semantic(wire);self.T=Trie(self.M.A)
        self.trigger=self.M.C.program.schemas[0].t+self.M.C.gap+self.M.C.role.Q.h
        self.delim=self.M.C.role.Q.d;self.count=self.M.C.role.Q.m
        if not self.delim or self.count<=0:raise ValueError("actual query delimiter contract")
        self.tail_len=max(len(self.trigger),len(self.delim))
    def all_rows(self,p,deadline):
        Z,meta=self.M.contexts(p,deadline)
        if Z is None:raise Refused(meta)
        V=self.M.laws(Z)
        if len(V)!=len(Z):raise ValueError('semantic context/law alignment')
        if perf_counter()>=deadline:raise Refused("semantic law deadline")
        R=defaultdict(list)
        for (t,d,f),q in zip(Z,V):
            q=tuple(map(F,q))
            if not 0<=t<=len(p)or len(q)!=len(self.M.A)or any(x<0 for x in q)or sum(q)!=1:raise ValueError("proper causal onset")
            R[t].append(q)
        return {t:tuple(sum(x[j]for x in v)/len(v)for j in range(len(self.M.A)))for t,v in R.items()},meta
    def pending(self,p):
        # Each trigger's one greedy delimiter-chain onset. Keep only
        # incomplete chains; never reactivate old completed occurrences.
        z=[]
        for j in starts(p,self.trigger):
            s=j+len(self.trigger);n=0
            while n<self.count:
                i=p.find(self.delim,s)
                if i<0:break
                n+=1;s=i+len(self.delim)
            if n<self.count:z.append((s,n))
        return tuple(z)
    def advance(self,tail,t,pending,c):
        t+=1;z=tail+bytes([c]);P=[];hit=False
        seen=z.endswith(self.delim);d=t-len(self.delim)
        for s,n in pending:
            if seen and d>=s:s=t;n+=1
            if n==self.count:hit=True
            else:P.append((s,n))
        # Newly completed trigger cannot use a delimiter ending before
        # (or at) its own inner-query start.
        if z.endswith(self.trigger):P.append((t,0))
        return z[-self.tail_len:],tuple(P),hit
    def compile(self,prompt,deadline=float('inf')):
        if type(prompt)!=bytes:raise ValueError("raw prompt")
        t0=perf_counter();R,meta=self.all_rows(prompt,deadline)
        pre=tuple(sorted((t,q)for t,q in R.items()if t<len(prompt)))
        branch={0:R[len(prompt)]}if len(prompt)in R and self.T.child[0] else {}
        U=[(0,b'',prompt[-self.tail_len:],self.pending(prompt))]
        possible=calls=nodes=0
        while U:
            j,w,tail,pending=U.pop()
            for b,k in sorted(self.T.child[j].items(),reverse=True):
                if perf_counter()>=deadline:raise Refused("prompt extension context cap")
                v=w+bytes([b]);s,P,hit=self.advance(tail,len(prompt)+len(w),pending,b);nodes+=1
                if hit:
                    possible+=1
                    if self.T.child[k]:
                        # Exact causal fallback only at a potentially new onset.
                        # No future bytes or candidate identity to parser.
                        A,_=self.all_rows(prompt+v,deadline);calls+=1
                        if len(prompt)+len(v)in A:branch[k]=A[len(prompt)+len(v)]
                if self.T.child[k]:U.append((k,v,s,P))
        return Case(prompt,pre,tuple(sorted(branch.items())),dict(prompt_bytes=len(prompt),prompt_contexts=meta,branch_nodes=nodes,necessary_new_onsets=possible,branch_parser_calls=calls,full_offer_rows=len(pre)+len(branch),seconds=perf_counter()-t0))
    def packet(self,cases):
        cases=tuple(cases);a,b=self.M.gate
        w=bytearray(b'SPP1'+field(self.M.base)+put(a)+put(b)+put(len(self.M.A)))
        for s in self.M.A:w+=field(s)
        w+=put(len(cases))
        for C in cases:
            w+=field(C.prompt)
            for R in(C.pre,C.branch):
                w+=put(len(R))
                last=-1
                for i,q in R:
                    if not last<i or len(q)!=len(self.M.A)or min(q)<0 or sum(q)!=1:raise ValueError("proper sorted offer")
                    last=i;w+=put(i)
                    for p in q:w+=encq(p)
        return bytes(w)

