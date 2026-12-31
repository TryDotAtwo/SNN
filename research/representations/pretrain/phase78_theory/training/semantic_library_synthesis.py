"""Exact reusable pure semantic-library synthesis by availability-set search.

Each instruction is a total, pointwise typed function of its predecessors
and fixed environment. Signature = (type, full vector on declared E).
No mutation or invocation on altered environments: higher-order/imperative
programs require complete call-state signatures, not this quotient blindly.

For one final physical pointer-width tier all local reference bytes have
constant width. A state is the SET of available semantic signatures; keep
the least encoded-byte prefix reaching it. This retains joint sharing, in
contrast to keeping only cheapest single-output expression trees.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from heapq import heappush,heappop
from itertools import product
from collections import Counter
from time import perf_counter

class Refuse(RuntimeError):pass

def ptrwidth(n):return max(1,((max(1,n)-1).bit_length()+7)//8)

def ceil_log2(x):
    x=F(x)
    if x<=0:raise ValueError('positive mass')
    p,q=x.numerator,x.denominator;k=p.bit_length()-q.bit_length()
    return k+int(p>q<<k)if k>=0 else k+int(p<<(-k)>q)

def strict_fee_cap(oracle,best):
    return (ceil_log2(oracle/best)-1)//8

@dataclass(frozen=True)
class Prefix:
    order:tuple # semantic IDs in actual instruction index order
    instructions:tuple # concrete instruction wire ABI
    cost:int # exact record bytes in the fixed width tier

class SemanticSearch:
    """Grammar object protocol per architecture:
      .output_types tuple
      .offers(types,width,max_record_bytes) -> instructions (all legal)
      .evaluate(instruction,signatures)->(type,immutable full env vector)
      .record(instruction,width)->actual bytes
      .lower_fee(n,record_cost,width)->monotone lower extension bytes
      .program(instructions,root_indices,gate)->canonical decoded program
      .gates actual finite menu
      .raw(signature tuple,gate)->exact relative likelihood
      .replay(program)->independent exact relative likelihood
      program.wire() includes actual base bytes; program may prune dead code.
    All source-dependent offers must justify omitted FIT-equivalent nodes
    by an existing no-dearer legal representative. Finite grammar/payload
    menus determined by physical code/resource constraints.
    """
    def __init__(self,architectures,base,oracle,*,byte_cap=None,record_cap=None,work_cap=None,score_cap=None,root_cap=None,frontier_cap=None,deadline=float('inf')):
        self.A=tuple(architectures);self.base=base;self.oracle=F(oracle);self.B=byte_cap;self.rec=record_cap;self.work=work_cap;self.scorecap=score_cap;self.rootcap=root_cap;self.front=frontier_cap;self.end=deadline
        if self.oracle<1 or not self.A:raise ValueError('proper relative oracle and architectures')
        self.S=Counter();self.signatures=[[]for A in self.A];self.sid=[{}for A in self.A];self.BM=None;self.best=F(1);self.rawcache=[{}for A in self.A];self.Q=[];self.seen={};self.serial=0;self.reason=None
    def cap(self):return min(strict_fee_cap(self.oracle,self.best),self.B)if self.B is not None else strict_fee_cap(self.oracle,self.best)
    def check(self,new=0):
        if perf_counter()>=self.end:raise Refuse('semantic synthesis deadline')
        if self.rec is not None and len(self.seen)+sum(map(len,self.sid))+sum(map(len,self.rawcache))+new>self.rec:raise Refuse('semantic synthesis named records')
        if self.work is not None and self.S['instruction_offers']>=self.work:raise Refuse('semantic synthesis instruction offer cap')
    def intern(self,k,x):
        Q=self.sid[k]
        if x in Q:return Q[x]
        self.check(1);i=len(Q);Q[x]=i;self.signatures[k].append(x);return i
    def push(self,k,width,P):
        X=self.A[k];n=len(P.order);fee=X.lower_fee(n,P.cost,width)
        if fee>self.cap()or n>1<<(8*width):return
        key=k,width,frozenset(P.order);old=self.seen.get(key)
        if old is not None and old<=P.cost:self.S['prefix_dominance']+=1;return
        self.check(1 if old is None else 0)
        if self.front is not None and len(self.Q)>=self.front:raise Refuse('semantic synthesis frontier cap')
        self.seen[key]=P.cost;self.serial+=1;heappush(self.Q,(fee,self.serial,k,width,P));self.S['prefixes']+=1
    def offer_roots(self,k,width,P):
        A=self.A[k];V=tuple(self.signatures[k][j]for j in P.order);D=[tuple(i for i,x in enumerate(V)if x[0]==typ)for typ in A.output_types]
        if any(not v for v in D):return
        for R in product(*D):
            if perf_counter()>=self.end:raise Refuse('semantic synthesis root deadline')
            # Candidate pruning is allowed, but every minimal all-live
            # DAG also has its own lower-cost path from the empty state.
            K=tuple(P.order[i]for i in R)
            for gate in A.gates:
                if self.rootcap is not None and self.S['root_offers']>=self.rootcap:raise Refuse('semantic synthesis root offer cap')
                self.S['root_offers']+=1;X=A.program(P.instructions,R,gate);z=X.wire();fee=len(z)-len(self.base)
                if fee>self.cap():continue
                key=gate,K;old=self.rawcache[k].get(key)
                if old is not None and old[1]<=fee:self.S['root_dominance']+=1;continue
                if old is None:
                    self.check(1)
                    if self.scorecap is not None and self.S['raw_scores']>=self.scorecap:raise Refuse('semantic synthesis raw score cap')
                    q=A.raw(tuple(V[i]for i in R),gate);self.S['raw_scores']+=1
                    if not 0<=q<=self.oracle:raise AssertionError('proper raw oracle')
                else:q=old[0]
                self.rawcache[k][key]=q,fee;v=q/F(1<<(8*fee))
                if v>self.best:
                    if A.replay(X)!=q:raise AssertionError('decoded causal raw library replay')
                    self.BM=X;self.best=v;self.S['accepted']+=1
    def run(self):
        st=perf_counter();active=None
        try:
            # Since every node costs >=1 byte, no final count larger
            # than the maximum strict payable extension byte bound.
            N=max(0,self.cap())
            for k,A in enumerate(self.A):
                for w in range(1,ptrwidth(N)+1):
                    if w>1 and N<=1<<(8*(w-1)):continue
                    self.push(k,w,Prefix((),(),0))
            while self.Q:
                self.check();fee,_,k,w,P=heappop(self.Q);active=fee
                if fee>self.cap():self.S['fee_pruned_frontier']+=1;active=None;break # heap sorted
                key=k,w,frozenset(P.order)
                if self.seen[key]!=P.cost:self.S['stale']+=1;active=None;continue
                self.S['settled']+=1;A=self.A[k];self.offer_roots(k,w,P)
                if len(P.order)>=1<<(8*w)or fee>=self.cap():active=None;continue
                V=tuple(self.signatures[k][j]for j in P.order);types=tuple(v[0]for v in V);out={};maxrecord=self.cap()-fee
                for I in A.offers(types,w,maxrecord):
                    self.check();self.S['instruction_offers']+=1;r=A.record(I,w);n=len(r)
                    if not 1<=n<=maxrecord:raise AssertionError('actual instruction record tariff')
                    x=A.evaluate(I,V);s=self.intern(k,x)
                    if s in key[2]:self.S['semantic_duplicate_nodes']+=1;continue
                    q=out.get(s)
                    if q is None or n<q[0]:out[s]=n,I
                for s,(n,I)in out.items():
                    self.push(k,w,Prefix(P.order+(s,),P.instructions+(I,),P.cost+n))
                active=None
        except Refuse as e:self.reason=str(e)
        # On refusal, a currently interrupted expansion may not have
        # queued all children; oracle ceiling is conservatively valid.
        complete=self.reason is None;upper=self.best if complete else self.oracle
        return self.BM,self.best,dict(self.S,complete=complete,reason=self.reason,upper=upper,seconds=perf_counter()-st,semantic_values=sum(map(len,self.sid)),retained_prefixes=len(self.seen),retained_raw_profiles=sum(map(len,self.rawcache)),pending=0 if complete else len(self.Q),fee_excluded_pending=len(self.Q) if complete else 0,byte_cap=self.B,final_strict_fee_cap=self.cap())
