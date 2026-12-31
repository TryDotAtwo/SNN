"""Exact all-use counterfactual loss for state-dependent key reads.
A local step is a deterministic pure function of (t,state,read), with all
mutable history represented by finite state and fixed external input tape.
Persistent nearest-hit index stores actual incumbent footprints, not masks.
"""
from dataclasses import dataclass
from collections import Counter
from random import Random
import math,time,json

class CapExceeded(Exception):pass
class Trie:
    def __init__(self,K,capacity=None):
        assert K>0;self.depth=(K-1).bit_length();self.node=[(0,0,None)];self.capacity=capacity
    def put(self,p,k,val):
        def go(p,h):
            l,r,_=self.node[p]
            if h<0:v=(0,0,val)
            elif k>>h&1:v=(l,go(r,h-1),None)
            else:v=(go(l,h-1),r,None)
            if self.capacity is not None and len(self.node)>=self.capacity:raise CapExceeded
            self.node.append(v);return len(self.node)-1
        return go(p,self.depth-1)
    def get(self,p,k):
        for h in range(self.depth-1,-1,-1):
            if not p:return None
            p=self.node[p][k>>h&1]
        return self.node[p][2] if p else None
@dataclass
class Work:
    local_steps:int=0
    read_calls:int=0
    hits:int=0
    queries:int=0
    nodes:int=0

class Problem:
    def __init__(self,T,S,weights,step,terminal):
        self.T,self.S,self.w,self.step,self.end=T,S,tuple(weights),step,tuple(terminal)
        assert len(self.end)==S
    def local(self,t,s,J,work):
        touched=set()
        def read(k):
            assert 0<=k<len(self.w);touched.add(k);work.read_calls+=1
            return J[k] if k in J else self.w[k]
        y,c=self.step(t,s,read);work.local_steps+=1
        assert 0<=y<self.S
        return y,c,touched
    def direct(self,s,J,work):
        L=0
        for t in range(self.T):s,c,_=self.local(t,s,J,work);L+=c
        return L+self.end[s]

class Index:
    def __init__(self,P,capacity=None,work=None):
        self.P=P;T,S=P.T,P.S;self.trie=Trie(len(P.w),capacity);self.V=[None]*(T+1);self.V[T]=P.end;self.R=[None]*(T+1);self.R[T]=(0,)*S;self.base=[None]*T;self.work=Work() if work is None else work;self.I=0
        for t in range(T-1,-1,-1):
            V=[];R=[];B=[]
            for s in range(S):
                y,c,keys=P.local(t,s,{},self.work);p=self.R[t+1][y]
                for k in sorted(keys):p=self.trie.put(p,k,(t,s))
                self.I+=len(keys);B.append((y,c));V.append(c+self.V[t+1][y]);R.append(p)
            self.V[t]=tuple(V);self.R[t]=tuple(R);self.base[t]=tuple(B)
        self.work.nodes=len(self.trie.node)
        assert self.work.nodes==1+self.I*(self.trie.depth+1)
    def delta(self,s0,J,work):
        # Remove edits equal to the incumbent; none is exact zero, not heuristic.
        J={k:a for k,a in J.items() if a!=self.P.w[k]}
        t=0;s=s0;D=0
        while t<self.P.T and J:
            p=self.R[t][s];h=None
            for k in J:
                z=self.trie.get(p,k);work.queries+=1
                if z is not None and (h is None or z[0]<h[0]):h=z
            if h is None:break
            u,x=h;y,c=self.base[u][x];z,d,ks=self.P.local(u,x,J,work);work.hits+=1
            D+=d-c+self.V[u+1][z]-self.V[u+1][y]
            t=u+1;s=z
        return D

# General adaptive fallback; resource contract is explicit node capacity, not
# an empirical profitability threshold. The caller supplies a chosen method
# from its cost contract; direct uses no persistent table at all.
def batch(P,s,edits,mode,capacity=None):
    w=Work()
    if mode=='direct':
        a=P.direct(s,{},w);return [P.direct(s,J,w)-a for J in edits],w,None
    if mode!='indexed':raise ValueError('unknown execution method')
    try:I=Index(P,capacity,w)
    except CapExceeded:
        # Caller must account for failed preprocessing; not a time-saving claim.
        a=P.direct(s,{},w);return [P.direct(s,J,w)-a for J in edits],w,None
    return [I.delta(s,J,w)for J in edits],w,I

def manufactured(seed,T,S,K):
    rng=Random(seed);W=[rng.randrange(5)for _ in range(K)];tape=[tuple(rng.randrange(K)for _ in range(3))for t in range(T)];end=[rng.randrange(-9,10)for s in range(S)]
    def step(t,s,read):
        x,y,z=tape[t];a=read((x+s)%K)
        # The second address and the existence of a third read depend on
        # the observed parameter and state. Costs also read a parameter.
        if (a+s)%3==0:b=read((y+a)%K);c=read((z+b+s)%K)
        elif a%2:b=read((z+s+a)%K);c=0
        else:b=0;c=read((y+s)%K)
        y2=(s+a+b*(c+1)+t)%S
        loss=(a-b)*(c+1)+read((y2+z)%K)-t%5
        return y2,loss
    return Problem(T,S,W,step,end)

def test():
    rng=Random(20261231);rows=[];N=0;zero=0;hit=0;direct=0;prep=0;Iseen=0;n=0;rediscover=0;t0=time.perf_counter()
    for T in (1,3,11,39):
      for S in (1,2,5,17):
       for K in (1,3,8,29):
        P=manufactured(rng.randrange(1<<30),T,S,K);s=rng.randrange(S);I=Index(P);ed=[]
        for k in range(K):
         for a in range(5):ed.append({k:a})
        for _ in range(K):ed.append({k:rng.randrange(5)for k in rng.sample(range(K),min(K,3))})
        dw=Work();iw=Work();L=P.direct(s,{},dw)
        for J in ed:
         q=I.delta(s,J,iw);r=P.direct(s,J,dw)-L;assert q==r;N+=1;zero+=q==0
        hit+=iw.local_steps;direct+=dw.local_steps;prep+=I.work.local_steps;Iseen+=I.I;n+=I.work.nodes
        rows.append(dict(T=T,S=S,K=K,edits=len(ed),base_precompute=I.work.local_steps,counterfactual_hits=iw.hits,direct_steps=dw.local_steps,records=I.work.nodes,distinct_read_incidence=I.I))
    # Explicit counterexample: candidate changes its next address and later
    # reads the very same key at a time where the incumbent path does not.
    def step(t,s,rd):
      if t==0:return rd(0),0
      if t==1:return s,rd(s)
      return s,rd(0) if s else rd(1)
    P=Problem(3,2,[0,0],step,[0,0]);I=Index(P);w=Work();assert I.delta(0,{0:1},w)==1 and w.hits==2
    # A key absent on the entire incumbent path is a proven zero edit.
    w=Work();assert I.delta(0,{1:0},w)==0 and not w.hits
    r=dict(exact_changes=N,zero_deltas=zero,baseline_precompute_steps=prep,candidate_hit_steps=hit,direct_replay_steps=direct,incidences=Iseen,trie_records=n,seconds=time.perf_counter()-t0,rows=rows,scope='manufactured integer deterministic local programs, actual state-dependent reads, no raw corpus or GPU')
    open('dynamic_read_delta_check.json','w').write(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k!='rows'})
if __name__=='__main__':test()
