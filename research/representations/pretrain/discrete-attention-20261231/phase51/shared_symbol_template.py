"""Exact shared output word-template learner over bound child strings.
No task-specific keywords, no supplied semantic operations beyond literal emission and reference reuse.
Physical token codec, product evidence DAG, exact resource-capped ambiguity.
"""
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
import heapq,time
from dataclasses import dataclass

def uv(n):
    assert n>=0;b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def code(t):
    k,i=t;assert k in (0,1)and i>=0
    return bytes([k])+uv(i)
def body(T):return b''.join(map(code,T))
def wire(T):return b'WT1'+body(T)+b'\2'
def read(w):
    assert w[:3]==b'WT1';i=3;T=[]
    while i<len(w):
        a=w[i];i+=1
        if a==2:assert i==len(w)and wire(T)==w;return tuple(T)
        assert a in (0,1);n=k=0
        while True:
            assert i<len(w);b=w[i];i+=1;n|=(b&127)<<k
            if b<128:break
            k+=7
        T.append((a,n))
    raise ValueError('missing STOP')
def execute(T,children):
    z=[]
    for k,i in T:z.extend((i,)if k==0 else children[i])
    return tuple(z)

@dataclass(frozen=True)
class Example:
    children:tuple
    target:bytes
    def __post_init__(self):
        assert all(all(isinstance(y,int)and y>=0 for y in x)for x in (*self.children,self.target))
        object.__setattr__(self,'children',tuple(tuple(x)for x in self.children));object.__setattr__(self,'target',tuple(self.target))

class Intersection:
    def __init__(self,examples):
        self.X=tuple(examples);assert self.X
        self.n=len(self.X[0].children);assert all(len(x.children)==self.n for x in self.X)
        self.start=(0,)*len(self.X);self.goal=tuple(len(x.target)for x in self.X)
        self.empty=tuple(i for i in range(self.n)if all(not x.children[i]for x in self.X))
    def step(self,p,t):
        k,i=t;z=[]
        for x,j in zip(self.X,p):
            v=(i,)if k==0 else x.children[i]
            if x.target[j:j+len(v)]!=v:return None
            z.append(j+len(v))
        return tuple(z)
    def outgoing(self,p,allow_empty=False):
        # At most one literal can match ALL examples at given positions.
        if all(j<len(x.target)for x,j in zip(self.X,p)):
            i=self.X[0].target[p[0]]
            if all(x.target[j]==i for x,j in zip(self.X,p)):yield (0,i),tuple(j+1 for j in p)
        for i in range(self.n):
            if not allow_empty and i in self.empty:continue
            t=(1,i);z=self.step(p,t)
            if z is not None:yield t,z

def shortest(examples,wire_cap=None,node_cap=None,state_cap=None,deadline=None,solutions=1):
    """Exact min actual WT1 bytes, number of shortest compatible templates.
    Ties preserved, lex-first representative only; optional bounded enumeration of shortest.
    Resource stops report incumbent and lower bound, not infeasible.
    """
    assert solutions>=0 and (state_cap is None or state_cap>=1)
    A=Intersection(examples);cap=None if wire_cap is None else wire_cap-4
    if cap is not None and cap<0:return dict(status='infeasible',template=None,bytes=None,count=0)
    dist={A.start:0};N={A.start:1};rep={A.start:b''};pred=defaultdict(list)
    H=[(0,A.start)];expanded=0;blocked=None;complete=False
    while H:
        d,p=heapq.heappop(H)
        if d!=dist[p]:continue
        if deadline is not None and time.perf_counter()>=deadline or node_cap is not None and expanded>=node_cap:
            blocked=d;break
        if p==A.goal:complete=True;break
        expanded+=1
        for t,q in A.outgoing(p):
            if q==p:continue # positive price can't help min
            c=code(t);z=d+len(c)
            if cap is not None and z>cap:continue
            w=rep[p]+c
            if q not in dist and state_cap is not None and len(dist)>=state_cap:
                blocked=d;break
            if q not in dist or z<dist[q]:
                dist[q]=z;rep[q]=w;N[q]=N[p];pred[q]=[(p,t)];heapq.heappush(H,(z,q))
            elif z==dist[q]:
                N[q]+=N[p];pred[q].append((p,t))
                if w<rep[q]:rep[q]=w
        if blocked is not None:break
    T=None if A.goal not in rep else read(b'WT1'+rep[A.goal]+b'\2')
    if T is not None:assert all(execute(T,x.children)==x.target for x in A.X)
    K=None if T is None else len(wire(T))
    if complete:
        # All equal-distance predecessors processed before positive-cost goal.
        out=[];stack=[(A.goal,())]
        while stack and len(out)<solutions:
            p,rev=stack.pop()
            if p==A.start:out.append(tuple(reversed(rev)));continue
            for q,t in reversed(sorted(pred[p])):stack.append((q,(*rev,t)))
        assert len(out)==min(solutions,N[A.goal])
        return dict(status='optimal',template=T,bytes=K,lower=K,count=N[A.goal],solutions=out,
                    expanded=expanded,states=len(dist),all_empty_variables=A.empty)
    if blocked is None and not H:return dict(status='infeasible',template=None,bytes=None,count=0,expanded=expanded,states=len(dist),all_empty_variables=A.empty)
    bounds=([blocked]if blocked is not None else [])+[d for d,p in H if d==dist[p]]+([dist[A.goal]]if A.goal in dist else [])
    assert bounds;lower=min(bounds)
    return dict(status='unresolved',template=T,bytes=K,lower=lower+4,count=None,
                expanded=expanded,states=len(dist),all_empty_variables=A.empty)

def compatible_count(examples,wire_cap,node_cap=None,deadline=None):
    """Exact number of finite template *strings* inside actual wire cap, incl all-empty refs.
    Cost-augmented DAG even for self loops. Explicit count of nonminimum ambiguity.
    """
    A=Intersection(examples);cap=wire_cap-4
    if cap<0:return dict(status='complete',count=0)
    DP=[defaultdict(int)for _ in range(cap+1)];DP[0][A.start]=1;n=0;total=0
    for d in range(cap+1):
        for p,m in DP[d].items():
            if deadline is not None and time.perf_counter()>=deadline or node_cap is not None and n>=node_cap:
                return dict(status='unresolved',count_lower=total,expanded=n)
            n+=1
            if p==A.goal:total+=m
            for t,q in A.outgoing(p,True):
                z=d+len(code(t))
                if z<=cap:DP[z][q]+=m
    return dict(status='complete',count=total,expanded=n)

def separating_assignment(T,U,alphabet=(0,1)):
    """Distinct formal templates differ on some unrestricted byte-string substitution.
    Marker construction uses long b-runs, which cannot occur in bounded literal groups.
    No guarantee markers belong to an externally restricted variable language.
    """
    if tuple(T)==tuple(U):return None
    a,b=alphabet;assert a!=b and a>=0 and b>=0
    n=1+max([i for k,i in (*T,*U)if k==1],default=-1);L=max(len(T),len(U))
    C=tuple((a,)+(b,)*(L+1+i)+(a,)for i in range(n))
    assert execute(T,C)!=execute(U,C)
    return C

def solve(instances,**kwargs):
    """Root ABI: instances [(target token tuple, tuple(child target token tuples))]."""
    return shortest([Example(tuple(C),tuple(Y))for Y,C in instances],**kwargs)

def selftest():
    # Single sample ambiguous literal vs reference; multiple varied examples identify reuse.
    A=[Example((b'a',b'z'),b'aa')]
    R=shortest(A,solutions=100);assert R['status']=='optimal'and R['count']==4
    B=[*A,Example((b'b',b'z'),b'bb')]
    R=shortest(B,solutions=100);assert R['status']=='optimal'and R['count']==1 and R['template']==((1,0),(1,0))
    # Empty reference can alter unseen behavior despite all training strings unchanged.
    C=[Example((b'',b'a'),b'a'),Example((b'',b'b'),b'b')]
    R=shortest(C);assert R['template']==((1,1),)and R['all_empty_variables']==(0,)
    V=compatible_count(C,10);assert V['status']=='complete'and V['count']==6
    # All compatible bounded count and shortest compare exhaustive for random tiny contexts.
    import random
    rng=random.Random(501);k=0
    T=((0,97),(0,98),(1,0),(1,1))
    for _ in range(100):
        X=[]
        for j in range(2):
            C=tuple(bytes(rng.choice(b'ab')for _ in range(rng.randrange(3)))for i in range(2))
            Y=bytes(rng.choice(b'ab')for _ in range(rng.randrange(4)));X.append(Example(C,Y))
        H=[v for n in range(4)for v in product(T,repeat=n)if all(execute(v,x.children)==x.target for x in X)]
        R=shortest(X,wire_cap=10,solutions=10);C=compatible_count(X,10)
        assert C['count']==len(H)
        if H:
            z=min(map(lambda v:len(wire(v)),H));assert R['bytes']==z and R['count']==sum(len(wire(v))==z for v in H)
        else:assert R['status']=='infeasible'
        k+=1
    # Explicit bound status before solving.
    R=shortest(B,node_cap=0);assert R['status']=='unresolved'and R['lower']==4
    for T,U in [((),((1,0),)),(((0,0),(0,1),(1,0)),((1,0),(0,0),(0,1))),(((1,0),(1,1)),((1,1),(1,0)))]:
        assert separating_assignment(T,U) is not None
    return dict(exhaustive_cases=k,empty_ambiguity=V['count'],joint_unique=True,codec=True)
if __name__=='__main__':print(selftest())

