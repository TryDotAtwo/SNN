"""Exact unlabeled probes of candidate well-founded raw recursive laws:
structural equality, prefix/STOP partition TV, certified robust sample
plan. No target label or new corpus.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from heapq import heappush,heappop
from math import prod
from pretrain_architecture_recursive_guard_20261231 import Invoke,exact

class Expressions:
    def __init__(self):self.keys={};self.values=[]
    def intern(self,k):
        if k not in self.keys:self.keys[k]=len(self.values);self.values.append(k)
        return self.keys[k]
    def literal(self,b):return self.intern(('lit',b))
    def concat(self,I):
        # Safe structural normal form, without forced distribution of
        # products or exponential expansion of recursive string DAG.
        R=[]
        for i in I:
            k=self.values[i]
            if k==('lit',b''):continue
            R.append(i)
        if not R:return self.literal(b'')
        if len(R)==1:return R[0]
        return self.intern(('cat',tuple(R)))
    def mix(self,R):
        H=defaultdict(F)
        for w,i in R:H[i]+=w
        if len(H)==1:
            i,w=next(iter(H.items()));assert w==1;return i
        return self.intern(('mix',tuple(sorted(H.items()))))
    def evaluate(self,D,policy):
        V={}
        for c in D.order:
            n=D.nodes[c];a=D.resolve(c,policy.get(n.tag,D.audit.default));R=[]
            for b in n.menu[a]:
                I=tuple(self.literal(p)if isinstance(p,bytes)else V[p.config]for p in b.parts)
                R.append((b.weight,self.concat(I)))
            V[c]=self.mix(R)
        return V

class SplitObserver:
    """One exact multi-event transfer yields STOP at p and all p+byte
    cylinders. Only bytes in actual union literal support are needed."""
    def __init__(self,p,alphabet):
        self.p=bytes(p);self.A=tuple(alphabet);self.stop=len(p);self.dead=len(p)+1;self.child={x:len(p)+2+i for i,x in enumerate(self.A)}
        self.N=len(p)+len(self.A)+2;self.identity=tuple(((j,F(1)),)for j in range(self.N));self.cache={}
    def literal(self,b):
        if b in self.cache:return self.cache[b]
        M=[]
        for s in range(self.N):
            x=s
            for y in b:
                if x>=self.dead:continue
                if x==self.stop:x=self.child.get(y,self.dead)
                elif y==self.p[x]:x+=1
                else:x=self.dead
            M.append(((x,F(1)),))
        z=tuple(M);self.cache[b]=z;return z
    def split(self,M):
        D=dict(M[0]);return D.get(self.stop,F(0)),{x:D.get(j,F(0))for x,j in self.child.items()}

def alphabet(D):return tuple(sorted({x for n in D.nodes.values()for r in n.menu.values()for b in r for p in b.parts if isinstance(p,bytes)for x in p}))

def compare(D,c,A,B,max_prefixes=None,stop_when_positive=False,structural=True):
    """Exact TV interval for two proper finite recursive string laws on
    actual fixed input. Concrete disjoint event witness for lower bound.
    Whole input-domain equivalence not asserted."""
    E=Expressions();stats=Counter()
    if structural:
        U=E.evaluate(D,A);V=E.evaluate(D,B);stats['expression_nodes']=len(E.values)
        if U[c]==V[c]:return dict(status='exact',lower=F(0),upper=F(0),witness=(),stats=dict(stats),mode='structural')
    C=alphabet(D);cells={('prefix',b''):(F(1),F(1))};Q=[];lo=F(0);hi=F(1)
    def put(p,a,b):
        if a and b:
            # Maximum possible tightening per logical dense matrix footprint,
            # not estimated wall clock or invented expected gain.
            cost=max(1,len(D.nodes))*(len(p)+len(C)+2)**2
            heappush(Q,(-min(a,b)/cost,p,a,b))
    put(b'',F(1),F(1))
    while Q and hi>lo and not(stop_when_positive and lo>0):
        if max_prefixes is not None and stats['expanded_prefixes']>=max_prefixes:break
        _,p,a,b=heappop(Q);del cells['prefix',p];lo-=abs(a-b)/2;hi-=(a+b)/2
        O=SplitObserver(p,C);X=exact(D,O,A);Y=exact(D,O,B)
        stats.update(X[3]);stats.update(Y[3]);stats['expanded_prefixes']+=1
        x,P=O.split(X[0][c]);y,R=O.split(Y[0][c]);assert x+sum(P.values())==a and y+sum(R.values())==b
        if x or y:
            cells['stop',p]=x,y;d=abs(x-y)/2;lo+=d;hi+=d
        for k in C:
            x=P[k];y=R[k]
            if not(x or y):continue
            w=p+bytes((k,));cells['prefix',w]=x,y;d=abs(x-y)/2;lo+=d
            hi+=(x+y)/2 if x and y else d;put(w,x,y)
        assert 0<=lo<=hi<=1
    witness=tuple(sorted((kind,p)for (kind,p),(a,b)in cells.items()if a>b))
    assert sum(a-b for e,(a,b)in cells.items()if e in witness)==lo and sum(a for a,b in cells.values())==sum(b for a,b in cells.values())==1
    return dict(status='exact'if lo==hi else 'bounded',lower=lo,upper=hi,witness=witness,stats=dict(stats),mode='prefix')

def robust_plan(discounts,costs,caps,epsilon,hypotheses,max_search=None):
    """Minimum finite cost plan for a *sufficient* worst-case ML bound.
    discounts[x][pair]=1-(certified TV lower)^2; independence and actual
    requested output observations required. No invented target prior."""
    X=len(discounts);assert X>0 and X==len(costs)==len(caps)and hypotheses>=2
    P=len(discounts[0]);assert P==hypotheses*(hypotheses-1)//2
    D=[tuple(map(F,x))for x in discounts];costs=tuple(map(F,costs));caps=tuple(caps)
    assert all(len(x)==P and all(0<=a<=1 for a in x)for x in D)and all(c>0 for c in costs)and all(isinstance(n,int)and n>=0 for n in caps)
    goal=(F(epsilon)/(hypotheses-1))**2;assert 0<goal<1
    R=[None]*(X+1);R[X]=(F(1),)*P
    for i in range(X-1,-1,-1):R[i]=tuple(a*b**caps[i]for a,b in zip(R[i+1],D[i]))
    best=None;arg=None;stats=Counter();unresolved=False
    def visit(i,c,Z,n):
        nonlocal best,arg,unresolved
        if max_search is not None and stats['nodes']>=max_search:unresolved=True;return
        stats['nodes']+=1
        if best is not None and c>=best:stats['price_prunes']+=1;return
        if all(x<=goal for x in Z):best=c;arg=n+(0,)*(X-i);return
        if i==X or any(a*b>goal for a,b in zip(Z,R[i])):stats['support_prunes']+=1;return
        for j in range(caps[i]+1):visit(i+1,c+j*costs[i],tuple(a*b**j for a,b in zip(Z,D[i])),n+(j,))
    visit(0,F(0),(F(1),)*P,())
    return dict(status='unresolved'if unresolved else 'exact',cost=best,repeats=arg,goal=goal,stats=dict(stats))
