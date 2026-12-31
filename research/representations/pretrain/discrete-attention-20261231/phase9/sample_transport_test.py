"""Independent exact max-flow with explicit tuples, plus all binary subsets, not a reranker benchmark."""
from fractions import Fraction as F
from itertools import combinations,product
from collections import defaultdict,deque
from math import prod
from sample_transport import cutstats,lepow,mink_cut
def maximum(P,Q,k):
    # Fractions on source→tuple, tuple→candidate and candidate→sink; reverse residual capacities.
    net=defaultdict(dict)
    def arc(a,b,c):net[a][b]=c;net[b][a]=F(0)
    S=('s',);T=('t',)
    for t in product(range(len(P)),repeat=k):
        n=('u',)+t;mass=prod(P[x] for x in t);arc(S,n,mass)
        for v in set(t):arc(n,('a',v),mass)
    for i,q in enumerate(Q):arc(('a',i),T,q)
    value=F(0)
    while True:
        todo=deque([S]);pred={S:None}
        while todo and T not in pred:
            a=todo.popleft()
            for b,c in net[a].items():
                if c and b not in pred:pred[b]=a;todo.append(b)
        if T not in pred:return value
        e=[];b=T
        while b!=S:
            a=pred[b];e.append((a,b));b=a
        t=min(net[a][b] for a,b in e);value+=t
        for a,b in e:net[a][b]-=t;net[b][a]+=t
def normalize(a):return [F(x,sum(a)) for x in a]
def run():
    n=0
    for seed in range(40):
        V=2+seed%3;P=normalize([1+(seed+i*i*7+i*3)%13 for i in range(V)]);Q=normalize([1+(3*seed+i*i*5+i*11)%17 for i in range(V)])
        allsets=[(sum(P[i] for i in s),sum(Q[i] for i in s)) for j in range(1,V) for s in combinations(range(V),j)]
        o=sorted(range(V),key=lambda i:Q[i]/P[i],reverse=True)
        cuts=[(sum(P[i] for i in o[:j]),sum(Q[i] for i in o[:j])) for j in range(1,V)]
        a=cutstats(cuts,(1,2,3));b=cutstats(allsets,(1,2,3));assert a==b
        for k,d in enumerate(a[1],1):assert 1-maximum(P,Q,k)==d;n+=1
        kp=a[0];assert all((1-p)**kp<=1-q for p,q in allsets) and (kp==1 or any((1-p)**(kp-1)>1-q for p,q in allsets))
    for k in (4,63,64,65,103,370,1200):
        a=F(17,23);b=a**k
        for delta in (F(-1,2*b.denominator**2),F(0),F(1,2*b.denominator**2)):
            assert lepow(a,k,b+delta)==(delta>=0)
    return dict(explicit_tuple_maxflow_cases=n,uniform_sorted_vs_all_sets_laws=40,large_power_near_ties=21)
if __name__=='__main__':print(run())
