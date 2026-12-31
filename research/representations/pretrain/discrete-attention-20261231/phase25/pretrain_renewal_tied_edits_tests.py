"""Independent path oracle, poly/factored/contracted/choice checks."""
from renew_poly import *
from random import Random
import json
def oracle(n,E,x):
    # Literal path enumeration uses each original parallel edge independently.
    out=[[]for _ in range(n+1)]
    def direct(p):return sum((a*x**k*(1-x)**(len(p)-1-k)for k,a in enumerate(p)),F(0))
    for u,v,p in E:out[u].append((v,direct(p)))
    def dive(u,w):
        if u==n:return w
        return sum((dive(v,w*q)for v,q in out[u]),F(0))
    return dive(0,F(1))
def run():
    R=Random(7301);stats=Counter();grid=tuple(F(i,13)for i in range(14))
    for _ in range(160):
        n=R.randrange(1,8);E=[]
        for u in range(n):
            for v in range(u+1,n+1):
                if v==u+1 or R.randrange(3)==0:
                    for j in range(1+R.randrange(2)):
                        d=R.randrange(4);a=tuple(F(R.randrange(8),9)for i in range(d+1));E.append((u,v,a))
        B=Family(n,E,grid);D=Family(n,E,grid,'direct');P=Family(n,E,grid,'poly')
        m,e,log=contract(n,E,1<<20);z=paths(m,e)
        for x in grid:
            a=oracle(n,E,x)
            assert B.exact(x)==D.exact(x)==P.exact(x)==evaluate(z,x)==a
            stats['path_cells']+=1
        for i in range(len(grid)):
            for j in range(i,len(grid)):
                if R.randrange(8):continue
                lo,hi=B.bounds(grid[i],grid[j]);assert lo<=hi
                for q in grid[i:j+1]:
                    assert lo<=oracle(n,E,q)<=hi
                    stats['covered_points']+=1
        wire=[R.randrange(7)for x in grid];a=[oracle(n,E,x)/2**w for x,w in zip(grid,wire)]
        best,v,L=choose([B],grid,wire,R.randrange(len(grid)))
        assert best==max(range(len(grid)),key=lambda i:(a[i],-i)) and v==a[best]
        stats['code_choice']+=1
        stats['pruned_points']+=L['pruned_points']
        for k in ('poly','direct','one_use'):stats[k]+=B.log.get(k,0)
    # Variable draws skipped by an atom, including new support at prior x=0.
    # Two fallback draws give raw x^2, skip atom gives 2(1-x).
    E=[(0,1,affine(0,1)),(1,2,affine(0,1)),(0,2,affine(2,0))]
    f=Family(2,E,grid,'poly');assert all(f.exact(x)==x*x+2*(1-x)for x in grid)
    # Posterior expected one use alone is not enough: x^2 vs law with same first
    # derivative at x=1/2 but different finite gain. Two separate selected
    # transitions may be traversed in same renewal path.
    assert f.exact(F(1,2))==F(5,4)
    # Multiple fixed independent components share factored polynomial exactly.
    E=[(i,i+1,affine(0,F(i+1,10)))for i in range(9)]
    g=Family(9,E,grid);assert len(g.poly)==1 and next(iter(g.poly.values()))==9
    assert g.exact(F(3,4))==prod(F(i+1,10)*F(3,4)for i in range(9))
    # Hard symbolic overhead fallback: contraction fill > cap, original graph returned.
    E=[(0,1,affine(0,1)),(1,2,ONE),(1,3,ONE),(2,4,ONE),(3,4,ONE),(4,5,affine(1,0))]
    n,A,L=contract(5,E,0);assert L['contract_aborted'] and n==5 and A==E
    # Force small sweep to choose direct when full nonfactorable degree is large.
    E=[(i,i+1,affine(1,2))for i in range(20)]+[(0,20,ONE)]
    b=Family(20,E,[F(1,2)])
    assert b.log['direct']==1 and b.exact(F(1,2))==F(3,2)**20+1
    # Same first moment and derivative is not sufficient for finite tied update.
    # count success under x=1/2 always exactly one vs zero/two with equal weights.
    # Z_A=x(1-x)*4, Z_B=2x^2+2(1-x)^2, both Z=1 and slope 0 at half.
    a=canon((0,4,0));b=canon((2,0,2))
    assert evaluate(a,F(1,2))==evaluate(b,F(1,2))==1
    assert evaluate(a,F(3,4))==F(3,4) and evaluate(b,F(3,4))==F(5,4)
    return dict(stats)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
