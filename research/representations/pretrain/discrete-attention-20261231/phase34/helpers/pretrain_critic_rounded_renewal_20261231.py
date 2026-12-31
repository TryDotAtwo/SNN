"""Physical posterior mass adapter for typed renewal blocks.
Matches existing direct_blocks.py public block shapes, no corpus imports.
Ticket projection dependency is pretrain_critic_rounded_forward_20261231.
"""
from fractions import Fraction as F
from collections import defaultdict
from math import lcm
from random import Random
from itertools import product
try:
    from pretrain_critic_rounded_forward_20261231 import project,ints
except ImportError:
    project=ints=None

class SupportLimit(Exception):pass

def physical_coords(b):
    if b[0]=='G':
        _,g,r=b
        if g.reverse:return tuple(F(x)*F(h,g.Vden) for x,h in zip(r,g.V))
        return tuple(map(F,r))
    if b[0]=='T':
        _,t,u,c=b;return (F(c)*t.live(u),)
    assert b[0]=='S'
    _,f,end,p,c,q=b;return (F(c)*F(q),)

def restore(b,tickets):
    # Reconstruct coefficient state from physical masses; ticket sum need
    # not be 1. Zero blocks can be omitted after this projection.
    if b[0]=='G':
        _,g,_=b
        z=tuple(F(x)*F(g.Vden,h) for x,h in zip(tickets,g.V)) if g.reverse else tuple(map(F,tickets))
        return ('G',g,z)
    if b[0]=='T':
        _,t,u,_=b;h=t.live(u);assert h>0
        return ('T',t,u,F(tickets[0])/h)
    assert b[0]=='S'
    _,f,end,p,_,q=b;assert q>0
    return ('S',f,end,p,F(tickets[0])/q,q)

def physical_blocks(B,blocks):
    return (F(B),)+tuple(v for b in blocks for v in physical_coords(b))

def rounded_blocks(B,blocks,D):
    # Input is completed+merged unnormalized successor, never pre-emission
    # launch coefficients. Failure leaves caller's old state unchanged.
    v=physical_blocks(B,blocks);S=sum(v);K=sum(x>0 for x in v)
    assert S>0 and all(x>=0 for x in v)
    if K>D:raise SupportLimit((K,D))
    m,lam=project(ints(v),D)
    out=[];i=1
    for b in blocks:
        k=len(physical_coords(b));z=m[i:i+k];i+=k
        if any(z):out.append(restore(b,z))
    assert i==len(m)
    assert sum(physical_blocks(m[0],out))==D
    return m[0],out,D,lam,K

def normalized_graph(rows,e,D,V,reverse,marker):
    # rows[i]=[(raw byte, next state, weight int)] with common D.
    n=len(rows);h=tuple(map(F,V));assert min(h)>0
    assert all(e[i]+sum(w for y,j,w in R)==D for i,R in enumerate(rows))
    chk=[F(int(i==0)) for i in range(n)]
    for i,R in enumerate(rows):
        for y,j,w in R:chk[j]+=h[i]*F(w,D)
    assert tuple(chk)==h
    P=[defaultdict(F) for _ in rows]
    for i,R in enumerate(rows):
        for y,j,w in R:
            if reverse:P[j][y,i]+=h[i]*F(w,D)/h[j]
            else:P[i][y,j]+=F(w,D)
    for i in range(n):
        w=F(int(i==0))/h[i] if reverse else F(e[i],D)
        if w:P[i][marker,None]+=w
        assert sum(P[i].values())==1
    ini=tuple(h[i]*F(e[i],D) for i in range(n)) if reverse else tuple(F(int(i==0)) for i in range(n))
    assert sum(ini)==1
    return ini,tuple(dict(x) for x in P)

def solve_occupancy(rows,D):
    n=len(rows);A=[[F(int(i==j)) for j in range(n)]+[F(int(i==0))] for i in range(n)]
    for i,R in enumerate(rows):
        for _,j,w in R:A[j][i]-=F(w,D)
    for i in range(n):
        j=next(j for j in range(i,n) if A[j][i]);A[i],A[j]=A[j],A[i]
        z=A[i][i];A[i]=[x/z for x in A[i]]
        for j in range(n):
            if j!=i and A[j][i]:
                z=A[j][i];A[j]=[x-z*y for x,y in zip(A[j],A[i])]
    return tuple(x[-1] for x in A)

class ToyGraph:
    def __init__(self,R,e,D,h,reverse):
        self.rows=R;self.e=e;self.D=D;self.reverse=reverse
        self.Vden=lcm(*(x.denominator for x in h))
        self.V=tuple(int(x*self.Vden) for x in h)
    def step(self,r,y):
        z=[F(0)]*len(r)
        for i,R in enumerate(self.rows):
            for y1,j,w in R:
                if y1==y:
                    if self.reverse:z[i]+=w*r[j]
                    else:z[j]+=w*r[i]
        return tuple(z)

class ToyTrie:
    def __init__(self):
        # root has child 0 (terminal+continuation+deeper subtree)
        # and child 1 (terminal). Internal terminal flags abstract marker.
        self.ch=({0:1,1:2},{1:3},{},{})
        self.term=(F(0),F(1,5),F(1,5),F(1,5))
        self.cont=((),((F(2,5),'G'),),(),())
        self.total=(F(1),F(4,5),F(1,5),F(1,5))
    def live(self,i):return sum((self.total[j] for j in self.ch[i].values()),F(0))

def selftest():
    rng=Random(20261231);graph_checks=projection=renewal=0
    for _ in range(80):
        n=rng.randrange(1,6);D=1+2*n*3;R=[];E=[]
        for i in range(n):
            row=[(y,j,rng.randrange(1,4)) for y in (0,1) for j in range(n)]
            E.append(D-sum(w for _,_,w in row));R.append(row)
        h=solve_occupancy(R,D)
        for rev in (False,True):
            g=ToyGraph(R,E,D,h,rev);ini,P=normalized_graph(R,E,D,h,rev,2)
            r=tuple(F(rng.randrange(0,20),rng.randrange(1,8)) for i in range(n))
            b=('G',g,r);x=physical_coords(b);m=sum(x)
            z=defaultdict(F)
            for i,row in enumerate(P):
                for (y,j),w in row.items():z[y,j]+=x[i]*w
            for y in (0,1):
                r1=tuple(v/D for v in g.step(r,y));x1=physical_coords(('G',g,r1))
                assert tuple(z[y,j] for j in range(n))==x1
                graph_checks+=n
            assert z[2,None]==(F(r[0]) if rev else sum(r[i]*F(E[i],D) for i in range(n)))
            assert sum(z.values())==m;graph_checks+=2
            t=ToyTrie();c=F(rng.randrange(1,20),rng.randrange(1,8));q=F(4,9)
            blocks=[b,('T',t,1,c),('S',None,b'!',b'p',F(2),q)]
            B=F(3,7);v=physical_blocks(B,blocks);S=sum(v);K=sum(x>0 for x in v)
            B1,O,D1,lam,k=rounded_blocks(B,blocks,16)
            # Graph may be all-zero, hence removed. Keep a separate all-slot
            # vector for coordinate-wise validation from the exact projection.
            z0,_=project(ints(v),16);assert k==K and D1==16 and B1==z0[0]
            assert all(F(i,16)>=lam*j/S for i,j in zip(z0,v))
            assert sum(physical_blocks(B1,O))==16;projection+=len(v)

            # Build complete synthetic boundary/trie+graph renewal row system
            # (one tracer unit, proper raw law). Graph states 2..n+1, trie
            # strict node1, boundary0. Optional launch only from boundary.
            # Trit 2 is synthetic native completion marker; trie terminal
            # labels may differ from actual first-marker contract here.
            active=2+n;Kmat=[[[F(0)]*active for _ in range(active)] for y in range(3)]
            Kmat[0][0][0]+=F(1,4);Kmat[1][0][0]+=F(1,4)
            # launch trie with prior1/2: consumes raw root byte immediately.
            Kmat[0][0][0]+=F(1,2)*t.term[1];Kmat[1][0][0]+=F(1,2)*t.term[2]
            Kmat[0][0][1]+=F(1,2)*t.live(1)
            for j,w in enumerate(ini):Kmat[0][0][j+2]+=F(1,2)*F(2,5)*w
            Kmat[1][1][0]=1
            for i,row in enumerate(P):
                for (y,j),w in row.items():Kmat[y][i+2][0 if j is None else j+2]+=w
            assert all(sum(Kmat[y][i][j] for y in range(3) for j in range(active))==1 for i in range(active))
            for s in product(range(3),repeat=3):
                f=tuple(F(int(i==0)) for i in range(active));m=(16,)+(0,)*(active-1);L=lam=F(1)
                for y in s:
                    f=tuple(sum(f[i]*Kmat[y][i][j] for i in range(active)) for j in range(active))
                    if not sum(f):break
                    a=tuple(sum(m[i]*Kmat[y][i][j] for i in range(active)) for j in range(active))
                    U=sum(a);assert U>0;L*=U/16
                    assert L>=lam*sum(f);m,lam0=project(ints(a),16);lam*=lam0
                    assert all(L*F(z,16)>=lam*w for z,w in zip(m,f));renewal+=1
    # explicit support cap must not truncate/drop any coordinate
    try:rounded_blocks(F(1),[('S',None,b'!',b'',F(1),F(1))],1);assert False
    except SupportLimit:pass
    return dict(graph_cells=graph_checks,projection_cells=projection,renewal_steps=renewal,status='PASS')
if __name__=='__main__':
    import json
    print(json.dumps(selftest()))
