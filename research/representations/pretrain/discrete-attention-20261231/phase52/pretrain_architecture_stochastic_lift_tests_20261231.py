from pretrain_architecture_stochastic_lift_20261231 import *

from itertools import product
from random import Random
import time,math
rng=Random(48);checks=0;st=time.perf_counter()
def law(a,b):return [F(x,sum(a)) for x in a]
# Exact lift including impossible original target group, and nontrivial STOP.
g=[0,0,1];A=[[[F(1,2),F(1,2),0],[F(1,4),0,F(1,4)],[0,F(1,2),0]], [[0,0,0],[F(1,8),F(1,8),0],[0,0,F(1,4)]]]
# Per-event subrows; STOP remains independent of fine target.
B=[[[F(1,3),F(1,3)],[F(1,4),F(1,4)]],[[F(1,6),0],[F(1,4),F(1,8)]]]
al=[F(1,2),F(1,2),0];bet=[F(1,3),F(2,3)]
init=initial_lift(al,bet,g);assert grouped(init,g,2)==bet;checks+=1
C=[[] for _ in A]
for i in range(3):
    v=lift_row(A,B,i,g)
    for x,r in enumerate(v):C[x].append(r);assert grouped(r,g,2)==B[x][g[i]];checks+=1
fa=[1-sum(sum(A[x][s]) for x in range(2)) for s in range(3)]
fb=[1-sum(sum(B[x][i]) for x in range(2)) for i in range(2)]
assert min(fa+fb)>=0
def advance(p,A):return [sum(p[i]*A[i][j] for i in range(len(p))) for j in range(len(p))]
for n in range(6):
    for seq in product(range(2),repeat=n):
        p=al;q=bet;r=init
        for x in seq:p=advance(p,A[x]);q=advance(q,B[x]);r=advance(r,C[x])
        assert grouped(r,g,2)==q
        assert sum(r[i]*fb[g[i]] for i in range(3))==sum(q[i]*fb[i] for i in range(2));checks+=2
# Same iid raw law, no d=1 static positive lift because terminal labels reset fine state.
AA={0:[[F(1,2),0],[F(1,2),0]],1:[[0,F(1,2)],[0,F(1,2)]]}
BB={0:[[F(1,2)]],1:[[F(1,2)]]}
assert not check_sim([F(1,2)]*2,AA,[0,0],[1],BB,[0],[[F(1,2)]*2],1,1);checks+=1
# Static overlapping H exact min-sum cover and dual.
H=[[F(1,2),F(1,2),0],[0,F(1,2),F(1,2)]]
r=[F(1,3),F(2,3),F(1,3)]
z=exact_cover_small(H,r,30);assert z['status']=='exact' and z['value']==F(4,3) and verify_cover(H,r,z['row'],[F(2),0,F(2)]);checks+=1
assert exact_cover_small(H,r,1)['status']=='unresolved';checks+=1
for _ in range(40):
    n=rng.randrange(2,5);L=rng.randrange(1,4);a=[F(rng.randrange(0,6),rng.randrange(1,8)) for i in range(n)]
    if not any(a):continue
    d,q=dyadic_envelope(a,L)
    want=max(min(F(1<<v,sum(1<<w for w in z))/a[i] for i,v in enumerate(z) if a[i]) for z in product(range(L+1),repeat=n))
    assert d==want;checks+=1
# Maximal coupling exact marginal and diagonal overlap.
for _ in range(50):
    g=[0,0,1,2];p=law([rng.randrange(1,5) for s in g],None);q=law([rng.randrange(1,5) for i in range(3)],None);J=max_joint(p,q,g)
    assert [sum(row) for row in J]==p and [sum(row[j] for row in J) for j in range(3)]==q
    assert sum(J[s][g[s]] for s in range(4))==sum(min(x,y) for x,y in zip(grouped(p,g,3),q));checks+=3
# Independently evaluate finite-menu Bellman for small positive factor model.
n=3;C=2;K=3;m=2;g=[0,0,1]
def cp(n):
    a=[65,66];Q=tuple(np.array([rng.randrange(0,4) for _ in range(math.prod(sh))],np.uint8).reshape(sh) for sh in model_shapes(K,n,C))
    return pack_model(a,n,C,Q,(2,2,2,2))
old=cp(n);new=cp(m);D=4;ref=ExactReference(old,D);q=Factor(new);p=ref.src
def kl(a,b):return sum(float(x)*math.log2(float(x/y)) for x,y in zip(a,b) if x)
v=np.zeros((n,m))
for h in range(D):
    z=np.zeros_like(v)
    for s in range(n):
        for i in range(m):
            x=kl(p.E[s],q.E[i])+sum(float(p.E[s][x])*kl(p.G[x],q.G[x]) for x in range(K))
            for o in range(C):
                y=kl(grouped(p.T[o][s],g,m),q.T[o][i])+sum(float(t)*v[j,g[j]] for j,t in enumerate(p.T[o][s]))
                J=max_joint(p.T[o][s],q.T[o][i],g)
                w=sum(float(J[j][k])*v[j,k] for j in range(n) for k in range(m))
                x+=float(ref.O[s][o])*min(y,w)
            z[s,i]=x
    v=z
det=kl(grouped(p.pi,g,m),q.pi)+sum(float(p.pi[s])*v[s,g[s]] for s in range(n))
J=max_joint(p.pi,q.pi,g);cou=sum(float(J[s][i])*v[s,i] for s in range(n) for i in range(m))
obs=min(det,cou);z=paired_certificate(ref,new,g)
lo,hi=map(float,z['path_kl_interval']);assert lo<=obs<=hi;checks+=1
# Enumerate complete category words of horizon D and exact raw probability.
E0=p.E;G0=p.G;T0=p.T;E1=q.E;G1=q.G;T1=q.T
def word(model,seq):
    x=model.pi
    for c in seq:x=[sum(x[s]*model.E[s][c]*model.G[c][o]*model.T[o][s][t] for s in range(model.n) for o in range(model.C)) for t in range(model.n)]
    return sum(x)
words=list(product(range(K),repeat=D));u=[word(p,x) for x in words];w=[word(q,x) for x in words];assert sum(u)==sum(w)==1;checks+=1
L,U=kl_int(u,w,1<<50,30);assert F(U,1<<50)<=z['path_kl_interval'][1];checks+=1
# Streaming portability across known and OOV raw bytes.
for cpb in (old,new):
    a=Factor(cpb)
    for raw in (65,88,66):
        l=a.law();assert len(l)==256 and sum(l)==1 and a.observe(raw)==l[raw];checks+=1
print(dict(checks=checks,wall=time.perf_counter()-st,paired_small_interval=(lo,hi),paired_small_numeric=obs,raw_KL_upper=float(F(U,1<<50))),flush=True)
