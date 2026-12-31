from behavior_quotient import *
from random import Random
from time import perf_counter
from resource import getrusage,RUSAGE_SELF
import json
t=perf_counter()
# General asymmetric composite DAG; arbitrary operation choices and
# observational projection different from full intermediate payload.
D=DAG(tuple(tuple(range(4))for _ in range(4)))
c0=D.constant((0,0));c1=D.constant((1,1))
def op(p,a):
 x,y=a;k=p[0]
 return ((x[0]*(k%2+1)+y[0]+k%2)%3,(x[1]*7+y[1]*3+k)%17)
u=D.node('op',(0,),(c0,c1),op)
v=D.node('op',(1,),(u,u),op) # tied repeated child slots
w=D.node('op',(2,),(u,c1),op)
z=D.node('op',(0,),(v,w),op)
r=D.node('op',(3,),(z,u),op)
O=(Observation(v,lambda x:F(x[0]+1,4)),Observation(w,lambda x:F(3-x[0],4)),Observation(r,lambda x:F(x[0]+1,4)),Observation(z,lambda x:F(3-x[0],4)))
# One global validity + physically factorized fee; participating original
# parameter IDs must stay distinct even when behavior same.
R=Restriction((0,2),frozenset((i,j)for i,j in product(range(4),repeat=2)if i!=j))
CF=CostFactor((1,2),{(i,j):1+int(i==j)for i,j in product(range(4),repeat=2)})
C=((1,0,2,1),(0,1,2,3),(2,1,0,1),(0,1,1,2));base=2
Q=Quotient(D,O,restrictions=(R,),code_factors=(CF,));tc=0
def fee(a):return base+sum(C[j][x]for j,x in enumerate(a))+CF.fees[a[1],a[2]]
all0=[]
for a in product(range(4),repeat=4):
 if Q.allowed(a):
  q=D.direct(a,O);assert Q.evaluate(a)==q;all0.append((a,q,fee(a)));tc+=1
 else:assert Q.evaluate(a)is None
W=(3,5,7,11);R0=tuple((lambda s:lambda q:s*int(q>=F(1,2)))(w)for w in W)
best=max(sum(f(x)for f,x in zip(R0,q))-2*c for a,q,c in all0)
X=Q.max_reward(R0,costs=C,price=2,base_fee=base);assert X['upper']==best
a=X['assignment'];assert sum(f(x)for f,x in zip(R0,Q.evaluate(a)))-2*fee(a)==best
best=max(prod(q)/F(1<<(8*c))for a,q,c in all0)
Y=Q.max_likelihood(costs=C,base_fee=base);assert Y['upper']==best
cap=8;accept=tuple(lambda q:q>=F(1,2)for _ in O)
expected=Counter(c for a,q,c in all0 if c<=cap and all(f(x)for f,x in zip(accept,q)))
Z=Q.count_budget(cap,costs=C,base_fee=base,accept=accept);assert Z['counts']==dict(expected)
# Original branch masks split quotient groups without recompiling.
A0=(frozenset((0,1)),frozenset(range(4)),frozenset((2,3)),frozenset((1,3)))
AA=[(a,q,c)for a,q,c in all0 if all(x in m for x,m in zip(a,A0))]
x=Q.max_reward(R0,costs=C,price=2,base_fee=base,allowed=A0);assert x['upper']==max(sum(f(v)for f,v in zip(R0,q))-2*c for a,q,c in AA)
x=Q.count_budget(cap,costs=C,base_fee=base,accept=accept,allowed=A0);assert x['counts']==dict(Counter(c for a,q,c in AA if c<=cap and all(f(v)for f,v in zip(accept,q))))
# Arbitrary nonseparable actual byte codec: full observed-vector fibers
# and exact one-consumer score per fiber, preserve original counts.
def wire(a):return bytes(a)+b'x'*(sum(a)+2*int(a[0]==a[3]))
F0,ff=enumerate_fibers(Q,wire,budget=12);assert ff['complete']
ref=defaultdict(list)
for a,q,c in all0:
 w=wire(a)
 if len(w)<=12:ref[q].append((len(w),w,a))
assert set(F0)==set(ref)and all(F0[q]['best']==min(v)and F0[q]['count']==len(v)and dict(F0[q]['by_bytes'])==dict(Counter(z[0]for z in v))for q,v in ref.items())
BC=BehaviorCache();bf,m=exact_fiber_select(F0,lambda q:prod(q),'constructed fixed context',0,BC)
assert bf[0][0]==max(prod(q)/F(1<<(8*z[0]))for q,v in ref.items()for z in v)and m['score_calls']==len(ref)
# Exact caps never fake optimum or zero support.
Xb=Q.max_reward(R0,costs=C,price=2,base_fee=base,ledger=Ledger(work=2));assert Xb['status']=='unresolved resource' and Xb['upper']>=X['upper']
Yb=Q.max_likelihood(costs=C,base_fee=base,ledger=Ledger(work=2));assert Yb['status']=='unresolved resource' and Yb['upper']>=Y['upper']
Zb=Q.count_budget(cap,costs=C,base_fee=base,accept=accept,ledger=Ledger(work=2));assert Zb['status']=='unresolved resource' and Zb['count_upper']>=sum(expected.values())
try:Quotient(D,O,ledger=Ledger(work=2))
except Refused:pass
else:raise AssertionError('compile cap')
# Large original candidate product with sparse adjacent dependency,
# equivalent raw parameter aliases; exact code-budget polynomial count.
n=30;D2=DAG(tuple(tuple((s,i)for s in (0,1)for i in range(4))for _ in range(n)))
O2=[]
V=[D2.node('param',(j,),(),lambda p,a:p[0])for j in range(n)]
for j in range(n-1):
 u=D2.node('opaque pair',(),(V[j],V[j+1]),lambda p,a:(a[0][0]==a[1][0],a[0][1],a[1][1]))
 O2.append(Observation(u,lambda z:z[0]))
# Conflicting endpoint support; independent site upper loses one unit.
O2.extend((Observation(V[0],lambda z:z[0]==0),Observation(V[-1],lambda z:z[0]==1)))
Q2=Quotient(D2,O2);assert Q2.meta['param_class_sizes']==(2,)*n
U=Q2.max_reward(tuple(lambda s:int(s)for _ in O2));assert U['upper']==n # n+1 root max, one contradiction
# For count, accept adjacent equal only, endpoints unconstrained.
C2=tuple((0,1,2,3)*2 for _ in range(n));cap=10;accept2=tuple(bool for _ in range(n-1))+(lambda q:True,lambda q:True)
P={0:1};R=Poly(cap)
for j in range(n):P=R.mul(P,{0:1,1:1,2:1,3:1})
expected={k:2*v for k,v in P.items()}
Z2=Q2.count_budget(cap,costs=C2,accept=accept2);assert Z2['counts']==expected
Zfull=Q2.count_budget(3*n,costs=C2,accept=accept2);assert sum(Zfull['counts'].values())==2*4**n
# Guarded observation factors: grammar chooses root without multiplexer.
D3=DAG(((0,1,2),(0,1),(0,1)))
a=D3.node('rootA',(1,),(),lambda p,c:p[0]);b=D3.node('rootB',(2,),(),lambda p,c:1-p[0])
O3=(Observation(a,lambda p,v:F(v+1,3)if p[0]in(0,2)else F(1),(0,)),
    Observation(b,lambda p,v:F(v+1,3)if p[0]==1 else F(1),(0,)))
Q3=Quotient(D3,O3);assert Q3.meta['param_class_sizes'][0]==2
G=tuple(product(range(3),range(2),range(2)))
for p in G:
 q=Q3.evaluate(p);assert q==D3.direct(p,O3)
 want=F(p[1]+1,3)if p[0]in(0,2)else F(2-p[2],3)
 assert prod(q)==want
assert Q3.max_likelihood()['upper']==max(prod(D3.direct(p,O3))for p in G)
O4=(Observation(a,lambda p,v:(p[0]in(0,2),bool(v)),(0,)),Observation(b,lambda p,v:(p[0]==1,bool(v)),(0,)))
Q4=Quotient(D3,O4);rr=(lambda z:int(z[0]and z[1]),)*2
assert Q4.max_reward(rr)['upper']==1
ok=(lambda z:not z[0]or z[1],)*2
assert sum(Q4.count_budget(0,accept=ok)['counts'].values())==sum(all(f(z)for f,z in zip(ok,D3.direct(p,O4)))for p in G)
print(json.dumps(dict(status='PASS',direct_assignments=tc,small=Q.meta,max_reward=X['upper'],max_likelihood=str(Y['upper']),budget_counts=Z['counts'],small_elimination=X['ledger'],large=Q2.meta,
 original_candidates=8**n,quotient_candidates=2**n,large_joint_upper=U['upper'],independent_upper=n+1,large_exact_consistent=2*4**n,large_budget_sum=sum(Z2['counts'].values()),large_elimination=U['ledger'],large_count_elimination=Z2['ledger'],
 fiber=ff,fiber_score=m,guard=Q3.meta,guard_assignments=len(G),seconds=perf_counter()-t,peak_RSS_KiB=getrusage(RUSAGE_SELF).ru_maxrss),indent=2))
