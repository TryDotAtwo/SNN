from pretrain_architecture_guard_quotient_20261231 import *
import sympy as sp
from time import perf_counter
import random,json,resource,math

def I(a,b=0,s=False):return Ineq(a,b,s)
def rule(guard,emitter,moves):return Rule(tuple(guard),Action(emitter,tuple(moves)))
def a(M,b):return Affine(M,b)
def orig(rules,v,x,y):
    G=[r.action for r in rules[v]if all(h.holds(x)for h in r.guard)]
    assert G and all(g==G[0]for g in G)
    w,A=G[0].moves[y];return w,A.apply(x),G[0].emitter

# Exact finite guard threshold, over continuous invariant.
D={0:((I((-1,)),),)}
R={0:[rule((I((1,),3,True),),0,((0,a(((1,),),(0,))),(0,a(((1,),),(1,))))),
      rule((I((-1,),-3),),1,((0,a(((1,),),(0,))),(0,a(((1,),),(1,)))))]}
t=perf_counter();Q=stable_refine(D,R,1);t0=perf_counter()-t
assert Q['status']=='exact'and len(Q['blocks'])==4
checks=0
for x in ((F(i,2),)for i in range(17)):
    c=classify(Q,0,x)
    for w in product(range(2),repeat=5):
        p=x;u=c;v=0
        for y in w:
            v,p,e=orig(R,v,p,y);assert Q['blocks'][u].action.emitter==e
            u=Q['transitions'][u][y];assert classify(Q,v,p)==u
            checks+=1
# Reset and swap create finite exact zero-support quotient; when u=0 and
# v positive, swapping changes guard, so one-step gate equivalence insufficient.
D2={0:((I((-1,0)),I((0,-1))),)}
M=((0,a(((0,1),(1,0)),(0,0))),(0,a(((0,0),(0,1)),(0,1))))
R2={0:[rule((I((1,0)),),0,M),rule((I((-1,0),0,True),),1,M)]}
Q2=stable_refine(D2,R2,2);assert Q2['status']=='exact'and len(Q2['blocks'])==4
for x in product(range(3),repeat=2):
    c=classify(Q2,0,x)
    for w in product(range(2),repeat=4):
        p=x;u=c;v=0
        for y in w:
            v,p,e=orig(R2,v,p,y);assert Q2['blocks'][u].action.emitter==e
            u=Q2['transitions'][u][y];assert classify(Q2,v,p)==u
            checks+=1
# Unbounded decrement-to-zero has infinitely many guard futures on
# nonnegative domain. Use saturation to preserve continuous domain:
# below1 reset0, at least1 subtract1; output distinguishes zero.
D3=D;idle=a(((1,),),(0,));zero=a(((0,),),(0,));dec=a(((1,),),(-1,))
R3={0:[rule((I((1,)),),0,((0,idle),(0,idle))),
       rule((I((-1,),0,True),I((1,),1,True)),1,((0,idle),(0,zero))),
       rule((I((-1,),-1),),1,((0,idle),(0,dec)))]}
Q3=stable_refine(D3,R3,1,max_blocks=10,max_rounds=12,max_fm_work=500000);assert Q3['status']=='unresolved'
bad=stable_refine(D,{0:[rule((),0,((0,dec),))]},1);assert bad['status']=='uncertified';checks+=2
# Exact all-byte finite compiled control with no retained counter:
X=(sp.Symbol('c0'),)
H={j:((sp.Integer(1),sp.Integer(2)),(sp.Integer(1),sp.Integer(2)))if b.action.emitter==0 else ((sp.Integer(2),sp.Integer(3)),(sp.Integer(1),sp.Integer(3)))for j,b in enumerate(Q['blocks'])}
A={j:tuple((Q['transitions'][j][y],M)for y,(v,M)in enumerate(b.action.moves))for j,b in enumerate(Q['blocks'])}
L=linear_quotient(H,A,1,X);assert all(not m['rows']for m in L['states'].values())
init=classify(Q,0,(F(0),));cp=pack_initial(L,init,());L,init,z=unpack_initial(cp)
for w in product(range(2),repeat=6):
    u=init;p=(F(0),);v=0
    for y in w:
        v,p2,e=orig(R,v,p,y);g=(F(1,2),F(1,2))if e==0 else(F(2,3),F(1,3));assert qlaw(L,u,())==g
        u,_=qstep(L,u,(),y);p=p2;checks+=1
# Arbitrary-degree rational readout with a removable hidden common factor
# vanishing at naive zero section. Each state needs one different
# scalar sum; swapping pairs transports the sufficient statistic.
X=sp.symbols('c0:4');a0,b,u,v=X
p=(a0+b+1)**3*u;d=((a0+b+1)**3+(a0+b+2)**2)*u
p2=(u+v+1)**3*a0;d2=((u+v+1)**3+(u+v+2)**2)*a0
heads={0:((p,d),(d-p,d)),1:((p2,d2),(d2-p2,d2))}
E=tuple(tuple(int(i==j)for j in range(4))for i in range(4));SW=tuple(E[j]for j in (2,3,0,1))
moves={0:((0,a(E,(1,0,0,0))),(1,a(SW,(0,0,0,0)))),1:((1,a(E,(0,0,1,0))),(0,a(SW,(0,0,0,0))))}
t=perf_counter();P=linear_quotient(heads,moves,4,X);tp=perf_counter()-t
assert [len(P['states'][j]['rows'])for j in (0,1)]==[1,1]
assert P['states'][0]['rows']==((F(1),F(1),F(0),F(0)),)and P['states'][1]['rows']==((F(0),F(0),F(1),F(1)),)
S=identity_rep(heads,moves,4,X);x0=(F(2),F(3),F(4),F(5));code=pack_initial(P,0,projected(P,0,x0));Pd,v0,z0=unpack_initial(code)
rng=random.Random(321226)
for k in range(8):
    x0=tuple(F(1+rng.randrange(7),1+rng.randrange(4))for _ in range(4))
    for w in product(range(2),repeat=5):
        v=0;q=projected(P,0,x0);z=x0
        for y in w:
            assert qlaw(P,v,q)==qlaw(Pd,v,q)==qlaw(S,v,z)
            v2,z2=qstep(S,v,z,y);v,q=qstep(P,v,q,y);z=z2;assert v==v2 and projected(P,v,z)==q
            checks+=1
x0=(F(2),F(3),F(4),F(5));p0=physical_proxy(S,0,x0,1024);p1=physical_proxy(P,0,projected(P,0,x0),1024)
C=select_rep(heads,moves,4,0,x0,1024,X);assert [s['mode']for s in C]==['projected']
# An additional output like c0+c1 at state0 but c0+c3 successor can
# force extra pullback rank, so observable direct dimension alone unsafe.
X2=sp.symbols('c0:2');m,n=X2
H2={0:((m+1,m+2),(sp.Integer(1),m+2)),1:((n+1,n+2),(sp.Integer(1),n+2))}
I2=a(((1,0),(0,1)),(0,0));M2={0:((1,I2),(0,I2)),1:((1,I2),(1,I2))}
P2=linear_quotient(H2,M2,2,X2);assert [len(P2['states'][j]['rows'])for j in (0,1)]==[2,1];checks+=1
E0={0:((sp.Integer(1),sp.Integer(2)),)*2,1:((sp.Integer(2),sp.Integer(3)),(sp.Integer(1),sp.Integer(3)))}
X0=(sp.Symbol('c0'),)
a0=compile_guarded(D,R,E0,1,0,(F(0),),16,{'max_blocks':10},X0);assert a0['mode']=='compiled_menu'
a1=compile_guarded(D3,R3,E0,1,0,(F(3),),16,{'max_blocks':3},X0);assert a1['mode']=='direct' and direct_law(R3,E0,X0,0,(F(3),))==(F(2,3),F(1,3)) and direct_step(R3,0,(F(3),),1)==(0,(F(2),))
checks+=2
print(json.dumps(dict(controls=checks,threshold_blocks=len(Q['blocks']),threshold_seconds=t0,threshold_stats=Q['stats'],
    threshold_solver=Q['solver'],threshold_rank0_code_bytes=len(cp),reset_swap_blocks=len(Q2['blocks']),reset_swap_stats=Q2['stats'],
    infinite_status=Q3['status'],infinite_stats=Q3['stats'],nonlinear_projection_compile_seconds=tp,
    nonlinear_identity=p0,nonlinear_reduced=p1,nonlinear_stats=P['stats'],rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source='constructed only')),flush=True)
