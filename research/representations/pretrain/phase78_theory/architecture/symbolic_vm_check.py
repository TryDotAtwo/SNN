"""Exact symbolic LVM equivalence, finite-alphabet collisions and
semantic capture/root projection. All constructed programs, no corpus."""
from symbolic_vm import *
from latent_hazard import HModel,HMenu,HA,HOnline,MicroChart
from program_cut import ProgramMatcher
from itertools import permutations,product
from time import perf_counter
import json
t0=perf_counter()
# Formal nonzero alternating word sum vanishes under every binary
# substitution of three variables: finite alphabet injection unavailable.
T={}
for p in permutations(range(3)):
 inv=sum(p[i]>p[j]for i in range(3)for j in range(i+1,3))
 T[(),tuple(var(i)for i in p)]=F((-1)**inv)
A=bit(0)|bit(1);B=A|bit(2)
G=Gram(T,A,Meter());assert G.value()==0 and direct(T,A,Meter())is None
G3=Gram(T,B,Meter());z=G3.value();assert z>0
p,w,d=G3.witness();assert evaluate(T,p,B)[w]==d
# General unary-mask and equality factor Gram vs exhaustive finite
# assignments, including pinned conditional expectations.
T={
 (((0,bit(0)|bit(1)),), (var(0),var(1),2)):F(3,5),
 (((1,bit(1)|bit(2)),), (var(1),var(2),2)):F(-2,3),
 (((2,bit(0)),), (var(0),0,2)):F(7,11),
 ((),(var(2),var(2),2)):F(-1,7),
 ((),(var(1),)):F(1,9),
 ((),(1,)):F(-1,9)}
G=Gram(T,B,Meter())
def brute(pins):
 V=G.V;U=tuple(i for i in V if i not in pins);z=F(0)
 for a in product(tuple(mask_values(B)),repeat=len(U)):
  p=dict(pins);p.update(zip(U,a));D=evaluate(T,p,B);z+=sum(v*v for v in D.values())
 return z/3**len(U)
for p in ({},{0:1},{1:2,2:0},{0:2,1:2,2:2}):assert G.value(p)==brute(p)
q,w,d=G.witness();assert evaluate(T,q,B)[w]==d
# Different raw control graph and a redundant literal row split.
P=Program(3,1,0,4,(0,),9,(0,),{
 (0,DEFAULT):((Ins(READ_F,0,1),1),),
 (1,DEFAULT):((Ins(LAST,0,2),1),),
 (2,DEFAULT):((Ins(HALT),1),)})
Q=Program(4,1,0,5,(0,),9,(0,),{
 (0,DEFAULT):((Ins(JUMP,0,1),1),),
 (1,DEFAULT):((Ins(READ_F,0,2),1),),
 (2,DEFAULT):((Ins(LAST,0,3),1),),
 (2,7):((Ins(EMIT,7,3),1),),
 (3,DEFAULT):((Ins(HALT),1),)})
eq=compare(P,0,Q,0,route="gram");assert eq["status"]=="equivalent"and eq["length_bounds"]==(1,)
R=Q.changed({**Q.rows,(2,7):((Ins(EMIT,8,3),1),)})
neq=compare(P,0,R,0,route="gram")
assert neq["status"]=="different"and neq["inputs"]==(b"\x07",)
# Stochastic literal split equality and independent hybrid/profile
# paths, no reliance on deterministic graph isomorphism.
S=Program(3,1,1,3,(0,),0,(0,),{
 (0,DEFAULT):((Ins(READ_F,0,1),2),),
 (1,DEFAULT):((Ins(LAST,0,2),1),(Ins(EMIT,0,2),1)),
 (2,DEFAULT):((Ins(HALT),2),)})
D=S.changed({**S.rows,(1,0):((Ins(EMIT,0,2),2),)})
he=compare(S,0,D,0,route="gram")
pe=compare(S,0,D,0,route="gram",length_mode="profiles",compress=False)
assert he["status"]==pe["status"]=="equivalent"and he["profiles_total"]==1 and pe["profiles_total"]==2
# End-seek can distinguish first/last beyond one byte; exact finite
# profile from actual static read count, no declared word length.
E=Program(4,1,0,4,(0,),9,(0,),{
 (0,DEFAULT):((Ins(SEEK_B,0,1),1),),
 (1,DEFAULT):((Ins(READ_B,0,2),1),),
 (2,DEFAULT):((Ins(LAST,0,3),1),),
 (3,DEFAULT):((Ins(HALT),1),)})
tail=compare(P,0,E,0,route="gram");assert tail["status"]=="different"and len(tail["inputs"][0])==2
assert compare(P,0,Q,0,meter=Meter({"profiles":0}))["status"]=="unresolved"
V=Program(1,1,0,1,(1,),0,(0,),{(0,DEFAULT):((Ins(EMIT,0,0),1),)})
assert compare(V,0,V,0)["status"]=="unavailable"
# Actual two equivalent native roots, both syntactically READ three
# slots but only third influences output. Merge semantic root despite
# different control graph, then delete dead captures with virtual EOF.
rows={}
for b in (0,5):
 for j in range(3):rows[b+j,DEFAULT]=((Ins(READ_F,j,b+j+1),1),)
 rows[b+3,DEFAULT]=((Ins(LAST,0,b+4),1),)
 rows[b+4,DEFAULT]=((Ins(HALT),1),)
rows[8,7]=((Ins(EMIT,7,9),1),)
P=Program(10,3,0,5,(0,0,0),9,(0,5),rows)
M=HModel(4,3,2,(0,1),{
 (0,b""):((HA(1,1,0),4),),
 (1,b""):((HA(2,1,1),4),),
 (2,b""):((HA(3,1,2),4),),
 (3,b""):((HA(0,3,0,0,1,1,1),2),(HA(0,3,0,0,1,2,1),2))},())
X,Q,proof=merge_equiv_roots(M,P,0,1,route="gram")
assert proof["status"]=="equivalent"and len(Q.roots)==1 and Q.K==5
Y,R,arity=compact_semantic_slots(X,Q,route="gram")
assert arity["status"]=="exact"and arity["dead"]==(0,1)and arity["essential"]==(2,)
assert R.R==2 and arity["virtual_empty_slot"]==1
# Same observable raw law from whole decoder. Code charge actual.
w=bytes((1,2,7,7,2,1,8,8,7,3,5));B0=lambda h,c:F(1,256)
Z=HOnline(M,B0,P.bank()).feed(w)
assert HOnline(X,B0,Q.bank()).feed(w)==Z and HOnline(Y,B0,R.bank()).feed(w)==Z
A=MicroChart(HMenu(Y),w,B0,R.bank(),native_matcher=ProgramMatcher(R))
assert A.value(Y.rows,Y.gates,{})/256**len(w)==Z
# Actual structural profile obstruction removed: 12 syntactically
# read prefix-only inputs, first11 overwritten before any use.
n=12;rr={(i,DEFAULT):((Ins(READ_F,i,i+1),1),)for i in range(n)}
rr[n,DEFAULT]=((Ins(LAST,0,n+1),1),);rr[n+1,DEFAULT]=((Ins(HALT),1),)
ZP=Program(n+2,n,0,n+2,(0,)*n,0,(0,),rr)
B=tuple(b""if i==0 else i for i in range(n))
hy=compare(ZP,0,ZP,0,bindings_Q=B,route="gram",meter=Meter({"profiles":1}))
pr=compare(ZP,0,ZP,0,bindings_Q=B,route="gram",length_mode="profiles",meter=Meter({"profiles":1}))
assert hy["status"]=="equivalent"and hy["profiles_total"]==1 and hy["concrete_profiles"]==2**n
assert pr["status"]=="unresolved"and pr["profiles_total"]==2**n
print(json.dumps(dict(hybrid_profile_count=hy["profiles_total"],explicit_profile_count=hy["concrete_profiles"],hybrid_counts=hy["counts"],finite_collision_binary="0",finite_collision_ternary=str(z),equivalence_profiles=eq["checked"],equivalence_stats=eq["stats"],different_witness=neq["inputs"][0].hex(),tail_witness=tail["inputs"][0].hex(),root_merge_profiles=proof["checked"],semantic_profile_counts=arity["counts"]["profiles"],dead=arity["dead"],essential=arity["essential"],old_cp=len(M.pack())+len(P.pack()),merged_cp=len(X.pack())+len(Q.pack()),semantic_compact_cp=len(Y.pack())+len(R.pack()),old_slots=P.R,new_slots=R.R,live_raw_slots=len(arity["kept_map"]),seconds=perf_counter()-t0)))
