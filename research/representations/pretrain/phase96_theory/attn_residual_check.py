"""Source-only reserve calibration, dynamic coreset and memory lower controls."""
from attn_residual import *
from time import perf_counter
import json
t0=perf_counter()
B=(F(1,3),F(2,3));r=F(3)
C=((F(2),Z),scale(B,7),(Z,Z),(Z,O))
T=calibrated(B,len(C),lambda n:episode_probe(B,r,C,n))
assert T["active"]and T["ratios"]==tuple(scale(x,1/r)for x in C)and T["probe_count"]==9
N=calibrated(B,2,lambda n:episode_probe(B,1,(B,scale(B,4)),n))
assert not N["active"]and N["ratios"]is None
J={"a":(O,Z),"b":scale(B,3),"c":(Z,O),"d":(O,Z),"n":B,"zero":(Z,Z)}
K={k:scale(v,2)for k,v in J.items()};K["d"]=scale(J["d"],3);K["n"]=scale(B,9)
E=((B,1,2,("a","b")),(B,3,6,("b","c")),(B,1,3,("d",)),(B,1,7,("n","zero")),((F(1,2),F(1,2)),2,8,("zero",)))
G=gauge(E,J,K);assert G["equivalent"]and G["gauges"]==(((0,1),F(2)),((2,),F(3)))and G["inactive"]==(3,4)
K1=K.copy();K1["b"]=scale(J["b"],3);bad=gauge(E,J,K1);assert not bad["equivalent"] and bad["witness"][2]!=bad["witness"][3]
# Aggregate projective equality alone insufficient. Two nonparallel
# admissible future probes calibrate actual mass if needed.
B0=(F(1,2),F(1,2));S=scale(B0,1);U=scale(B0,3)
assert exact_mass_equal(B0,1,S,U)["equal"]
assert not exact_mass_equal(B0,1,S,U,((O,Z),(Z,O)))["equal"]
# Position kernel with one query and same donor output direction has
# arbitrary chronological observable rank; actual future offsets isolate.
ages=tuple(range(12));offsets,Iso=isolated_ages(ages)
for i,t in enumerate(offsets):
 n=tuple(j==i for j in range(len(ages)));m=sum(F(w)*int(age_power_two(a+t))for w,a in zip(n,ages))
 assert law(B0,1,(Z,m))[1]==F(3,4)and law(B0,1,(Z,Z))[1]==F(1,2)
# Signed quotient update may be needed even when full bank positive.
I=((1,0),(0,1));SW=((0,1),(1,0))
A=Bank(2,2,I,{97:SW},{b"x":(1,2),b"y":(2,1)},{b"q":(1,B0,((1,1),(1,2)))},B0)
assert Bank.read(A.cp).cp==A.cp
G0=Engine(A);assert G0.obs.R==2 and not G0.obs.positive
f=G0.empty(0);z=G0.empty(1)
for c,bs in ((97,((b"x",2),)),(98,((b"y",3),)),(97,())):
 f=G0.next(f,c,bs,route="full")["state"];z=G0.next(z,c,bs,route="residual")["state"]
 assert G0.predict(f,b"q")==G0.predict(z,b"q")
 assert G0.signature(f)==z.data
assert G0.next(G0.empty(),97,((b"x",1),),positive_only=True)["state"].kind!=1
# Actual dense/high-dimensional state vs positive old-descriptor core.
D=20;I=tuple(tuple(int(i==j)for j in range(D))for i in range(D));shift=tuple(tuple(int(j==(i+1)%D)for j in range(D))for i in range(D))
u0=(1,)*D;v0=tuple(1+i%3 for i in range(D));w0=plus(u0,v0)
Q={str(i).encode():(1,B0,((0,)*D,tuple(int(j==i)for j in range(D))))for i in range(D)}
H=Bank(D,2,I,{97:shift},{b"A":u0,b"B":v0,b"C":w0},Q,B0);assert Bank.read(H.cp).cp==H.cp
he=Meter();E0=Engine(H,he);bs=((b"A",3),(b"B",5),(b"C",7))
raw=E0.next(E0.empty(),98,bs,route="raw_atoms",query=b"0")
core=E0.next(E0.empty(),98,bs,route="atoms",query=b"0")
auto=E0.next(E0.empty(),98,bs,query=b"0")
full=E0.next(E0.empty(0),98,bs,route="full",query=b"0")
obs=E0.next(E0.empty(1),98,bs,route="residual",query=b"0")
assert len(raw["state"].data)==3 and len(core["state"].data)<=2
assert core["bytes"]<raw["bytes"] and auto["bytes"]<=core["bytes"]<full["bytes"]
for J0 in (raw,core,auto,full,obs):
 S0=State.read(J0["state"].pack(),H,E0.obs);assert S0==J0["state"] and E0.signature(S0)==E0.signature(full["state"])
 for q in H.queries:assert E0.predict(S0,q)==E0.predict(full["state"],q)
# Actual query work cap may favor full vector over shorter old recipe.
fast=E0.next(E0.empty(),98,bs,query=b"0",work_cap=1)
assert fast["status"]=="exact"and fast["state"].kind in (0,1)and fast["bytes"]>=auto["bytes"]
assert E0.next(E0.empty(),98,bs,memory_cap=1)["status"]=="unavailable"
# Common causal updates noncommuting not required for theorem; actual
# repeated shift evolves donor age/state while multiplicities at births vary.
a=auto["state"];f=full["state"];history=[]
for i in range(12):
 c=97 if i%2 else 98;bs=((b"A",i+1),)if i%4==0 else ()
 q=str(i%D).encode()
 x=E0.next(a,c,bs,query=q);a=x["state"];f=E0.next(f,c,bs,route="full")["state"]
 assert E0.signature(a)==E0.signature(f)
 for k in H.queries:assert E0.predict(a,k)==E0.predict(f,k)
 history.append((x["route"],x["bytes"]))
# If coreset cap refuses, retain an exact current alternative.
ER=Engine(H,Meter({"coreset_elimination_cells":0}))
rr=ER.next(ER.empty(),98,((b"A",3),(b"B",5),(b"C",7)))
assert rr["status"]=="exact"
assert ER.signature(rr["state"])==E0.signature(full["state"])
# Observable invisible directions: positive coreset may forget them,
# but common updates preserve every future active raw probability.
I3=((1,0,0),(0,1,0),(0,0,1));M3=((2,0,0),(0,1,1),(0,0,1))
F0=Bank(3,2,I3,{97:M3},{b"a":(1,0,0),b"b":(1,1,0),b"z":(0,0,1)},
 {b"q":(1,B0,((0,0,0),(1,0,0))),b"neutral":(1,B0,((1,2,3),(1,2,3)))},B0)
F1=Engine(F0);assert F1.obs.R==1
co=F1.next(F1.empty(),98,((b"a",2),(b"b",3),(b"z",11)),route="atoms")["state"]
fu=F1.next(F1.empty(0),98,((b"a",2),(b"b",3),(b"z",11)),route="full")["state"]
assert len(co.data)==1 and F1.full(co)!=F1.full(fu) and F1.signature(co)==F1.signature(fu)
for c in (97,97,98,97):
 co=F1.next(co,c,route="atoms")["state"];fu=F1.next(fu,c,route="full")["state"]
 assert F1.predict(co,b"q")==F1.predict(fu,b"q") and F1.predict(co,b"neutral")==B0
# Future-safe approximate positive feature state. Actual rational wire
# contains approximate values and explicit error band (not b physical bits).
V=(F((1<<120)+37,(1<<119)+13),F((1<<100)+3,(1<<100)+7))
PR=precision_menu(V,(4,5,8,16),max_nll_factor=F(17,16));assert PR is not None
vv,BB=precision_read(PR["wire"],2);assert vv==PR["state"]and BB==PR["band"]
assert PR["ratio"]<=F(17,16)and PR["bytes"]<len(b"PAQ1"+rat(O)+rat(O)+vwire(V))
v=V;h=vv
for c,bs in ((97,((b"x",7),)),(98,()),(97,((b"y",3),))):
 v=matvec(A.update(c),v);h=matvec(A.update(c),h)
 for k,w in bs:v=plus(v,scale(A.birth(k),w));h=plus(h,scale(A.birth(k),w))
 lo,hi=BB;assert all(lo*x<=y<=hi*x for x,y in zip(v,h))
 p=A.predict(b"q",v);q=A.predict(b"q",h);assert all(lo/hi<=y/x<=hi/lo for x,y in zip(p,q))
 assert sum(abs(x-y)for x,y in zip(p,q))/2<=law_band(BB)["tv_upper"]
# Arbitrary *fixed* observed position multiplicity profiles: exact
# equality becomes affine constraints, not the independent probes.
D0={"a":(Z,O),"b":scale(B0,2)}
def ep(B,r,ns,J):
 p=episode_probe(B,r,tuple(J[k]for k in ("a","b")),ns)
 return B,r,dict(zip(("a","b"),ns)),p
D1=Design(("a","b"),2,tuple(ep(B0,1,n,D0)for n in ((1,0),(2,0),(1,1),(0,1))))
assert D1.unique(D0)["status"]=="unique"
D2=Design(("a","b"),2,(ep(B0,1,(1,1),D0),))
D2C=D2.unique(D0);assert D2C["status"]=="ambiguous"and D2C["candidate"]!=D0 and D2.satisfies(D2C["candidate"])
# Rank-deficient affine design may still uniquely identify the true
# nonnegative zero face (two distinct actual reserve laws force sum0).
ZZ={"a":(Z,Z),"b":(Z,Z)}
D3=Design(("a","b"),2,(ep(B0,1,(1,1),ZZ),ep(B,1,(1,1),ZZ)))
R3=D3.unique(ZZ);assert R3["status"]=="unique"and R3["zero_projection_rank"]<4
assert D3.unique(ZZ,Meter({"design_subsets":0}))["status"]=="unresolved"
print(json.dumps(dict(calibration_probes=T["probe_count"],gauges=[(list(e),str(w))for e,w in G["gauges"]],age_rank=len(Iso),age_witness_offsets=offsets,signed_positive=G0.obs.positive,model_bytes=len(H.cp),obs_rank=E0.obs.R,raw_atoms=raw["bytes"],reduced_atoms=core["bytes"],full_state=full["bytes"],residual_state=obs["bytes"],auto_route=auto["route"],fast_route=fast["route"],fast_bytes=fast["bytes"],history=history,coreset_counts=dict(he.count),approx_exact_bytes=len(b"PAQ1"+rat(O)+rat(O)+vwire(V)),approx_bytes=PR["bytes"],approx_bits=PR["significant_bits"],approx_ratio=str(PR["ratio"]),arbitrary_schedule_status=D2C['status'],zero_face_status=R3['status'],zero_face_rank=R3['zero_projection_rank'],seconds=perf_counter()-t0)))
