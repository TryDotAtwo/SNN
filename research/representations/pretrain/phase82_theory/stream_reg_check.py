"""Source-only exact stochastic register observer controls."""
from stream_reg import *
from time import perf_counter
import json
t0=perf_counter()
def single(init,update,finish,b=0):
 R=len(init);D=1<<b
 return Register(1,R,b,0,init,{(0,DEFAULT):((Rewrite(0,update),D),)},{0:((finish,D),)})
def check(P):
 assert Register.read(P.cp).cp==P.cp
A=97;B=98
# Input length Geom(stop1/2), every byte A.
W=Word((1,),(F(1,2),),((0,A,0,F(1,2)),))
HALF=Observer((1,),(1,),((F(1,2),),))
D=single((b"a",),((-1,-1),),(-1,));check(D)
# Even exponential output length collapses to finite deterministic map
# for actual regular prefix event aaaaa; N>=3.
R=solve(W,D,Observer.literal(b"a"*5,"prefix"),credit=True)
assert R["status"]=="exact" and R["route"]=="monoid" and R["value"]==F(1,8)
assert R["credit"]["source_byte",0,A,0]==4 and R["credit"]["source_stop",0]==1
assert sum(v for k,v in R["credit"].items()if k[0]=="program_step")==4
S=solve(W,D,Observer.literal(b"a"*8,"stop"))
assert S["status"]=="exact" and S["value"]==F(1,16)
T=solve(W,D,HALF,interval_horizon=8)
assert T["route"]=="interval" and T["demand"]["kind"]=="EDA"
truth=sum(F(1,1<<(n+1+(1<<n)))for n in range(9))
assert T["lower"]==truth and T["upper"]-T["lower"]==F(1,512)
# Explicitly bounded exact matrix arithmetic refusal preserves previous
# certified mass and untouched positive source survival.
M=Meter({"matrix_entry_bits":40});TJ=solve(W,D,HALF,M,interval_horizon=20)
assert TJ["status"]=="partial" and TJ["lower"]<=T["lower"] and TJ["upper"]>=T["lower"]
# Copyless transition but final output duplicates register: degree two
# lift, unbounded input support, exact rational continuum sum.
E=single((b"",),((-1,IN),),(-1,-1));check(E)
U=solve(W,E,HALF,credit=True)
assert U["status"]=="exact" and U["route"]=="polynomial" and U["degree"]==2 and U["value"]==F(4,7)
assert U["credit"]["source_byte",0,A,0]==F(1,7) and U["credit"]["source_stop",0]==1
# Copyful but bounded future-use: X appended, Y receives previous X.
# Output XY has degree profile (1,1)->(2,0) and remains bounded.
F0=single((b"",b""),((-1,IN),(-1,)),(-1,-2));check(F0)
G=Product(W,F0);assert demand_ambiguity(G)["status"]=="finite"
assert {m for q,m in demand_profiles(G)}=={(1,1),(2,0)}
V=solve(W,F0,HALF,credit=True,cache_limit=100)
assert V["status"]=="exact" and V["degree"]==2 and V["value"]==F(9,14)
# IDA linear repeated dependency, observer law still rational because
# X constant on all reachable runs. Unbounded syntactic use is NOT a
# decision that no exact observer-specific realization exists.
I=single((b"a",b""),((-1,),(-2,-1)),(-2,));check(I)
DI=demand_ambiguity(Product(W,I));assert DI["status"]=="unbounded_syntactic" and DI["kind"]=="IDA"
IR=solve(W,I,HALF,interval_horizon=6)
assert IR["status"]=="interval" and IR["lower"]<=F(2,3)<=IR["upper"]
# Source+stochastic program expectation counts.
H=Register(1,1,1,0,(b"",),{(0,DEFAULT):((Rewrite(0,((-1,A),)),1),(Rewrite(0,((-1,B),)),1))},{0:(((-1,),2),)});check(H)
O=Observer((1,),(1,),((F(1,2),),),{B:((F(1,4),),)})
J=solve(W,H,O,credit=True,cache_limit=100)
assert J["status"]=="exact" and J["value"]==F(8,13)
assert J["credit"]["program_step",(0,DEFAULT),Rewrite(0,((-1,A),))]==F(2,13)
assert J["credit"]["program_step",(0,DEFAULT),Rewrite(0,((-1,B),))]==F(1,13)
assert J["credit"]["source_byte",0,A,0]==F(3,13)
# Actual noncommuting two-state observer matrices; finite source exactly
# two independent bytes. Multiple stochastic producer branches & exits.
W2=Word((1,0,0),(0,0,1),((0,0,1,F(1,2)),(0,1,1,F(1,2)),(1,0,2,F(1,2)),(1,1,2,F(1,2))))
P=Register(1,2,1,0,(b"",b""),{(0,DEFAULT):((Rewrite(0,((IN,-1),(-2,))),1),(Rewrite(0,((-1,),(-2,IN))),1))},{0:(((-1,B,-2),1),((-2,-1),1))});check(P)
O2=Observer((F(2,3),F(1,3)),(F(1,3),F(2,3)),((F(1,2),F(1,2)),(0,F(1,4))),{1:((F(1,3),0),(F(1,2),F(1,2))),B:((0,F(1,3)),(F(1,2),0))})
Z=sum(p*O2.score(O2.word(x))/4 for w in product(range(2),repeat=2)for x,p in P.concrete(bytes(w)).items())
K=solve(W2,P,O2,credit=True,cache_limit=100)
assert K["status"]=="exact" and K["value"]==Z and K["degree"]==2
assert sum(v for k,v in K["credit"].items()if k[0]=="program_step")==2
assert sum(v for k,v in K["credit"].items()if k[0]=="program_final")==1
KI=solve(W2,P,O2,route="interval",interval_horizon=2)
assert KI["status"]=="exact" and KI["lower"]==KI["upper"]==Z
# Deterministic event route vs general polynomial route, independently.
L=Observer.literal(b"\x01b\x00","stop")
LM=solve(W2,P,L,credit=True);LP=solve(W2,P,L,credit=True,route="polynomial",cache_limit=100)
assert LM["status"]==LP["status"]=="exact" and LM["value"]==LP["value"] and LM["credit"]==LP["credit"]
# Zero observation-specific closure may be finite even unbounded syntax.
DZ=single((b"a",),((-1,-1),),(A,-1));Q=Observer((1,),(1,),((0,),))
Z0=solve(W,DZ,Q,route="polynomial",max_degree=2)
assert Z0["status"]=="exact" and Z0["value"]==0
# Actual stochastic downstream native register module reads every
# preceding output byte, emits one answer1 iff all survive fair draws.
Q0=Register(2,0,1,0,(),{
 (0,DEFAULT):((Rewrite(0,()),1),(Rewrite(1,()),1)),
 (1,DEFAULT):((Rewrite(1,()),2),)},
 {0:(((1,),2),),1:(((0,),2),)});check(Q0)
SER=Serial(W,E,Q0);SR=Serial.read(SER.cp);obs=Observer.literal(b"\1")
SC=SR.observe(obs,credit=True,cache_limit=100)
assert SC["status"]=="exact" and SC["observer_credit"] and SC["value"]==F(4,7)
assert SC["credit"]["consumer_step","consumer",(0,DEFAULT),Rewrite(0,())]==F(2,7)
assert SC["credit"]["consumer_final","consumer",0,(1,)]==1
assert SC["credit"]["source_byte",0,A,0]==F(1,7)
SI=Serial(W,D,Q0);SIR=SI.observe(obs,interval_horizon=8)
assert SIR["status"]=="interval" and SIR["lower"]==truth and SIR["upper"]-SIR["lower"]==F(1,512)
# Deterministic consumer always answer1, every intermediate byte read;
# exact raw event1 despite infinite true expected transition count.
Q1=Register(1,0,0,0,(),{(0,DEFAULT):((Rewrite(0,()),1),)},{0:(((1,),1),)});check(Q1)
S2=Serial(W,D,Q1);assert S2.observe(obs)["value"]==1
S2M=S2.observe(obs,credit=True)
assert S2M["status"]=="exact"and S2M["credit_status"]=="infinite"and S2M["value"]==1
assert S2M["infinite_counts"]==(("consumer_step","consumer",(0,DEFAULT),Rewrite(0,())),)
assert S2M["credit"]["consumer_final","consumer",0,(1,)]==1
# Marked initial literal register copies are consumer uses too.
EE=single((b"a",),((-1,IN),),(-1,-1))
SS=Serial(W,EE,Q0).observe(obs,credit=True,cache_limit=100)
assert SS["value"]==F(1,7)and SS["credit"]["consumer_step","consumer",(0,DEFAULT),Rewrite(0,())]==F(16,7)
# Exact first moment can diverge despite proper finite output a.s.
ML=expected_length(W,D);assert ML["status"]=="infinite"
ME=expected_length(W,E);assert ME["status"]=="finite"and ME["expected_length"]==2
MF=expected_length(W,F0);assert MF["status"]=="finite"and MF["expected_length"]==F(3,2)
MC=expected_length(W,D,Observer.literal(b"a"*8,"stop"))
assert MC["status"]=="finite"and MC["event_probability"]==F(1,16)and MC["weighted_length"]==F(1,2)and MC["expected_length"]==8
assert expected_length(W,D,Observer.literal(b"a"*5,"prefix"))["status"]=="infinite"
# Source geometric survival1/4 makes doubling expected length finite.
W3=Word((1,),(F(3,4),),((0,A,0,F(1,4)),))
assert expected_length(W3,D)["expected_length"]==F(3,2)
# General deterministic effective-map all-use moment: same unbounded
# producer copy but proper stronger source tail allows finite posterior.
DM=Serial(W3,D,Q1).observe(obs,credit=True)
assert DM["route"]=="monoid_marked"and DM["credit_status"]=="finite"and DM["value"]==1
assert DM["credit"]["consumer_step","consumer",(0,DEFAULT),Rewrite(0,())]==F(3,2)
# Compare full actual marked law to bounded-demand polynomial route.
SM=Serial(W,E,Q1).observe(obs,credit=True)
SP=Serial(W,E,Q1).observe(obs,credit=True,route="polynomial",cache_limit=100)
assert SM["value"]==SP["value"]and SM["credit"]==SP["credit"]
# Deterministic state-specific marks under conditional even length.
QP=Register(2,0,0,0,(),{(0,DEFAULT):((Rewrite(1,()),1),),(1,DEFAULT):((Rewrite(0,()),1),)},{0:(((1,),1),),1:(((0,),1),)})
DP=Serial(W3,D,QP).observe(obs,credit=True)
assert DP["value"]==F(1,4)and DP["credit_status"]=="finite"
assert DP["credit"]["consumer_step","consumer",(0,DEFAULT),Rewrite(1,())]==F(3,2)
assert DP["credit"]["consumer_step","consumer",(1,DEFAULT),Rewrite(0,())]==F(3,2)
# Distinct hidden actions merge to same effective map, but exact
# actual tied-row counts remain distinct and paid at each true use.
QA=Register(1,1,1,0,(b"",),{(0,DEFAULT):((Rewrite(0,((A,),)),1),(Rewrite(0,((B,),)),1))},{0:(((1,),2),)})
DA=Serial(W3,D,QA).observe(obs,credit=True)
assert DA["route"]=="monoid_marked"and DA["credit_status"]=="finite"and DA["value"]==1
assert DA["credit"]["consumer_step","consumer",(0,DEFAULT),Rewrite(0,((A,),))]==F(3,4)
assert DA["credit"]["consumer_step","consumer",(0,DEFAULT),Rewrite(0,((B,),))]==F(3,4)
print(json.dumps(dict(doubling_wire=len(D.cp),copyless_wire=len(E.cp),bounded_copyful_wire=len(F0.cp),stochastic_wire=len(H.cp),noncommuting_wire=len(P.cp),monoid_prefix=str(R["value"]),monoid_counts=R["counts"],weighted_repeat=str(U["value"]),weighted_counts=U["counts"],bounded_copyful=str(V["value"]),bounded_demand=V["demand"],unbounded_polynomial=DI,irrational_interval_residual=str(T["upper"]-T["lower"]),partial_horizon=TJ["processed_lengths"],stochastic=str(J["value"]),noncommuting=str(Z),partial_stop=str(LM["value"]),polynomial_states=K["counts"]["linear_states"],serial_cp=len(SER.cp),irrational_serial_cp=len(SI.cp),serial_consumer_count='2/7',serial_counts=SC['counts'],doubling_length_status=ML['status'],conditional_length_exact=str(MC['expected_length']),echo_expected_length=str(ME['expected_length']),deterministic_infinite=len(S2M['infinite_counts']),deterministic_finite_count='3/2',deterministic_conditional_parity='3/2+3/2',merged_hidden_counts='3/4+3/4',seconds=perf_counter()-t0)))
