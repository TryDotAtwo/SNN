"""Constructed adaptive Pareto continuation bound controls, no data."""
from stream_bound import *
from time import perf_counter
import json
t0=perf_counter();A=97;B=98
def one(init,regs,final):
 return Register(1,len(init),0,0,init,{(0,DEFAULT):((Rewrite(0,regs),1),)},{0:((final,1),)})
W=Word((1,),(F(1,2),),((0,A,0,F(1,2)),))
D=one((b"a",),((-1,-1),),(-1,))
Q=Register(2,0,1,0,(),{(0,DEFAULT):((Rewrite(0,()),1),(Rewrite(1,()),1)),(1,DEFAULT):((Rewrite(1,()),2),)},{0:(((1,),2),),1:(((0,),2),)})
O=Pullback(Q,Observer.literal(b"\1"))
# Trim rejecting sink eliminates false norm-one; actual scalar
# event irrational, no attempt to produce an exact rational.
G=Product(W,D);T=Trim(O,producer_alphabet(G),G.me);assert T.K==1 and T.norm[A]==F(1,2)
U=Demand(G,T);assert U.A==(((1,0),),) # one live register use; unused literal norm group
tol=F(1,1<<30);cap={"matrix_entry_bits":40}
R=refine(W,D,O,rel_tol=tol,max_expansions=100,meter=Meter(cap))
S=refine(W,D,O,rel_tol=tol,max_expansions=100,meter=Meter(cap),mode="survival")
E=refine(W,D,O,rel_tol=tol,max_expansions=100,meter=Meter(cap),defer=False)
truth0=sum(F(1,1<<(n+1+(1<<n)))for n in range(9));truth1=truth0+F(1,1<<(10+(1<<9)))
assert R["status"]=="tolerance"and R["upper"]<=R["lower"]*(1+tol)
assert R["lower"]<=truth0<=truth1<=R["upper"]
assert E["status"]=="tolerance"and S["status"]=="partial"
assert E["lower"]<=truth0<=truth1<=E["upper"]
assert R["counts"]["matrix_products"]<E["counts"]["matrix_products"]
assert R["expanded"]==5 and R["materialized"]==4
assert S["upper"]-S["lower"]>=F(1,64)
# Failed prep uses constant bound, cannot use incomplete minima.
F0=refine(W,D,O,rel_tol=tol,max_expansions=100,meter=Meter({**cap,"demand_min_births":0}))
assert F0["bound_route"]=="survival"and F0["bound_refusal"]=="demand_min_births"and F0["status"]=="partial"
# Two incomparable minimal continuation-demand profiles including
# literal counts. Copyful X branch, growing Y branch.
P=Register(1,2,1,0,(b"a",b"b"),{(0,DEFAULT):((Rewrite(0,((-1,-1),(-2,A))),2),)},{0:(((-1,B),1),((-2,A),1))})
C=Observer((1,),(1,),((F(1,2),),),{B:((F(1,4),),)})
GP=Product(W,P);TP=Trim(C,producer_alphabet(GP),GP.me);DP=Demand(GP,TP)
assert DP.literal==(F(1,4),F(1,2))
assert set(DP.A[0])=={(1,0,1,0),(0,1,0,1)}
assert DP.upper(0,(F(1,2),F(1,4)),8)==F(1,8)
M=refine(W,P,C,abs_tol=F(1,1<<20),max_expansions=100)
# Positive exact finite partial truth, remaining tail may only add.
z=sum(F(1,1<<(n+1))*sum(p*C.score(C.word(w))for w,p in P.concrete(b"a"*n).items())for n in range(9))
assert M["lower"]<=z+F(1,512)and M["upper"]>=z
# Reset can erase zero-norm current register, so minimal antichain
# must retain later literal replacement, not prune from current zero.
J=one((b"a",),((B,),),(-1,));Z=Observer((1,),(1,),((0,),),{B:((F(1,4),),)})
GJ=Product(W,J);TJ=Trim(Z,producer_alphabet(GJ),GJ.me);DJ=Demand(GJ,TJ)
assert set(DJ.A[0])=={(1,0,0),(0,0,1)} and DJ.upper(0,(ZERO,),8)==F(1,4)
JR=refine(W,J,Z,abs_tol=F(1,1<<18),max_expansions=100)
assert JR["lower"]<=F(1,8)<=JR["upper"]
# Whole-alphabet event dead and subprobability initial trim.
X=refine(W,D,Observer.literal(b"z"),abs_tol=tol,max_expansions=100)
assert X["status"]=="exact"and X["upper"]==0
SUB=Observer((F(1,2),F(1,2)),(1,0),((F(1,2),0),(0,1)))
Y=refine(W,D,SUB,rel_tol=tol,max_expansions=100,meter=Meter(cap))
assert Y["lower"]==R["lower"]/2 and Y["upper"]==R["upper"]/2
# Branching noncommuting matrix observer, finite input; full exact
# posterior event probability via adaptive or eager expansion.
W2=Word((1,0,0),(0,0,1),((0,0,1,F(1,2)),(0,1,1,F(1,2)),(1,0,2,F(1,2)),(1,1,2,F(1,2))))
P2=Register(1,2,1,0,(b"",b""),{(0,DEFAULT):((Rewrite(0,((IN,-1),(-2,))),1),(Rewrite(0,((-1,),(-2,IN))),1))},{0:(((-1,B,-2),1),((-2,-1),1))})
O2=Observer((F(2,3),F(1,3)),(F(1,3),F(2,3)),((F(1,2),F(1,2)),(0,F(1,4))),{1:((F(1,3),0),(F(1,2),F(1,2))),B:((0,F(1,3)),(F(1,2),0))})
K=refine(W2,P2,O2,max_expansions=1000)
K0=refine(W2,P2,O2,max_expansions=1000,defer=False,mode="survival",priority="mass")
assert K["status"]==K0["status"]=="exact"and K["lower"]==K0["lower"]==F(36155,248832)
# Genuine whole paid comparison from exact candidate bounds; no
# assumption that relative error interval is an exact score.
CP=len(Serial(W,D,Q).cp)
Old=one((b"",),((-1,IN),),(-1,-1));oldcp=len(Serial(W,Old,Q).cp)
oldz=Serial(W,Old,Q).observe(Observer.literal(b"\1"))["value"]
assert CP==77 and oldcp==78 and oldz==F(4,7)
r=check_paid(((R["lower"],R["upper"]),),((oldz,oldz),),CP,oldcp)
assert r["status"]=="improvement"
r0=check_paid(((oldz,oldz),),((R["lower"],R["upper"]),),oldcp,CP)
assert r0["status"]=="no_strict_improvement"
T1=refine(W,D,O,threshold=F(1,4),max_expansions=100)
assert T1["decision"]=="above"
T2=refine(W,D,O,threshold=F(1,2),max_expansions=100)
assert T2["decision"]=="not_above"
# True all-use posterior count interval for irrational raw event.
# δ and probability tolerance are explicit requested finite-difference
# resolution, not a fitted benchmark. Both tilted rows admit slack.
delta=F(1,256);pt=delta*F(1,1<<24)
MC=marked_interval(W,D,O,delta,pt,meter=Meter({"matrix_entry_bits":1024}),max_expansions=100)
assert MC["status"]=="finite_numerator_certificate"and MC["delta_plus"]==delta
cl,cu=MC["posterior_count"];assert cu is not None
n=8
PN=sum(F(1,1<<(k+1+(1<<k)))for k in range(n+1))
CN=sum(F(1,1<<(1+(1<<k)))for k in range(n+1))
p_tail=F(1,1<<(n+1+(1<<(n+1))))
c_tail=F(1,1<<(1+(1<<(n+1))))/(1-F(1,1<<(1<<(n+1))))
assert cl<=CN/(PN+p_tail)and cu>=(CN+c_tail)/PN
assert cu-cl<F(1,100)
# Actual consumer final-choice count1; tilt scale >1 accounted.
MF=marked_interval(W,D,O,delta,pt,kind="final",meter=Meter({"matrix_entry_bits":1024}),max_expansions=100)
assert MF["posterior_count"][0]<=1<=MF["posterior_count"][1]
# An impossible actual fail branch is not assigned artificial credit.
ZF=marked_interval(W,D,O,delta,pt,keys={("consumer_step","consumer",(0,DEFAULT),Rewrite(1,()))},max_expansions=100)
assert ZF["status"]=="zero_mark"and ZF["numerator"]==(ZERO,ZERO)
# No upward row slack can coexist with finite first moment; lower-only
# is not an infinite-count claim. Deterministic exact moment from SRG1.
W3=Word((1,),(F(3,4),),((0,A,0,F(1,4)),))
Q1=Register(1,0,0,0,(),{(0,DEFAULT):((Rewrite(0,()),1),)},{0:(((1,),1),)})
NQ=Pullback(Q1,Observer.literal(b"\1"))
NL=marked_interval(W3,D,NQ,F(1,4),F(1,1<<10),max_expansions=100,meter=Meter({"matrix_entry_bits":1024}))
assert NL["status"]=="lower_only"and NL["posterior_count"][1]is None and NL["posterior_count"][0]<=F(3,2)
print(json.dumps(dict(irrational_serial_cp=CP,actual_baseline_cp=oldcp,actual_baseline_probability=str(oldz),pareto_gap=str(R["upper"]-R["lower"]),relative_gap=str((R["upper"]-R["lower"])/R["lower"]),pareto_counts=R["counts"],pareto_expanded=R["expanded"],pareto_materialized=R["materialized"],eager_matrix_products=E["counts"]["matrix_products"],survival_gap=str(S["upper"]-S["lower"]),survival_expanded=S["expanded"],survival_refusal=S["reason"],profile_minima=[list(x)for x in DP.A[0]],branching_exact=str(K["lower"]),branching_deferred=K["counts"],branching_eager=K0["counts"],pinned_peak_cells=K["peak_pinned_matrix_cells"],paid_thresholds=[T1["expanded"],T2["expanded"]],count_posterior_width=float(cu-cl),count_posterior_interval=[float(cl),float(cu)],count_query_statuses=MC['query_statuses'],count_counts=MC['counts'],no_slack_lower=float(NL['posterior_count'][0]),seconds=perf_counter()-t0)))
