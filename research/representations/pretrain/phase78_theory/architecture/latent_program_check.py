"""Constructed exact program semantics/capture arity controls; no corpus."""
from latent_program import *
from program_cut import *
from latent_hazard import HModel,HMenu,HA,MicroChart,HOnline
from overwrite_factors import factor,dependencies,observable_quotient
from itertools import product
from time import perf_counter
from hashlib import sha256
from math import log2
import json

def make():
 R={(0,DEFAULT):((Ins(READ_F,0,1),2),(Ins(SEEK_B,1,2),2)),
    (1,DEFAULT):((Ins(LAST,0,3),2),(Ins(READ_F,1,1),1),(Ins(HALT),1)),
    (1,EOF):((Ins(EMIT,1,3),4),),
    (2,DEFAULT):((Ins(READ_B,1,1),3),(Ins(JUMP,0,3),1)),
    (3,DEFAULT):((Ins(HALT),2),(Ins(EMIT,0,3),1),(Ins(READ_F,0,1),1))}
 P=Program(4,2,2,5,(0,0),2,(0,1),R)
 O={(0,DEFAULT):(P.rows[0,DEFAULT],((Ins(READ_F,1,1),4),)),
    (3,DEFAULT):(P.rows[3,DEFAULT],((Ins(LAST,0,3),4),))}
 return P,PMenu(P,O)
P,PM=make();assert Program.read(P.pack()).pack()==P.pack()

def traces(P,caps,root):
 X=tuple(b""if v is None else v for v in caps);H=P.fuel(tuple(map(len,X)));T=[]
 def go(f,q,last,pos,w,m,trace):
  if not f:T.append((w or bytes((P.fallback,)),m,trace));return
  k=P.key(q,last)
  for a,t in P.rows[k]:
   z=m*F(t,P.D);K=a.kind;j=a.arg;p=list(pos);l=last;y=w
   if K==HALT:
    y=w or bytes((P.fallback,));T.append((y,z,trace+((k,a,len(y)),)));continue
   if K==READ_F:
    if p[j]<len(X[j]):l=X[j][p[j]];p[j]+=1
    else:l=EOF
   elif K==READ_B:
    if p[j]>0:p[j]-=1;l=X[j][p[j]]
    else:l=EOF
   elif K==SEEK_F:p[j]=0
   elif K==SEEK_B:p[j]=len(X[j])
   elif K==EMIT:y=w+bytes((j,))
   elif K==LAST:y=w+bytes((last if last<256 else P.fallback,))
   go(f-1,a.dst,l,tuple(p),y,z,trace+((k,a,len(y)),))
 go(H,P.roots[root],BOS,(0,)*P.R,b"",F(1),())
 assert sum(m for w,m,t in T)==1
 return T

def payoff_brute(T,w,V,R):
 Z=F(0);N=defaultdict(F);U=defaultdict(F);E=defaultdict(F)
 for y,m,trace in T:
  if len(y)>=len(w)and y.startswith(w):
   r=len(w);tr=[]
   for a in trace:
    tr.append(a)
    if a[2]>=r:break
   if not r:tr=[]
  elif len(y)<len(w)and w.startswith(y):r=len(y);tr=trace
  else:continue
  E[r]+=m;q=m*V[r];Z+=q
  for k,a,l in tr:N[k,a]+=q
  for j in {a.arg for k,a,l in tr if a.kind in (READ_F,READ_B)}:U[j]+=q
 return Z,{k:v/Z for k,v in N.items()if v}if Z else {},{j:U[j]/Z for j in range(R)}if Z else {},dict(E)
t0=perf_counter();lawchecks=0;creditchecks=0
for caps in ((None,None),(b"\x00",b"\x01\x02"),(b"\x01\x01",b""),(b"\x02\x00\x01",b"\x02\x01")):
 for root in range(2):
  T=traces(P,caps,root);L=P.law(caps,root)
  Q={b""}
  for y,m,tr in T:Q.update(y[:i]for i in range(1,len(y)+1))
  Q.add(b"\xff")
  for w in Q:
   assert L.mass(w,"stop")==sum((m for y,m,t in T if y==w),F(0))
   assert L.mass(w,"prefix")==sum((m for y,m,t in T if y.startswith(w)),F(0));lawchecks+=1
  w=min((y for y,m,t in T),key=lambda y:(-len(y),y))
  V=tuple(F(i+1,3)for i in range(len(w)+1));Z,N,U,E=payoff_brute(T,w,V,P.R)
  C=PChart(PMenu(P),caps,root,w)
  assert C.endpoint_vector()==E
  z,Cs=C.value(credit=True,visited=True,payoff=V);assert z==Z
  assert {k:v for k,v in Cs["counts"].items()if v}==N and Cs["read_probability"]==U;creditchecks+=1
# Exact arbitrary long capture edge summary and compositional append.
H=P.base;a=b"01234"+b"any middle"+b"abcde";b=b"01234"+b"different length and chars"+b"abcde"
assert edge_summary(a,H)==edge_summary(b,H)
for root in range(2):
 A=traces(P,(a,b"\x01"),root);B=traces(P,(b,b"\x01"),root)
 def histogram(T):
  C=defaultdict(F)
  for w,p,t in T:C[w]+=p
  return dict(C)
 assert histogram(A)==histogram(B)==histogram(traces(P,(edge_summary(a,H),b"\x01"),root))
 assert P.law((a,b"\x01"),root)==P.law((b,b"\x01"),root)
assert summary_cat(edge_summary(a,H),edge_summary(b,H),H)==edge_summary(a+b,H)
# Input-length fuel is real semantic dependency even when no byte READ.
Q=Program(1,1,0,1,(1,),0,(0,),{(0,DEFAULT):((Ins(EMIT,7,0),1),)})
assert Q.law((b"x",)).mass(bytes((7,))*2,"stop")==1
assert Q.law((b"xx",)).mass(bytes((7,))*3,"stop")==1
# Joint raw frame/program finite support, exact proper endpoint scoring.
a=HA(1,1,0,0,1);a2=HA(1,1,0,0,2);b=HA(2,1,1,0,1);c=HA(0,3,0,0,1,1,1);d=HA(0,3)
M=HModel(3,2,2,(0,1),{(0,b""):((a,4),),(1,b""):((b,4),),(2,b""):((c,4),)},())
FM=HMenu(M,{(0,b""):(((a,4),),((a2,4),)),(2,b""):(((c,4),),((d,4),))},{1:(0,1,3)})
w=b"\x00\x01\x02\x01\x00\x02";base=lambda h,c:F(1,3)if c<3 else F(0)
C=ProgramCut(FM,PM,w,base);upper=C.upper_joint(FM.rows,FM.gates,FM.h,PM.rows)
models=0
for rr in product(*(FM.rows[k]for k in FM.rows)):
 for g in FM.gates[1]:
  X=M.changed(dict(zip(FM.rows,rr)),(0,g))
  for pr in product(*(PM.rows[k]for k in PM.rows)):
   Y=P.changed(dict(zip(PM.rows,pr)));matcher=ProgramMatcher(Y)
   A=MicroChart(HMenu(X),w,base,Y.bank(),native_matcher=matcher)
   Z=A.value(X.rows,X.gates,{})
   l,u=C.leaf_joint(X,Y);assert l<=Z<=u<=upper
   assert C.fee_lower({k:(r,)for k,r in X.rows.items()},{1:(g,)},{},{k:(r,)for k,r in Y.rows.items()})==len(X.pack())+len(Y.pack())
   models+=1
# Actual full all-use outer program credit and scorer/online identity.
matcher=ProgramMatcher(P);A=MicroChart(HMenu(M),w,base,P.bank(),native_matcher=matcher)
Z,N,U,calls=full_program_credit(A,M,P,matcher,True)
z,credits=A.value(M.rows,M.gates,{},True);assert z==Z and calls==credits["gate_count"][1,1]
assert all(0<=v<=calls for v in U.values())
assert HOnline(M,base,P.bank()).feed(w)==Z*F(1,3)**len(w)
old_graph=MicroChart(HMenu(M),w,base,P.bank())
assert old_graph.value(M.rows,M.gates,{})==Z
# Algebra: recover unknown factors from only actual write tables,
# arbitrary relabel/scramble state IDs. Parity query needs both for
# arbitrary future independent writes despite 1-bit current readout.
states=tuple(product(range(2),range(3)));perm=(4,1,5,0,3,2);idx={t:perm[i]for i,t in enumerate(states)};inv={x:t for t,x in idx.items()}
W={}
for i,d in enumerate((2,3)):
 for v in range(d):
  W[(i,v)]=tuple(idx[inv[x][:i]+(v,)+inv[x][i+1:]]for x in range(6))
Fct=factor(W,idx[0,0]);assert Fct["status"]=="exact"and tuple(sorted(map(len,Fct["values"])))==(2,3)and Fct["complete_overwrites"]
obs={x:(inv[x][0]+inv[x][1])%2 for x in inv};tr=tuple(range(6));R,Wset=dependencies(Fct,tr,obs);assert len(R)==2 and not Wset
_,size,complete=observable_quotient(Fct,(obs,));assert size==4 and complete
print(json.dumps(dict(law_queries=lawchecks,marked_credit_checks=creditchecks,joint_models=models,joint_cut_program_graphs=C.meter.count["program_offer_graphs"],joint_cut_program_nodes=C.meter.count["program_nodes"],actual_expected_calls=str(calls),actual_program_count_cells=len(N),factor_shape=sorted(map(len,Fct["values"])),query_minimal_product_states=size,seconds=perf_counter()-t0)))
