"""Single source-only unframed raw control of unknown program table and
capture arity. All candidate primitives are generic VM instructions;
no provided semantic operator bank. Not natural quality evidence."""
from latent_program import *
from program_cut import *
from latent_hazard import HModel,HMenu,HA,MicroChart,HOnline
from itertools import product
from hashlib import sha256
from time import perf_counter
from math import log2
import json
# Freeze finite operation graph menu, not a supplied operation name.
P=Program(2,2,0,10,(0,0),0,(0,),{(0,DEFAULT):((Ins(JUMP,0,1),1),),(1,DEFAULT):((Ins(EMIT,0,1),1),)})
PM=PMenu(P,{(0,DEFAULT):tuple(((a,1),)for a in (Ins(READ_F,0,1),Ins(READ_F,1,1),Ins(JUMP,0,1),Ins(EMIT,0,1))),(1,DEFAULT):tuple(((a,1),)for a in (Ins(LAST,0,1),Ins(EMIT,0,1),Ins(HALT)))})
a=HA(1,1,0,0,1);a2=HA(1,1,0,0,2);b=HA(2,1,1,0,1);c=HA(0,3,0,0,9,1,1)
M=HModel(3,2,3,(0,0),{(0,b""):((a,8),),(1,b""):((b,8),),(2,b""):((c,8),)},())
FM=HMenu(M,{(0,b""):(((a,8),),((a2,8),))},{1:(0,7)})
# Constructed teacher-generated opaque raw tape, no separators/labels
# are passed to the model/selector. Teacher graph NOT a provider bank.
w=b"".join((v:=sha256(b"LVM1-source-control"+u(i)).digest()[:2])+v[1:]*9 for i in range(16))
B=lambda h,c:F(1,256)
t0=perf_counter();C=ProgramCut(FM,PM,w,B);U=C.upper_joint(FM.rows,FM.gates,FM.h,PM.rows)
best=F(1);best_comp=F(1);BM=BP=BCM=BCP=None;rawbest=raw_comp=None;tested=neutral=0;work=Counter()
for rr in product(*(FM.rows[k]for k in FM.rows)):
 for g in FM.gates[1]:
  X=M.changed(dict(zip(FM.rows,rr)),(0,g))
  for pr in product(*(PM.rows[k]for k in PM.rows)):
   Y=P.changed(dict(zip(PM.rows,pr)));fee=len(X.pack())+len(Y.pack())
   if not g:z=F(1);neutral+=1
   else:
    me=Meter();mat=ProgramMatcher(Y,me)
    A=MicroChart(HMenu(X),w,B,Y.bank(),meter=me,native_matcher=mat)
    z=A.value(X.rows,X.gates,{});work.update(me.count);tested+=1
   assert z<=U
   score=z/2**(8*fee)
   if score>best:best=score;BM=X;BP=Y;rawbest=z
   # Canonical all-use dead-state/capture projection priced for EVERY
   # candidate, not just the selected original representation.
   A0,B0,_=compact_dead_slots(X,Y);f0=len(A0.pack())+len(B0.pack())
   if f0>fee:A0,B0=X,Y;f0=fee
   s0=z/2**(8*f0)
   if s0>best_comp:best_comp=s0;BCM=X;BCP=Y;raw_comp=z
assert BM is not None and BP is not None
# General semantic projection removes any now dead capture slots and
# unreachable program control states, not hardcoded teacher op/arity.
X,Y,mp=compact_dead_slots(BCM,BCP)
A=MicroChart(HMenu(X),w,B,Y.bank(),native_matcher=ProgramMatcher(Y))
assert A.value(X.rows,X.gates,{})==raw_comp
assert HOnline(X,B,Y.bank()).feed(w)==raw_comp/256**len(w)
lg=lambda z:log2(z.numerator)-log2(z.denominator)
print(json.dumps(dict(raw_bytes=len(w),joint_candidates=tested+neutral,exact_active=tested,neutral_proof=neutral,frame_cp=len(BM.pack()),program_cp=len(BP.pack()),selected_frame=[[q,h.hex(),[[a.dst,a.effect,a.slot,a.duration,a.provider,a.gate,t]for a,t in BM.rows[q,h]]]for q,h in BM.keys],selected_program=[[q,last,[[a.kind,a.arg,a.dst,t]for a,t in BP.rows[q,last]]]for q,last in BP.keys],gate=BM.gates,raw_bits=lg(rawbest),paid_bits=lg(best),compacted_frame_cp=len(X.pack()),compacted_program_cp=len(Y.pack()),slot_map=mp["slot_map"],compacted_paid_bits=lg(best_comp),compacted_same_winner=(BCM.pack()==BM.pack()and BCP.pack()==BP.pack()),compacted_frame_hex=X.pack().hex(),compacted_program_hex=Y.pack().hex(),compacted_frame_sha=sha256(X.pack()).hexdigest(),compacted_program_sha=sha256(Y.pack()).hexdigest(),full_work=dict(work),cut_work=dict(C.meter.count),seconds=perf_counter()-t0)))
