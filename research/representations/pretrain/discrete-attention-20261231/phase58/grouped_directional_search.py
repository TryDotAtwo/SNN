"""Whole-use direct paid search after grouped EM proposal stagnation.
FP adjoint ranks finite spike/row reset proposals only; actual integer
whole chart score is the sole acceptance authority. No corpus access.
"""
from time import perf_counter
from math import log
import numpy as np
from binary_composition_learning import Model,decode
from grouped_composition_learner import inside_outside,exact_laws,gain_bag,certified_sign,local_fee

def menu(M,E,k):
 C=len(M.symbols);B=np.array(M.base,dtype=float);D=1<<k;out=[];best=[]
 for a in range(C):
  for b in range(C):
   p=(a,b);r=M.rows.get(p);q=np.array(M.law(a,b),dtype=float);G=E[a,b]/q/log(2);P=[]
   def offer(z,v):
    if z==r:return
    s=float(G@(v-q))-8*local_fee(M,p,z);P.append((s,p,z))
   offer(None,B)
   # Linear direction over the positive spike convex segment, maximal
   # admitted dyadic gate; all possible output atoms, no hardcoded rule.
   for y in range(C):
    z=(0,k,(y,D-1));v=B/D;v[y]+=(D-1)/D;offer(z,v)
   if P:out.extend(P);best.append(max(P,key=lambda z:z[0]))
 return sorted(out,key=lambda x:(-x[0],x[1],str(x[2]))),[z for z in best if z[0]>0]

def search(M,D,seconds,max_k=8):
 start=perf_counter();deadline=start+seconds;P,base=exact_laws(M,D,deadline);updates=[];tests=0;all_seen=set();complete=False
 if P is None:return M,dict(status='unresolved initial replay',base=base)
 while perf_counter()<deadline:
  E,st=inside_outside(M,D,deadline)
  if E is None:break
  A,J=menu(M,E,max_k);changes=[J]if J else[];changes.extend(([x]for x in A));won=False
  for group in changes:
   if perf_counter()>=deadline:break
   r=dict(M.rows)
   for _,pair,z in group:
    if z is None:r.pop(pair,None)
    else:r[pair]=z
   X=decode(Model(M.symbols,M.base,r).wire());w=X.wire()
   # skip exact same proposed CP only within the same incumbent objective
   key=(M.wire(),w)
   if w==M.wire()or key in all_seen:continue
   all_seen.add(key);Q,s=exact_laws(X,D,deadline);tests+=1
   if Q is None:break
   B=gain_bag(D,Q,P,len(w)-len(M.wire()));sg,iv=certified_sign(B,deadline)
   if sg==1:
    updates.append(dict(updated_rows=len(group),rows=len(X.rows),bytes=len(w),strict_paid_gain_bits=[str(v)for v in iv],fp_rank_score=sum(a for a,p,r in group),exact_replay=s));M=X;P=Q;won=True;break
  if not won:complete=perf_counter()<deadline;break
 return M,dict(status='complete offered directional menu'if complete else'unresolved budget',actual_tests=tests,updates=updates,seconds=perf_counter()-start,model_bytes=len(M.wire()),rows=len(M.rows),base=base)
if __name__=='__main__':
 from binary_composition_learning import normalize
 S=(b'a',b'b');M=Model(S,normalize((1,1)),{});D={(((0,0),1),):(80,0),(((1,1),1),):(0,80),(((0,1,1),1),):(20,50)}
 X,R=search(M,D,5,4);assert R['updates'];print(dict(status='PASS',result=R,scope='constructed only'))
