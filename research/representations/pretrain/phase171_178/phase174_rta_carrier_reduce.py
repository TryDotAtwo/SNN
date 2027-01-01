"""Exact all-history reachable type reduction for general finite RTA law.
Fixed point over actual complete public classifier ranges and nonzero
operation rows; abstract reachability overapproximates every causal DAG.
No source IDs, labels, or training-only removal of potentially live cells.
"""
from collections import defaultdict
from pathlib import Path
import sys,json
from raw_typed_answer import Model,Bare,sig_wire
from raw_typed_grammar import VALUE,OP,REL
from typed_confidence_bank import Bank,Interface,LiteralTypes

def reduce(M):
 if isinstance(M,Bare):return M,dict(type_reduction=False)
 E=M.effects;V=M.value_types;O=M.op_types;D=[set()for _ in range(3)];D[VALUE]={V.default,*[v for w,v in V.rows]};D[OP]={O.default,*[v for w,v in O.rows]};D[REL]={0};steps=0
 while True:
  n=len(D[REL]);steps+=1
  for i,s in enumerate(M.esigs):
   Q=(OP,*s[1]);A=E.rows[i]
   for k,z in A:
    if all(v in D[t]for t,v in zip(Q,k)):D[REL].update(z)
  if len(D[REL])==n:break
 K=tuple(len(x)for x in D);I=tuple({v:i for i,v in enumerate(sorted(x))}for x in D)
 def C(T,t):return LiteralTypes(K[t],I[t][T.default],tuple((w,I[t][v])for w,v in T.rows))
 V=C(V,VALUE);O=C(O,OP);T=[];R=[];S=[]
 def key(sig,k):
  s=(OP,*sig[1]);return tuple(I[t][v]for t,v in zip(s,k))if all(v in D[t]for t,v in zip(s,k))else None
 for i,s in enumerate(M.esigs):
  rows=[]
  for k,z in E.rows[i]:
   v=key(s,k)
   if v is not None:
    q=tuple(I[REL][h]for h in z)
    if q!=(0,):rows.append((v,q))
  if rows:S.append(s);T.append(Interface(1,(OP,*s[1]),(REL,),0,(0,)));R.append(tuple(rows))
 B=Bank(K,tuple(T),tuple(R));A=[]
 for s,rows in M.readouts:
  v=[]
  for k,r in rows:
   q=key(s,k)
   if q is not None:v.append((q,r))
  if v:A.append((s,tuple(v)))
 X=Model(M.scheme,V,O,B,tuple(S),M.answers,M.default,tuple(A));X=Model.read(X.wire());return X,dict(old_types=E.K,new_types=K,closure_steps=steps,old_effect_rows=sum(map(len,E.rows)),new_effect_rows=sum(map(len,R)),old_bytes=len(M.wire()),new_bytes=len(X.wire()),scope='all possible raw inputs under same deterministic typed program; abstract reachable sorts and explicit default')
if __name__=='__main__':
 M=Model.read(Path(sys.argv[1]).read_bytes());X,R=reduce(M);z=X.wire();Path('phase174_carrier_reduce.private.bin').write_bytes(z);Path('phase174_carrier_reduce.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
