"""Generic observable partition/projection cardinalities; new nested FIT only."""
import json,hashlib,time
from collections import Counter
from pathlib import Path
from wtq_grouped_attention import source,Table

def split():
 D,_,_=source();return ([r for r in D if int.from_bytes(hashlib.sha256(b'wtq-aggregate-v1'+r[3].encode()).digest(),'big')%5!=0],[r for r in D if int.from_bytes(hashlib.sha256(b'wtq-aggregate-v1'+r[3].encode()).digest(),'big')%5==0])
def emission(T):
 N=len(T.val);G=[[range(N)],[range(r*T.C,(r+1)*T.C)for r in range(T.R)],[range(c,N,T.C)for c in range(T.C)],[[]for _ in range(T.E)]]
 for i,e in enumerate(T.eq):G[3][e].append(i)
 # Observable partition groups; cardinality of projected row/column/equality
 # index sets, raw cells, and body projection. No question or target used.
 ans=set();S=[]
 for r,groups in enumerate(G):
  for f in range(2):
   for proj in range(4):
    A=[]
    for g in groups:
     x=[i for i in g if not f or i//T.C>0]
     if proj==0:k=len(x)
     elif proj==1:k=len({i//T.C for i in x})
     elif proj==2:k=len({i%T.C for i in x})
     else:k=len({T.eq[i]for i in x})
     A.append(str(k).encode())
    ans.update(A);S.append((r,f,proj,A))
 return ans,S
if __name__=='__main__':
 t=time.perf_counter();D,V=split();T={};C=Counter();H=Counter()
 for q,p,y,g in D:
  if p not in T:
   z=Table((Path('wikitablequestions_v102_train')/p).read_bytes());a,S=emission(z);T[p]=(set(z.val),a,S)
  a,b,S=T[p];C['all']+=1;C['copy']+=y in a;C['cardinality']+=y in b;C['new_cardinality_support']+=y in b and y not in a;C['union']+=y in a or y in b
  if y not in a:
   for r,f,k,A in S:H[(r,f,k)]+=y in A
 out=dict(counts=dict(C),unique_tables=len(T),new_inner_conditional_docs=len(V),new_support_by_abi=[(list(k),v)for k,v in H.most_common()],seconds=time.perf_counter()-t,scope='new nested WTQ FIT only, raw cardinalities predetermined by observable partitions; known primitive, not learned arithmetic')
 Path('wtq_aggregate_preflight.json').write_text(json.dumps(out,indent=2));print(out)
