"""Raw causal expression invocation source extraction, no known arithmetic."""
import re,hashlib,time,json
from collections import Counter,defaultdict
from native_em import load_docs,split,nested
from learned_native_fst import Native,LEX
def partition(d):return int.from_bytes(hashlib.sha256(b'invocation-v1'+d).digest(),'big')%5
def expression_rows(d,F):
 R=list(LEX.finditer(d));out=[]
 for j,b in enumerate(R):
  if not d.startswith(F.bound,b.end()):continue
  # Only raw syntax of learned start/bound; no known operation or answer.
  for i in range(j,-1,-1):
   before=d[R[i-1].end() if i else 0:R[i].start()]
   if before.endswith(F.left):
    if j-i>=1:
     w=tuple(m.group() for m in R[i:j+1]);g=tuple(d[R[k].end():R[k+1].start()] for k in range(i,j))
     # Distinct terminating delimiter; learned source does not accept earlier bound in separators.
     if all(x and F.bound not in x for x in g):
      p=R[i].start();e=b.end()+len(F.bound);out.append((p,e,w,g,tuple(m.group() for m in R[:i]),before))
    break
   # Earlier bound or left anchor means crossing distinct raw expression frame.
   if F.bound in before:break
 return out
def run():
 F=Native.load(open('learned_native_fst.bin','rb').read());D=[d for s,d in load_docs() if s==0 and split(d)!=0 and nested(d)!=0 and partition(d)!=0]
 t=time.perf_counter();R=[];S=Counter();C=Counter();A=Counter();T=Counter()
 for d in D:
  for p,e,w,g,h,b in expression_rows(d,F):
   R.append((p,e,w,g,h,b));S[g]+=1;C[len(w)]+=1
   A[sum(x in set(h) for x in w)==len(w)]+=1
   for j in range(1,len(b)+1):T[b[-j:]]+=1
 out=dict(docs=len(D),events=len(R),arity=dict(C),shapes=len(S),all_operands_in_prior=dict(A),trigger_candidates_repeated=sum(x>=2 for x in T.values()),seconds=time.perf_counter()-t,scope='new nested FIT only; no final numeric answer or old validation')
 open('invocation_preflight.json','w').write(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':run()
