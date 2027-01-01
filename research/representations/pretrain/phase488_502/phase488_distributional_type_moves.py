"""Exact ALL-token reassignment to actual learned content types.
Input-only contextual conditional code. Sparse overlap corrections
avoid scanning full feature alphabet, every destination remains in
menu incl disjoint support. Actual physical raw-token override cost.
Accept only disjoint class moves so certified gains add exactly.
No target labels/semantic claim. One adaptive full structural round.
"""
from pathlib import Path
from collections import Counter,defaultdict
from phase485_contextual_type_tree import Code,B,S,add,sub
from recovered_source_base import u
from causal_native_package import blob
import pickle,json,time,sys,resource
def main(sec):
 t=time.monotonic();D=pickle.loads(Path('phase484_content_type_source.private.bin').read_bytes());L=list(pickle.loads(Path('phase485_contextual_types.private.bin').read_bytes()));V=D['vocabulary'];R=[Counter(dict(x))for x in D['context_rows']];K=max(L)+1;keys=set(k for r in R for k in r);N=sum(sum(r.values())for r in R);C=Code(len(keys),N)
 groups=[Counter()for _ in range(K)]
 for i,x in enumerate(L):groups[x].update(R[i])
 stats=[]
 for G in groups:
  n=sum(G.values());f=C.fsum(G);stats.append((n,len(G),f,C.row(n,len(G),f)))
 inv=defaultdict(list)
 for j,G in enumerate(groups):
  for k,x in G.items():inv[k].append((j,x))
 cand=[];checks=0
 for i,(old,r)in enumerate(zip(L,R)):
  m=sum(r.values());k=len(r);fr=C.fsum(r);n0,k0,f0,b0=stats[old]
  a,b=f0;gone=0
  for f,x in r.items():
   z=groups[old][f];q=z-x;gone+=q==0;a+=C.L[q]-C.H[z];b+=C.H[q]-C.L[z]
  src=C.row(n0-m,k0-gone,(max(0,a),max(0,b)));srcgain=(b0[0]-src[1],b0[1]-src[0]);over=defaultdict(lambda:[0,0,0])
  for f,x in r.items():
   for j,z in inv[f]:
    if j==old:continue
    q=over[j];q[0]+=1;q[1]+=C.L[z+x]-C.H[z]-C.H[x];q[2]+=C.H[z+x]-C.L[z]-C.L[x]
  best=None
  for j,(n,k1,fs,oldcode)in enumerate(stats):
   if j==old:continue
   q=over.get(j,(0,0,0));fs1=(fs[0]+fr[0]+q[1],fs[1]+fr[1]+q[2]);new=C.row(n+m,k1+k-q[0],fs1)
   fee=8*(len(blob(V[i]))+len(u(j)));g=(srcgain[0]+oldcode[0]-new[1]-fee,srcgain[1]+oldcode[1]-new[0]-fee);checks+=1
   if g[0]>0 and (best is None or (g[0],g[1],-fee)>(best[0],best[1],-best[2])):best=(g[0],g[1],fee,i,old,j)
  if best is not None:cand.append(best)
  if (i+1)%5000==0:print('tokens',i+1,'positive',len(cand),'seconds',round(time.monotonic()-t,2),flush=True)
  if time.monotonic()-t>sec:break
 complete=i+1==len(L);used=set();accepted=[]
 for g in sorted(cand,reverse=True):
  a,b,f,i,old,j=g
  if old in used or j in used:continue
  used.update((old,j));accepted.append(g);L[i]=j
 # Actual standalone override operation references existing learned tree.
 cp=b'RTO1'+u(len(accepted))+b''.join(blob(V[i])+u(j)for a,b,f,i,old,j in sorted(accepted,key=lambda x:V[x[3]]))
 header=8*(len(cp)-sum((f//8)for a,b,f,i,old,j in accepted));paid=(sum(x[0]for x in accepted)-header,sum(x[1]for x in accepted)-header)
 if paid[0]>0:
  Path('phase488_distributional_overrides.cp.private.bin').write_bytes(cp);Path('phase488_distributional_types.private.bin').write_bytes(pickle.dumps(tuple(L)))
 R0=dict(scope='actual input-only raw type reassignment under exact sparse contextual enumerative code, all destination classes incl disjoint support, disjoint class moves in one round, physical override code included; no claim semantic or answer quality',vocab=len(V),types=K,checked_moves=checks,complete_menu=complete,positive_tokens=len(cand),accepted_disjoint_moves=len(accepted),override_cp_bytes=len(cp),paid_context_savings=paid,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase488_distributional_type_moves.json').write_text(json.dumps(R0,indent=2));print(json.dumps(R0))
if __name__=='__main__':main(float(sys.argv[1]))
