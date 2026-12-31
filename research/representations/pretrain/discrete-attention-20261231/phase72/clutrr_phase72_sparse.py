"""Scale intervention: retrain same shared low-bit edge law on expanded FIT.
Warm candidate transferred only by exact output-label identity and source cost.
No new holdout IDs/labels available to learner.
"""
from clutrr_phase71_sparse_edges import *
from raw_semantic_prompt_affine_assay import logb

def compare(M,N,V,Q):
 _,a=probs(M,V,Q);_,b=probs(N,V,Q);H=Counter();fee=len(N.wire())-len(M.wire());q=F(2)**(-8*fee)
 for x,y,(_,_,n)in zip(a,b,Q):H[y/x]+=n
 for x,n in H.items():q*=x**n
 return q,logb(q)
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase72_fit.raw').read_bytes();R=list(records(raw));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({y+b'\n\n'for i,w,q,y in R}));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();V,inv,Q,P=build_data(S,R,A);routes=tuple(route(Q,i)for i in range(3));prep=tuple(prepare(r,len(V))for r in routes);scale=len(raw)/Path('clutrr_phase68_fit.raw').stat().st_size;end=t+83.846*scale;first=[];best=None
 # Existing immutable small-source model is an offered warm start, not oracle.
 old=SparseEdge.read(Path('clutrr_phase71_refined_selected.bin').read_bytes());m=old.mode;D={f:{A.index(old.A[i]):v for i,v in x.items()if old.A[i]in A}for f,x in old.rows.items()};D={f:x for f,x in D.items()if x};M=SparseEdge(B,S,A,P,m,{},(1,1));N=SparseEdge(B,S,A,P,m,D,(1,1));q,g=compare(M,N,V,routes[m]);warm=dict(mode=m,paid=list(map(float,g)),accepted=q>1,bytes=len(N.wire()));print('warm',warm,flush=True)
 if q>1:best=(q,N)
 for mode in range(3):
  if perf_counter()>=end:break
  M=SparseEdge(B,S,A,P,mode,{},(1,1));N,j=best_edit(M,V,inv,routes[mode],prep[mode],end);j['mode']=mode;first.append(j);print('first',j,flush=True)
  if N is not None:
   q,g=compare(M,N,V,routes[mode]);assert q>1
   if best is None or q>best[0]:best=(q,N)
 J=dict(scope='expanded FIT shared low-bit exact all-use projection, warm source candidate; baseline placeholder replaced for whole raw score',records=len(R),edge_signatures=len(V),features=len(inv),scale=scale,warm=warm,first=first,updates=[])
 if best:
  M=best[1]
  while perf_counter()<end:
   N,j=best_edit(M,V,inv,routes[M.mode],prep[M.mode],end);J['updates'].append(j);print('update',j,flush=True)
   if N is None:break
   M=N
  z=M.wire();assert SparseEdge.read(z).wire()==z;Path('clutrr_phase72_sparse_selected.head').write_bytes(z);ns,n=rawtable(raw,M);Path('clutrr_phase72_sparse_selected.nsl').write_bytes(ns);q,g=compare(SparseEdge(B,S,A,P,M.mode,{},(1,1)),M,V,routes[M.mode]);J.update(bytes=len(z),matched=n,mode=M.mode,features_active=len(M.rows),weights_active=sum(map(len,M.rows.values())),conditional_paid=list(map(float,g)))
 J['seconds']=perf_counter()-t;Path('clutrr_phase72_sparse_result.json').write_text(json.dumps(J,indent=2));print('complete',J.get('bytes'),J['seconds'],flush=True)
