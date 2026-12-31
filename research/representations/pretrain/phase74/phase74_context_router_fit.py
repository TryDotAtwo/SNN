"""Source-only route structure discovery from proper renewal posterior.
Midpoint auxiliary is proposal, final score is directed full raw cost.
Complete observed singleton-byte presence/prefix/suffix predicate menu.
"""
from phase74_context_router import *
from mixed_frame_phase73_mix import ledger
from semantic_shared_renewal_batch import BatchPrepared
from semantic_shared_renewal_io import midpoint,nsl_counts
from route_ticket_binary_offers import binary_offers
from mixed_frame_phase73_score import logR,h,avail
from time import perf_counter
import math,json

def responsibilities(Q,B):
 out={};u=0
 for i,R in sorted(Q.items()):
  A=tuple(sorted(R));k=len(A);T=Counter();v=[0.]*k
  for j in A:
   for s,x in R[j].items():T[s]+=x/k
  for s,z in sorted(T.items()):
   p=midpoint(B[u]);u+=1;assert math.isfinite(p)and p>=0
   for b,j in enumerate(A):v[b]+=p*float(R[j].get(s,0)/k/z)
  out[i]=tuple(v)
 assert u==len(B);return out

def row_candidates(c):
 k=len(c);C=tuple(F(x)for x in c);N=sum(C);U=(1,)*k
 if k==2:return binary_offers(*C)[0]
 W={U,*[tuple(int(j==i)for j in range(k))for i in range(k)]}
 if N:
  D=k+1
  while 2*N*k>=8*(D-k):D*=2
  a=[1+int((D-k)*x/N)for x in C];r=D-sum(a);order=sorted(range(k),key=lambda j:(-((D-k)*C[j]/N%1),j))
  for j in order[:r]:a[j]+=1
  g=gcd(*a);W.add(tuple(x//g for x in a))
 return tuple(sorted(W))
def qgain(c,w):
 n=len(c);s=sum(w)
 if any(x>0 and not y for x,y in zip(c,w)):return -math.inf
 return math.fsum(x*math.log2(n*y/s)for x,y in zip(c,w)if x>0)
def best_row(c):
 k=len(c);return max(row_candidates(c),key=lambda w:(qgain(c,w)-8*len(field(rowwire(w,k))),-len(rowwire(w,k)),tuple(-v for v in w)))
def counts(V,mask):
 K=len(V[0]);L=[[]for _ in range(K)];R=[[]for _ in range(K)]
 for j,v in enumerate(V):
  W=R if mask>>j&1 else L
  for k,x in enumerate(v):W[k].append(x)
 return tuple(map(math.fsum,L)),tuple(map(math.fsum,R))

def candidate_features(C,I,A):
 D={}
 for n,i in enumerate(I):
  b=1<<n
  for j in A:
   for k,w in enumerate(C[i][j]):
    for x in set(w):
     p=Predicate(j,k,0,bytes([x]));D[p]=D.get(p,0)|b
    if w:
     for kind,x in ((1,w[0]),(2,w[-1])):
      p=Predicate(j,k,kind,bytes([x]));D[p]=D.get(p,0)|b
 total=(1<<len(I))-1;K={};trivial=0
 for p,z in D.items():
  if z==total or not z:trivial+=1;continue
  # Complement equivalence is ALSO source-only. Keep cheapest literal.
  v=min(z,total^z)
  if v not in K or (len(p.wire()),p.wire())<(len(K[v][0].wire()),K[v][0].wire()):K[v]=(p,z)
 return K,dict(observed=len(D),trivial=trivial,distinct_partitions=len(K),exact_source_reuses=len(D)-trivial-len(K))

def main():
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();assert h(raw)==json.load(open('mixed_frame_phase73_fit_meta.json'))['raw_sha'];M=Frame.read(Path('mixed_frame_phase73_combined_selected.bin').read_bytes());B=M.base;Q,C=collect(raw,M);nl,meta=ledger(Q);assert h(nl)==json.load(open('mixed_frame_phase73_combined_result.json'))['selected_ns_sha'];J=json.load(open('mixed_frame_phase73_raw_ppm_result.json'));d=J['base'];k=J['best'];mem=avail();budget=json.load(open('mixed_frame_phase73_byte_score_result.json'))['native_budget'];P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,d['depth'],d['capacity'],k['K'],k['a'],k['b'],mem,budget);start=perf_counter();A,posterior,s=P.posterior(nl,*M.gate,mem,budget);G=responsibilities(Q,posterior);print('posterior',s,'seconds',perf_counter()-start,flush=True)
 groups=defaultdict(list)
 for i,R in sorted(Q.items()):
  if len(R)>1:groups[tuple(sorted(R))].append(i)
 constant={};split={};summaries=[];proposal=[];inc=json.load(open('mixed_frame_phase73_combined_result.json'))['selected'];base_n=len(M.wire())
 for A,I in groups.items():
  V=[G[i]for i in I];K=len(A);mask=sum(1<<j for j in A);tot=tuple(math.fsum(v[j]for v in V)for j in range(K));U=(1,)*K;w=best_row(tot);cmodel=ContextRoute(M,{},({mask:w}if w!=U else {}));qc=qgain(tot,w)-8*(len(cmodel.wire())-base_n)if w!=U else 0
  if qc>0:constant[mask]=w
  f,stats=candidate_features(C,I,A);best=None
  for p,z in f.values():
   c0,c1=counts(V,z);v0,v1=best_row(c0),best_row(c1)
   if v0==v1:continue
   X=ContextRoute(M,{mask:(p,v0,v1)},{});cp=X.wire();g=qgain(c0,v0)+qgain(c1,v1)-8*(len(cp)-base_n);r=dict(mask=mask,predicate=dict(rule=p.rule,field_index=p.field_index,kind=p.kind,literal_hex=p.literal.hex()),rows=[v0,v1],posterior_counts=[c0,c1],aux_paid_proposal=g,bytes=len(cp));proposal.append(r)
   if best is None or (g,-len(cp),cp)>(best[0],-len(best[1]),best[1]):best=(g,cp,r,X)
  if best is not None and best[0]>max(qc,0):split[mask]=best[3].splits[mask]
  summaries.append(dict(mask=mask,events=len(I),posterior_counts=tot,constant=list(w),constant_aux=qc,selected_split=None if best is None else best[2],feature_stats=stats))
  print('mask',summaries[-1],flush=True)
 clocks=perf_counter();models=[];heads=[];offers=[];seen=set();labels=[]
 def offer(label,Z):
  cp=Z.wire();assert ContextRoute.read(cp).wire()==cp
  if cp in seen:return
  seen.add(cp);ns,m=routed_ledger(Q,C,Z);i=len(models);models.append(Z);heads.append(ns);offers.append((i,*Z.gate,len(cp)-len(B)));labels.append((label,m))
 if constant:offer('constant',ContextRoute(M,{},constant))
 for m,p in split.items():offer('split_'+str(m),ContextRoute(M,{m:p},{}))
 if split:offer('joint',ContextRoute(M,split,{m:w for m,w in constant.items()if m not in split}))
 rows=[];batch=None;winner=M;bestrow=inc
 if offers:
  R,batch=P.batch(heads,offers,min(mem,avail()),max(.001,budget-(perf_counter()-start)),'auto')
  for i,(v,M0,(label,mt))in enumerate(zip(R,models,labels)):
   iv=logR(v['relative_paid']);r=dict(label=label,bytes=len(M0.wire()),sha=h(M0.wire()),gate=list(M0.gate),paid_exact=list(map(str,iv)),paid_gain=list(map(float,iv)),ledger=mt);rows.append(r);print('actual',r,flush=True)
   if iv[0]>F(bestrow['paid_exact'][1]):winner=M0;bestrow=r
 P.close();z=winner.wire();assert h(z)==bestrow['sha'];Path('phase74_context_router_selected.bin').write_bytes(z)
 D=dict(scope='causal source-only context splitting, finite singleton-byte feature menu; numerical posterior auxiliary proposal, full directed score; no test data/global raw optimum',source_sha=h(raw),posterior=s,source_meta=meta,groups=summaries,proposal_count=len(proposal),proposals=proposal,actual=rows,batch=batch,selected=bestrow,selection_seconds=clocks-start,seconds=perf_counter()-t);Path('phase74_context_router_fit.json').write_text(json.dumps(D,indent=2));print('selected',bestrow,'seconds',D['seconds'],flush=True)
if __name__=='__main__':main()
