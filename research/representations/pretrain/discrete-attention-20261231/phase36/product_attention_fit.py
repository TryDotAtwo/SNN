"""Joint positive multiplicative incidence factor birth, exact priced accept.
Same historical AQM base and raw FIT only. Seed sets from actual existing
features/global active support/immutable output-equivalence classes, then
all legal single key membership toggles and query/exponent reoptimization.
No global factor optimum claim."""
import sys,math,struct,time,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
from additive_attention_fit import readbay
from additive_attention_deploy import Decoder
from collections import defaultdict
def setwire(S,K):
 S=sorted(S);n=len(S);z=np.zeros(K,np.uint8);z[S]=1
 a=[b'\0'+struct.pack('<H',n)+np.asarray(S,dtype='<u2').tobytes(),b'\1'+np.packbits(z,bitorder='little').tobytes()]
 if n==K:a.append(b'\2')
 c=np.flatnonzero(z==0);a.append(b'\3'+struct.pack('<H',len(c))+c.astype('<u2').tobytes())
 return min(a,key=lambda p:(len(p),p))
def wire(base,F,K,mode):
 if not F:return base
 return (b'APM1'if mode=='product'else b'AQM1')+struct.pack('<H',len(base))+base+struct.pack('<H',len(F))+b''.join(struct.pack('<h',e)+setwire(V,K)+setwire(U,K)for e,V,U in F)
def exact_cert(events,old,new):
 return json.loads(subprocess.check_output(['./product_attention_cert',events,str(old),str(new)]))
def main(events,cp_path,head_path,cap,budget):
 st=time.perf_counter();K,T,x=load(events);D=Decoder(Path(cp_path).read_bytes());assert D.K==K
 incumbent=Path(head_path).read_bytes();n=struct.unpack_from('<H',incumbent,4)[0];base=incumbent[6:6+n];E=readbay(base,K)
 F=[(e,frozenset(V),frozenset(U))for e,V,U in D.F];assert len(F)>=1
 q=x['q'].astype(int);y=x['y'].astype(int);B=x['b'].astype(float)/2.**64;N,C=counts(K,T,x);alpha=np.exp2(E[q].astype(float));num0=alpha*B+C;den0=alpha+N
 ALL=frozenset(np.unique(q).tolist());Y=[np.flatnonzero(y==v)for v in np.unique(y)]
 def history(V):
  mask=np.isin(q,list(V)).astype(np.int64);N=np.cumsum(mask)-mask;C=np.zeros(T,np.int64)
  for I in Y:
   z=mask[I];C[I]=np.cumsum(z)-z
  return N,C
 def expansion(F,prod):
  M={}
  for e,V,U in F:
   old=list(M.items())
   M[(V,U)]=M.get((V,U),0.)+2.**e
   if prod:
    for (W,S),a in old:
     k=(V&W,U&S)
     if all(k):M[k]=M.get(k,0.)+2.**e*a
  return M
 # Existing one-factor AQM and APM are exactly the same. More than one
 # factor would need distinct matched incumbents; actual scope checks this.
 assert len(F)==1
 terms=expansion(F,True)
 for (V,U),a in terms.items():
  N,C=history(V);m=np.isin(q,list(U));den0+=a*m*N;num0+=a*m*C
 L0=np.log2(num0)-np.log2(den0)
 # All representable candidate e under the conservative 128-bit physical
 # numerator accumulator bound. Other signed16 e remain exact fallback,
 # not proven suboptimal. Raw byte base uses denominator 2^64.
 emin0=int(E.min());emax0=int(E.max());old_exps=[e for e,V,U in F];lane=128-64
 def admissible(e,mode):
  ex=old_exps+[e]+([e+u for u in old_exps]if mode=='product'else [])
  s=max(0,-emin0,*[-u for u in ex]);bound=(1<<(emax0+s))+(T+1)*((1<<s)+sum(1<<(u+s)for u in ex))
  return bound.bit_length()<=lane
 exps={mode:[e for e in range(-lane,lane+1)if admissible(e,mode)]for mode in ('additive','product')}
 assert all(exps.values())
 # Structural seed library, not a proof of global membership optimality.
 groups=defaultdict(set)
 for k in ALL:groups[int(D.ac['out'][k])if k<K-1 else -1].add(k)
 seeds={ALL,*[V&ALL for _,V,_ in F],*[frozenset(v)for v in groups.values()if len(v)>1]}
 seeds=sorted((v for v in seeds if v),key=lambda v:(len(v),tuple(sorted(v))))
 def deltas(V,mode):
  N,C=history(V);N=N.astype(float);C=C.astype(float)
  if mode=='product':
   for (W,U),a in terms.items():
    if not V&W:continue
    n,c=history(V&W);m=np.isin(q,list(U));N+=a*m*n;C+=a*m*c
  return N,C
 def chooseU(G,V,e,mode):
  old=len(incumbent);opt=None
  overhead=old+2+len(setwire(V,K))+3
  maxk=max(0,(cap-overhead)//2)
  sparse=np.flatnonzero(G>16)
  if len(sparse)>maxk:sparse=sparse[np.argsort(-G[sparse],kind='stable')[:maxk]]
  excluded=np.flatnonzero(G< -16)
  if len(excluded)>maxk:excluded=excluded[np.argsort(G[excluded],kind='stable')[:maxk]]
  choices=[frozenset(np.flatnonzero(G>0).tolist()),frozenset(sparse.tolist()),frozenset(range(K))-frozenset(excluded.tolist()),frozenset(range(K))]
  for U in set(choices):
   if not U:continue
   head=wire(base,F+[(e,V,U)],K,mode)
   if len(head)>cap:continue
   raw=float(G[list(U)].sum());gain=raw-8*(len(head)-old)
   if opt is None or (gain,raw,-len(head))>opt[:3]:opt=(gain,raw,-len(head),e,V,U,head)
  return opt
 def best_seed(V,mode):
  n,c=deltas(V,mode);best=None
  for e in exps[mode]:
   r=2.**e;g=np.bincount(q,weights=np.log2(num0+r*c)-np.log2(den0+r*n)-L0,minlength=K);v=chooseU(g,V,e,mode)
   if v and(best is None or v[:3]>best[:3]):best=v
  return best
 def toggle(best,mode):
  gain,raw,_,e,V,U,head=best;n,c=deltas(V,mode);r=2.**e;M=np.isin(q,list(U));idx=np.flatnonzero(M)
  s0=num0[idx];t0=den0[idx];nn=n[idx];cc=c[idx];l0=L0[idx]
  cur=best;count=0
  for k in sorted(ALL):
   W=V^{k}
   if not W:continue
   a,b=history({k});mult=np.ones(T)
   if mode=='product':
    for (W0,U0),v in terms.items():
     if k in W0:mult+=v*np.isin(q,list(U0))
   d=-1 if k in V else 1;n2=nn+d*mult[idx]*a[idx];c2=cc+d*mult[idx]*b[idx]
   head2=wire(base,F+[(e,W,U)],K,mode)
   if len(head2)>cap:continue
   count+=1;raw2=float(np.sum(np.log2(s0+r*c2)-np.log2(t0+r*n2)-l0,dtype=np.longdouble));val=raw2-8*(len(head2)-len(incumbent))
   trial=(val,raw2,-len(head2),e,W,U,head2)
   if trial[:3]>cur[:3]:cur=trial
   if time.perf_counter()-st>=budget:break
  return cur,count
 best={mode:None for mode in exps};evaluated={m:0 for m in exps}
 for V in seeds:
  for m in exps:
   z=best_seed(V,m);evaluated[m]+=1
   if z and(best[m] is None or z[:3]>best[m][:3]):best[m]=z
  if time.perf_counter()-st>=budget:break
 result=dict(scope='already-used small PG2600 memory FIT; exact matched additive/product; finite structural seeds and one key-edit pass, no global optimum',K=K,T=T,cap=cap,incumbent_bytes=len(incumbent),seed_count=len(seeds),seed_evaluated=evaluated,exponent_ranges={m:[min(v),max(v)]for m,v in exps.items()},arms={})
 for m,z in best.items():
  if z is None:continue
  count=0
  if time.perf_counter()-st<budget:
   z,count=toggle(z,m)
   if time.perf_counter()-st<budget:
    fresh=best_seed(z[4],m)
    if fresh and fresh[:3]>z[:3]:z=fresh
  p=Path('warpeace_product_'+m+'_candidate.bin');p.write_bytes(z[6]);cert=exact_cert(events,head_path,p)
  result['arms'][m]=dict(ranked_paid_gain=z[0],ranked_raw_gain=z[1],wire=len(z[6]),new_exponent=z[3],key_count=len(z[4]),query_count=len(z[5]),key_toggle_evaluated=count,intersection_key_count=len(z[4]&F[0][1]),intersection_query_count=len(z[5]&F[0][2]),cert=cert,sha=hashlib.sha256(z[6]).hexdigest());print(m,result['arms'][m],flush=True)
 if len(result['arms'])==2:result['product_vs_additive']=exact_cert(events,'warpeace_product_additive_candidate.bin','warpeace_product_product_candidate.bin')
 result['complete_sec']=time.perf_counter()-st;Path('warpeace_product_fit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),float(sys.argv[5]))
