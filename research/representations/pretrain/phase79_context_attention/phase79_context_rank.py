"""Source-only candidate proposals for causal context-weighted donor attention.
Exact donor eligibility and first-byte inclusive counts; FP first-byte log
score only ranks proposals. Whole renewal raw likelihood remains authority.
"""
from pathlib import Path
from collections import Counter,deque,defaultdict
from fractions import Fraction as F
from time import perf_counter
from hashlib import sha256
from raw_lexical_odds import put
import numpy as np,json,resource,math

def h(z):return sha256(z).hexdigest()
def rows(raw,d,K):
 N=len(raw);D=np.zeros(N,dtype=np.int64);C=np.zeros(N,dtype=np.int64);G={}
 for i in range(d,N):
  x=raw[i-d:i]if d else b'';g=G.get(x)
  if g is None:g=[0,Counter(),deque(maxlen=K)];G[x]=g
  n,V,Q=g;c=raw[i];a=K*n;b=K*V[c]
  for j,y in reversed(Q):
   r=i-j
   if r>=K:break
   z=K-r;a-=z
   if y==c:b-=z
  D[i]=a;C[i]=b;g[0]+=1;V[c]+=1;Q.append((i,c))
 assert np.all(C<=D);return D,C,len(G)
def main():
 t=perf_counter();raw=Path('phase79_pg244_fit.raw').read_bytes();J=json.load(open('phase79_pg244_fit_meta.json'));assert h(raw)==J['raw_sha'];r=json.load(open('phase79_pg244_ppm_result.json'));K=r['best']['K'];b=json.load(open('phase79_pg244_ppm_base_selection.json'));ds=tuple(sorted({x['depth']for x in b['rows']if x['depth']>0}));D0,C0,n0=rows(raw,0,K);V=[];B=(C0>0)&(D0>0);base=np.log2(C0[B].astype(np.float64)/D0[B]);B0=len(Path('phase79_pg244_ppm_copy.bin').read_bytes())
 for d in ds:
  u=perf_counter();D,C,n=rows(raw,d,K);assert np.all(D<=D0)and np.all(C<=C0);P=D>0;# dyadic tickets spanning the actual observed relative context availability.
  ratios=D0[P].astype(np.float64)/D[P];tiers=tuple(sorted({0,*(int(x)for x in np.ceil(np.log2(ratios))) }));# float tier is proposal only, no exclusions.
  U=tuple(1<<k for k in tiers if k>=0);A=[];f0=C0[B].astype(np.float64);d0=D0[B].astype(np.float64);fc=C[B].astype(np.float64);dc=D[B].astype(np.float64)
  for x in U:
   # Full physical wrapper CP length for same code + d,u, fixed magic4,
   # ULEB embedded length and actual 2 fields.
   fee=4+len(put(B0))+len(put(d))+len(put(x));v=float(np.sum(np.log2((f0+x*fc)/(d0+x*dc))-base))-8*fee;A.append(dict(u=x,proposal_paid=v,extra_bytes=fee))
  A.sort(key=lambda x:-x['proposal_paid']);q=dict(d=d,context_groups=n,active=int(P.sum()),positive_matching=int((C>0).sum()),mean_context_donor_fraction=float(np.mean(D[P]/D0[P]))if np.any(P)else 0,offered_tickets=len(U),proposals=A,seconds=perf_counter()-u);V.append(q);print(d,'active',q['active'],'best',A[0]if A else None,'sec',q['seconds'],flush=True)
 V.sort(key=lambda x:-(x['proposals'][0]['proposal_paid']if x['proposals']else -math.inf));J=dict(scope='exact causal first-byte donor eligibility/counts, numerical proposal only; no model fitting/test or global raw ranking',source_sha=h(raw),raw_bytes=len(raw),K=K,base_depth=r['base']['depth'],depths=ds,score_rows=V,seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase79_context_rank_result.json').write_text(json.dumps(J,indent=2));print('complete',J['seconds'],[(r['d'],r['proposals'][0])for r in V[:5]],flush=True)
if __name__=='__main__':main()
