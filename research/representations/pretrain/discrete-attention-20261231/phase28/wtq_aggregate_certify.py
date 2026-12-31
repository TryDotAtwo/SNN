"""Final frozen FIT exact interval certificates. No conditional reread."""
import json,hashlib,time
from pathlib import Path
from wtq_aggregate_preflight import split
from wtq_aggregate_deploy import load,pack
from wtq_grouped_certify import lnf,LN2,S,PREC
from wtq_grouped_attention import tokens
if __name__=='__main__':
 t=time.perf_counter();R=json.loads(Path('wtq_aggregate_freeze.json').read_text());D,V=split();base=Path('wtq_aggregate_base.bin').read_bytes();M=[];A=[]
 for a in R['arms']:
  p=Path('wtq_aggregate_'+a['name']+'.bin').read_bytes();assert hashlib.sha256(p).hexdigest()==a['sha'];cp=pack(base,p);Path('wtq_aggregate_'+a['name']+'_full.bin').write_bytes(cp);M.append(load(cp));A.append([0,0])
 N=0;maxbits=0;cache={}
 for idx,(q,p,y,g)in enumerate(D):
  if p not in cache:cache[p]=(Path('wikitablequestions_v102_train')/p).read_bytes()
  raw=cache[p];B=M[0].B.p(y);n=sum(len(x.split(b'\t'))for x in raw.splitlines())
  for j,m in enumerate(M):
   a=m.prior(tokens(q))[0]*B;d=max(len(z)for z in m.programs);bits=max(64,a.denominator.bit_length()-a.numerator.bit_length()+2+(d+2)*(n+1).bit_length()+(len(D)+1).bit_length());maxbits=max(maxbits,bits);l,u=m.interval(raw,q,y,1<<bits);assert 0<l<=u<=1;A[j][0]+=lnf(l)[0];A[j][1]+=lnf(u)[1]
   if idx==0:assert l<=m.probability(raw,q,y)<=u;N+=1
  if(idx+1)%1000==0:print('CHECK',idx+1,time.perf_counter()-t,flush=True)
 out=dict(docs=len(D),precision=PREC,max_mass_precision=maxbits,exact_single_query_checks=N,arms=[],seconds=time.perf_counter()-t)
 for a,L in zip(R['arms'],A):out['arms'].append(dict(name=a['name'],wire=a['wire'],nll=[-L[1]/S,-L[0]/S],integer_ll=[str(x)for x in L]))
 for i,j in [(0,1),(1,2)]:
  w=R['arms'][j]['wire']-R['arms'][i]['wire'];a=A[j][0]-A[i][1];b=A[j][1]-A[i][0];out[R['arms'][j]['name']+'_vs_'+R['arms'][i]['name']]=dict(raw_gain=[a/S,b/S],priced_gain=[(a-w*8*LN2[1])/S,(b-w*8*LN2[0])/S])
 Path('wtq_aggregate_certify.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
