"""Generic predictive-state MDL agglomeration, source proposal only.
All count tables exact; ideal enumerative code is numerical ranking, not model loss."""
from pathlib import Path
import numpy as np, json,time,hashlib,resource,math
from scipy.special import gammaln
from raw_lexical_odds import put
def logcode(C):
 # Encode weak histogram composition over fixed byte alphabet then one multinomial string.
 n=C.sum(axis=-1);m=C.shape[-1]
 return (gammaln(n+m)-gammaln(m)-gammaln(n+1)+gammaln(n+1)-gammaln(C+1).sum(axis=-1))/math.log(2)
def map_bytes(groups):
 rows=[(a,rep)for rep,ss in groups.items()for a in ss if a!=rep]
 return len(put(len(rows)))+sum(1+len(put(b))for a,b in rows)
def main():
 t=time.monotonic();raw=Path('phase79_pg244_fit.raw').read_bytes();w=np.frombuffer(raw,dtype=np.uint8)
 C=np.zeros((256,256),np.int64);np.add.at(C,(w[:-1],w[1:]),1)
 symbols=np.flatnonzero(C.sum(axis=1));G={int(a):{int(a)}for a in symbols};H={int(a):C[a].copy()for a in symbols};S={a:float(logcode(x))for a,x in H.items()}
 initial=sum(S.values())+8*map_bytes(G);history=[]
 while len(G)>1:
  ids=sorted(G);A=np.stack([H[a] for a in ids]);old=np.array([S[a] for a in ids])
  ni,nj=np.triu_indices(len(ids),1)
  merged=logcode(A[ni]+A[nj]);gain=old[ni]+old[nj]-merged
  # Canonical smallest representative. Exact change to sparse map fee computed from actual row encoding.
  before=map_bytes(G)
  c0=sum(len(x)-1 for x in G.values())
  extra=[]
  for ii,jj in zip(ni,nj):
   a,b=ids[ii],ids[jj];new_count=c0+1
   # all members of group b now override to a; old members except b already had records.
   change=len(put(new_count))-len(put(c0))+(1+len(put(a)))+(len(G[b])-1)*(len(put(a))-len(put(b)))
   extra.append(8*change)
  gain-=np.asarray(extra)
  k=int(np.argmax(gain));val=float(gain[k]);a,b=ids[ni[k]],ids[nj[k]]
  if val<=0:break
  G[a]|=G.pop(b);H[a]+=H.pop(b);S[a]=float(merged[k]);S.pop(b)
  assert map_bytes(G)==before+extra[k]//8
  history.append({'merge':[a,b],'n_groups':len(G),'incremental_proxy_bits':val,'map_bytes':map_bytes(G),'proxy_gain':initial-sum(S.values())-8*map_bytes(G)})
 rows=sorted((a,rep) for rep,ss in G.items()for a in ss if a!=rep)
 result={'scope':'FIT only, exact transition histograms and ideal enumerative MDL agglomeration as feature proposal; not full latent model likelihood','source_sha':hashlib.sha256(raw).hexdigest(),'states':len(symbols),'groups':len(G),'mapping':rows,'map_bytes':map_bytes(G),'proxy_gain':initial-sum(S.values())-8*map_bytes(G),'history':history,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase82_feature_proposal.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items()if k not in ('history','mapping')})
if __name__=='__main__':main()
