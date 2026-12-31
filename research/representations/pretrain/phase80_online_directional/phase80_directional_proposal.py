"""FIT only: directional query map from complete causal first-byte likelihood.
Exact integer counts; log score is a proposal, not the whole model selection."""
from pathlib import Path
import numpy as np, json,time,hashlib,resource
from phase79_context_attention_model import ContextAttention,parse_base,put
from phase80_directional_model import Directional
def main():
 t=time.monotonic()
 r=Path('phase79_pg244_fit.raw').read_bytes();w=np.frombuffer(r,dtype=np.uint8)
 base=Path('phase79_context_attention_selected.bin').read_bytes();q=ContextAttention.read(base);assert q.depth==1
 D,cap,K,a,b=parse_base(q.base);u=q.ticket
 # previous donor starts p>0 keyed by w[p-1]; p=0 excluded from keyed term.
 # Every advance i adds one interval of admissible length at p=i-j, 1<=j<=K.
 # D0/F0 include p=0. Keyed D/F count exact weighted interval multiplicities.
 Dk=np.zeros(256,np.int64);Fk=np.zeros((256,256),np.int64)
 F0=np.zeros(256,np.int64);D0=0
 L=np.zeros((256,257),np.float64);occ=np.zeros(256,np.int64)
 offs=np.arange(1,K+1)
 for i in range(1,len(w)):
  ps=i-offs[:min(i,K)];xs=w[ps]
  np.add.at(F0,xs,1);D0+=len(ps)
  ps=ps[ps>0];ks=w[ps-1];xs=w[ps]
  np.add.at(Dk,ks,1);np.add.at(Fk,(ks,xs),1)
  x=int(w[i]);s=int(w[i-1]);occ[s]+=1
  f=int(F0[x])
  # When uniform and all channels are zero, raw COPY first-byte law is 0 for every key.
  # Skip that common zero factor in this proposal; no authority for full likelihood.
  if not f:continue
  v=np.log2(f+u*Fk[:,x])-np.log2(D0+u*Dk)
  un=np.log2(f)-np.log2(D0)
  L[s,:256]+=v-v[s];L[s,256]+=un-v[s]
 choices=[]
 for s in np.flatnonzero(occ):
  opts=[]
  for b in range(257):
   if b==s:continue
   cost=8*(1+len(put(b)));gain=float(L[s,b])-cost
   opts.append((gain,b,cost,float(L[s,b])))
  val,b,cost,gross=max(opts)
  if val>0:choices.append((int(s),b,val,gross,cost,int(occ[s])))
 # Incremental prefix fee and sparse map header is charged when forming the actual offers.
 choices.sort(key=lambda x:x[2],reverse=True)
 candidates=[]
 for n in range(1,len(choices)+1):
  rows=tuple(sorted((x[0],x[1]) for x in choices[:n]))
  m=Directional(base,rows);wire=m.wire()
  gain=sum(x[3] for x in choices[:n])-8*(len(wire)-len(base))
  candidates.append({'count':n,'paid_proxy':gain,'code_bytes':len(wire),'wire_hex':wire.hex()})
 out={'scope':'FIT proposal only; no full latent score, no holdout access','source_sha':hashlib.sha256(r).hexdigest(),'base_sha':hashlib.sha256(base).hexdigest(),'rows':choices,'candidates':candidates,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase80_directional_proposal.json').write_text(json.dumps(out,indent=2))
 print('rows',len(choices),'best',max(candidates,key=lambda x:x['paid_proxy']) if candidates else None,flush=True)
if __name__=='__main__':main()
