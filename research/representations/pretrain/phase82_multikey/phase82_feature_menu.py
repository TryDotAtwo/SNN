from pathlib import Path
from phase82_multikey_model import MultiKey,Feature
from phase79_context_attention_model import ContextAttention,parse_base
import numpy as np, json,hashlib,time
def run():
 t=time.monotonic();r=Path('phase79_pg244_fit.raw').read_bytes();w=np.frombuffer(r,dtype=np.uint8);p=json.load(open('phase82_feature_proposal.json'));mapping=tuple(tuple(x) for x in p['mapping'])
 eq=MultiKey.read(Path('phase79_context_attention_selected.bin').read_bytes());f1,u1=eq.heads[0];d,cap,K,a,b=parse_base(eq.base);assert f1.d==1
 f2=Feature(1,mapping,mapping)
 # exact cumulative interval denominators with causal start keys, not trained frequencies.
 L=np.arange(256,dtype=np.int64)
 for a,x in mapping:L[a]=x
 D=np.zeros(256,np.int64);G=np.zeros(256,np.int64);D0=0;lo=None;hi=None;offs=np.arange(1,K+1)
 # Ratio range Dcurrent / Dnew, using exact integer bounds, drives dyadic ticket menu.
 for i in range(1,len(w)):
  ps=i-offs[:min(i,K)];D0+=len(ps);ps=ps[ps>0];a=w[ps-1]
  np.add.at(D,a,1);np.add.at(G,L[a],1)
  s=int(w[i-1]);g=int(G[L[s]])
  if not g:continue
  n=D0+u1*int(D[s]);v=(n+g-1)//g
  lo=v if lo is None else min(lo,v);hi=v if hi is None else max(hi,v)
 # finite dyadic menu includes ticket above maximum observed ratio and all lower positive tiers.
 U=[];u=1
 while u<=hi:u*=2;U.append(u//2)
 U.append(u)
 rows=[]
 for v in U:
  c=MultiKey(eq.base,tuple(sorted((eq.heads[0],(f2,v)))));z=c.wire();assert MultiKey.read(z)==c
  rows.append({'u':v,'code_bytes':len(z),'wire_hex':z.hex()})
 out={'scope':'FIT only actual structural feature checkpoints, source-derived ticket scale menu, no whole likelihood ranking','base_sha':hashlib.sha256(eq.wire()).hexdigest(),'q_donor_equal_map':mapping,'denominator_ratio_ceil_min':lo,'denominator_ratio_ceil_max':hi,'offers':rows,'seconds':time.monotonic()-t}
 Path('phase82_feature_menu.json').write_text(json.dumps(out,indent=2));print(len(rows),lo,hi,rows[0]['code_bytes'],out['seconds'])
if __name__=='__main__':run()
