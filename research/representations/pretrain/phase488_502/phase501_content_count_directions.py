"""All-use signed neutral derivatives, across every exposed content type.
Directed dyadic boxes; query presence or unconditional are physical offers.
Ranking only, not a finite-rate exclusion or admission.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from pathlib import Path
import pickle,json,time
from raw_context_type_tree import read
from raw_context_type_projection import Codec,read_overrides
from recovered_source_base import u
from causal_native_package import blob

def main():
 st=time.monotonic();S,R=pickle.load(open('phase500_content_count_moments.private.bin','rb'));D=pickle.load(open('phase484_content_type_source.private.bin','rb'));T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());L=pickle.load(open('phase488_distributional_types.private.bin','rb'))
 # inspect actual source vocabulary order rather than assume an external roster
 V=tuple(D['vocab']) if 'vocab' in D else tuple(D['vocabulary']);K=max(L)+1 if not isinstance(L,dict) else max(L.values())+1
 C=Codec(V,T,K,O); A=defaultdict(lambda:[0,0,0,0]);
 def fl(x):return x.numerator//x.denominator
 def ce(x):return -fl(-x)
 for r in R:
  P=r['direct'];D0=r['raw'];H=r['context_target'];w=r['raw_weight'];assert P[0]>0
  h=(fl(w*H[0]/P[1]*S),ce(w*H[1]/P[0]*S));d=(fl(w*D0[0]/P[1]*S),ce(w*D0[1]/P[0]*S));N=dict(r['target_counts']);M={a:(l,v)for a,l,v in r['expect']};Q=(None,)+tuple(a for a,n in r['query']);
  for beta in set(M)|set(N):
   n=N.get(beta,0);ml,mh=M.get(beta,(0,0));lo=n*h[0]-(d[1]*mh+S-1)//S;hi=n*h[1]-d[0]*ml//S
   for alpha in Q:
    a=A[alpha,beta];a[0]+=lo;a[1]+=hi;a[2]+=1;a[3]+=bool(n and H[1]);
 B=[]
 for (a,b),(l,h,m,j) in A.items():
  g=max(l,-h);sign=1 if l>=-h else -1; cp,mp=C.projection('distributional',tuple(v for v in (a,b) if v is not None));
  # Physical unit operation, q predicate, selected content type and rational 2/1 or 1/2.
  wire=b'TCW1'+blob(cp)+bytes([a is not None])+(u(mp[a])if a is not None else b'')+u(mp[b])+u(2 if sign>0 else 1)+u(1 if sign>0 else 2)
  B.append((a,b,l,h,m,j,len(wire)*8,sign,g))
 B.sort(key=lambda x:F(x[-1],max(1,x[-3])),reverse=True)
 pickle.dump((S,B),open('phase501_content_count_directions.private.bin','wb'))
 out={'scope':'All complete neutral signed derivative boxes, projected standalone code fee (physical candidate 2 or 1/2), rank for acquisition, no finite admission or exclusion','frames':len(R),'rows':len(B),'token_type_count':K,'positive_direction':sum(x[-1]>0 for x in B),'top20_aggregate':[{'alpha':a,'beta':b,'lo':l/S,'hi':h/S,'support':m,'hit_frames':j,'fee_bits':fee,'sign':sign,'lower_abs_derivative':g/S}for a,b,l,h,m,j,fee,sign,g in B[:20]],'seconds':time.monotonic()-st}
 Path('phase501_content_count_directions.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
