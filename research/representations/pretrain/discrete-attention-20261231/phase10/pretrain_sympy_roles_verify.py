"""Independent scalar forward raw prediction vs vectorized score and structural tree on small, malformed inputs. No TRAIN corpus needed."""
from pretrain_sympy_raw_roles import evaluate,sources
from pretrain_sympy_roles_deploy import Source,tree
from pretrain_raw_tree_prefix import recover
import random,math,numpy as np
def run():
 r=random.Random(1741);pairs=[(4,17),(8,6),(90,33)];alphabet=[4,17,8,6,90,33,111]
 docs=[bytes(r.choices(alphabet,k=r.randrange(1,70))) for _ in range(32)];pre=sources(docs,pairs);B=pre[0];n=0;e=0.;ue=0.
 for mask in range(1,8):
  ps=[p for i,p in enumerate(pairs) if (mask>>i)&1]
  z=evaluate(pre,ps,mask)
  for k,b in z['by_mode'].items():
   w=bytes.fromhex(b['wire']);ll=0.
   for d in docs:
    source=Source(w);prev=256
    for y in d:
     vec=source.vec(B[prev]);ue=max(ue,abs(sum(vec)-1));ll+=math.log(vec[y]/B[prev,y]);source.observe(y);prev=y
    if k=='stack':
     parser=tree(w)
     for y in d:parser.observe(y)
     assert recover(parser.snapshot(),d)==d
   err=abs(ll-b['ll_gain']);e=max(e,err);assert err<2e-9
   n+=1
 return dict(candidate_mode_scores=n,docs=len(docs),max_raw_log_gain_error=e,max_mass_error=ue)
if __name__=='__main__':print(run())
