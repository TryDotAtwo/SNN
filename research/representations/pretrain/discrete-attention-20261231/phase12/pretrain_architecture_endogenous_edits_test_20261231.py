import numpy as np,json
from pretrain_architecture_endogenous_edits_20261231 import indexed,exogenous,replay
def test():
 g=np.random.default_rng(168);cases=0;checked=0;overlap=0;err=0
 for m in (1,2,3,5,7):
  for T in (1,2,3,7,31):
   for A in (1,2,4):
    x=g.integers(A,size=T);F=g.integers(m,size=(A,m));L=g.integers(-100,101,size=(T,m))
    i,z=indexed(x,F,L);e,o=exogenous(x,F,L);assert np.array_equal(i,e) and z['triggers']==o['triggers'];orig=replay(x,F,L,0,0,F[0,0])
    for a in range(A):
     for s in range(m):
      for v in range(m):
       d=replay(x,F,L,a,s,v)-orig;assert d==i[a,s,v];checked+=1
    cases+=1;overlap+=z['triggers']
 return dict(cases=cases,counterfactuals=checked,trigger_visits=overlap,arithmetic='integer-valued exactly representable loss')
