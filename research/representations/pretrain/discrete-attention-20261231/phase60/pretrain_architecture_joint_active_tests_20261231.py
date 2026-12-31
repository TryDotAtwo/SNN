from fractions import Fraction as F

from pretrain_architecture_active_raw_20261231 import ActiveDoc
from pretrain_architecture_raw_relation_fit_20261231 import Params,Tok
from pretrain_architecture_joint_active_20261231 import solve,make_boundary
from pretrain_architecture_nested_marks_20261231 import MarkPolicy
from random import Random
rng=Random(121);tests=0
for c in range(20):
 source=bytes(rng.randrange(3)+97 for _ in range(12));query=source[c%6:c%6+5];D=ActiveDoc(source,query)
 g=bytes([97+c%3]);p=Params(Tok(),0,(1,1),0,0,cues={(0,g):1,(1,g):1},sigma=F(1,2))
 a=D.prepare(p);names={(x,y):k for x,y,k in D.query_spans}
 E=[(x,y,F(1,4),rng.randrange(2)==0) for x in range(len(query)) for y in range(x+1,len(query)+1) if y==x+1 or rng.randrange(3)==0]
 J=MarkPolicy().construct(query,E,p,lambda x,y:names[x,y])
 for mode in ('left','right','auto'):
  K,info=J.as_factors(mode=mode);assert K.pairs()==J.pairs();tests+=1
 if a.W:
  B,info=make_boundary(a);expected=sum(v*B.kernel(x,y) for (x,y),v in J.pairs().items())
 else:expected=J.diagmass()
 for route in ('boundary','scc','auto'):
  u=solve(a,J,route=route);assert u['hit']==expected,(c,route,u,expected);tests+=1
print('active nested fallback controls PASS',tests)

