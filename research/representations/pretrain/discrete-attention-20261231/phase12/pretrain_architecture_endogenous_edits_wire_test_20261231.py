import numpy as np
from pretrain_architecture_finite_actions_20261231 import pack
from pretrain_architecture_endogenous_edits_wire_20261231 import deltas
def verify_wire():
 rng=np.random.default_rng(37);tested=0
 for m in (1,2,3,7,15):
  for k in (1,2,7):
    rows=rng.integers(m,size=(k,m));F=rows[rng.integers(k,size=256)].copy()
    E=np.zeros((m,256),np.uint8);E[:,0]=255
    W=deltas(F,E);old=len(pack(F,E))
    for a in rng.integers(256,size=3):
        for s in range(m):
            for v in range(m):
                G=F.copy();G[a,s]=v;assert W[a,s,v]==len(pack(G,E))-old
                tested+=1
 return tested
