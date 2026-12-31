"""Checks source-class MAP with proper code, full streaming TRAIN likelihood, relative memory obstruction."""
import numpy as np,itertools,math,hashlib,base64
from collections import deque
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from pretrain_architecture_fiber_growth_20261231 import lengths,assign,route_bits,grouptrace
from pretrain_architecture_fiber_growth_codec_20261231 import Model
def exhaustive():
 rng=np.random.default_rng(113);queries=assignments=0
 for K in range(1,11):
    C=lengths(K)
    for d in (rng.integers(-20,20,size=K),rng.integers(-1,1,size=K),np.zeros(K,int)):
        obs=np.r_[-1,np.arange(K)];best=-np.inf
        for mask in itertools.product([False,True],repeat=K):
            b=np.array(mask,bool);assert len(route_bits(b))==C[b.sum()]
            q=float(b@d)-len(route_bits(b))*8*math.log(2);best=max(best,q);assignments+=1
        s=assign(np.r_[0,d],obs,K,C);q=float(s@d)-len(route_bits(s))*8*math.log(2);assert abs(q-best)<1e-8;queries+=1
 return dict(problems=queries,cost_and_policy_checks=assignments)
def independent(raw,full,base_ll,gain):
 z=Model(full);F=np.array(z.B.f);m=F.shape[1];st=0;bit=0;x=np.frombuffer(raw,np.uint8).astype(int);S=[];lp=0.;pairs=set();evid=set()
 for t,a in enumerate(x):
    if t%4096==0:z.reset();st=0;bit=0
    S.append(st);w,n=z.masses();lp+=math.log(w[a])-math.log(n);pairs.add((st,bit));evid.add((st,int(a)))
    assert (z.B.state,z.b)==(st,bit)
    st0=st;st=F[a,st]
    if st==z.anchor:bit=int(z.mask[z.lu[a,st0]])
    z.observe(a)
 assert abs(lp-base_ll-gain)<1e-6
 # Reachable states via actual raw-symbol program without resets after initialization.
 reach={(0,0)};Q=deque(reach)
 while Q:
    h,b=Q.popleft()
    for a,B in enumerate(F):
        nh=int(B[h]);nb=int(z.mask[z.lu[a,h]]) if nh==z.anchor else b
        if (nh,nb) not in reach:reach.add((nh,nb));Q.append((nh,nb))
 both={h for h in range(m) if (h,0) in reach and (h,1) in reach}
 diff=dict(z.ee.get(0,{})),dict(z.ee.get(1,{}));sig=len(set(diff[1].get(y,0)-diff[0].get(y,0) for y in range(256)))>1
 def cycle(allow):
    # BFS for an explicit common return word keeping both bits distinct and the base state identical.
    for h in sorted(both):
        seen={h:b''};queue=deque([h])
        while queue:
            s=queue.popleft()
            for a,row in enumerate(F):
                if not allow(s,a):continue
                v=row[s]
                if v==z.anchor:continue
                path=seen[s]+bytes([a])
                if v==h:return dict(state=h,cycle_byte_ids=list(path),length=len(path))
                if v not in seen:seen[v]=path;queue.append(v)
    return None
 return dict(train_stream_ll=lp,train_direct_gap_nat=lp-base_ll,internal_error=abs(lp-base_ll-gain),train_pairs=len(pairs),reachable_pairs=len(reach),both_at_same_base_state=len(both),readout_contrast_distinct=sig,unrestricted_cycle=cycle(lambda s,a:True),cycle_from_individually_observed_arcs=cycle(lambda s,a:(s,a) in evid))
