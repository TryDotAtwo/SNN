"""All-input reachable state analysis for the frozen 8-wire binary recurrent model."""
from collections import Counter
from affine_typed_hull import addbasis
W=[[64,0,64,0],[17,0,64,0],[4,0,64,0],[1,0,64,0],[15,0,20,0],[64,0,4,0],[70,0,0,0],[0,64,0,0]]
def par(x):return x.bit_count()&1
def step(x,z):return sum((par(B&x)^par(M&z)^((par(G&x)^p)&(z>>j&1)))<<j for j,(B,M,G,p) in enumerate(W))
T=[[step(x,z) for z in range(256)] for x in range(256)]
R={0};Q=[0]
for z in Q:
    for x in range(256):
        t=T[x][z]
        if t not in R:R.add(t);Q.append(t)
counts=Counter();ranks=Counter();masks=Counter();bad=0;num=0;fixed=0
for c in range(256):
    S={T[c][z] for z in R};counts[len(S)]+=1;num+=len(S);o=min(S);B={}
    for z in S:addbasis(B,z^o)
    ranks[len(B)]+=1
    m=sum(int(M!=0 or (par(G&c)^p)!=0)<<j for j,(_,M,G,p) in enumerate(W))
    masks[m.bit_count()]+=1
    # Non-memory bits determined from current byte alone.
    d=step(c,0)&~m;fixed+=8-m.bit_count()
    assert all(z&~m==d for z in S)
    assert len(S)<=1<<m.bit_count()
    if len(B)!=m.bit_count():bad+=1
print(dict(global_reachable=len(R),typed_actual_state_count_incl_BOS=num+1,full_table_states=257*256,per_context_reachable_size=dict(counts),per_context_affine_rank=dict(ranks),native_dynamic_mask_bits=dict(masks),structural_mask_exact_affine_rank_contexts=256-bad,mean_dynamic_bits=sum(k*v for k,v in masks.items())/256,raw_control_excluded=True))
