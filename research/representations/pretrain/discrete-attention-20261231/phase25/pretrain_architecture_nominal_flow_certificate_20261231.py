"""Exact rational dual certificate for a frozen positive-fallback D-ticket row table under an actual K-key cap."""
from fractions import Fraction as F
from collections import defaultdict
import hashlib,json,time,base64
import numpy as np
def verify(B,raw,cp,K):
    start=time.perf_counter();g,d,q=dec_native(cp);n=len(q);D=int(sum(d));assert g and K>0;pos,rs,_,_,_=events(raw);where=dict(zip(map(int,pos),map(int,rs)));a={};b={}
    for t,x in enumerate(raw):
        if t%4096==0:B.reset()
        r=where.get(t)
        if r and r<=n:
            i=r-1;h=B.law(x);A=(D-g)*D*h.numerator;k=g*h.denominator;j=int(q[i,x]);z=A+k*j;idx=i,x
            if j<D:a[idx]=a.get(idx,F(1))*F(z+k,z)
            if j>0:b[idx]=b.get(idx,F(1))*F(z,z-k)
        B.observe(x)
    from operator import mul
    deficits=np.maximum(d.astype(object)-q.astype(object),0).sum(0);assert np.all(deficits<=K*d.astype(object)), "infeasible frozen row table";active={int(v) for v in np.flatnonzero((d>0)&(deficits==K*d))}
    # Constraints: M_b≥const*M_a, with M_0=1 (we use -1 as node ID); all M_b≥1.
    # For every row candidate for addition and candidate for removal, the resulting price ratio may not exceed one.
    e={(-1,v):F(1) for v in active};V=[-1]+sorted(active);one=F(1)
    for i,row in enumerate(q):
        lo={};hi={}
        for v,j in enumerate(row):
            if j<D:
                A=v if v in active and j<d[v] else -1;rho=a.get((i,v),one)
                if A not in lo or lo[A]<rho:lo[A]=rho
            if j:
                H=v if v in active and j<=d[v] else -1;rho=b.get((i,v),one)
                if H not in hi or hi[H]>rho:hi[H]=rho
        for x,L in lo.items():
            for y,U in hi.items():
                rr=L/U
                if (x,y) not in e or e[x,y]<rr:e[x,y]=rr
    M={v:one for v in V};iters=0
    for _ in range(len(V)):
        moved=False;iters+=1
        for (x,y),w in e.items():
            h=M[x]*w
            if h>M[y]:M[y]=h;moved=True
        if not moved:break
    ok=M[-1]==1 and all(M[y]>=M[x]*w for (x,y),w in e.items())
    assert ok,'Floating optimizer is not certified at exact rational baseline'
    # No need to ship giant marginal products—this deterministic checker reconstructs every rational from the sources.
    return dict(exact_global_fixed_default_gate=True,achieved_key_cap=K,denominator=D,gate=g,full_train_eligible=len(pos),potential_nodes=len(V),tight_value_budgets=len(active),collapsed_comparison_edges=len(e),bellman_ford_passes=iters,compressed_nontrivial_marginals_add=len(a),compressed_nontrivial_marginals_remove=len(b),max_potential_bit_length=max(max(z.numerator.bit_length(),z.denominator.bit_length()) for z in M.values()),wall_seconds=time.perf_counter()-start)

if __name__=='__main__':
    from pathlib import Path
    import numpy as np
    from pretrain_architecture_nominal_flow_bench_20261231 import dec_native,events,corpus74,load_frozen
    from pretrain_architecture_positional_background_20261231 import ExactWB
    import zlib
    c=load_frozen(Path(__file__).with_name('pretrain_architecture_nominal_flow_frozen_20261231.json'));B=ExactWB(zlib.decompress(base64.b64decode(c['wb_zlib_base64'])))
    print(json.dumps(verify(B,corpus74('train'),base64.b64decode(c['unpen']['cap1']),1),indent=2))
