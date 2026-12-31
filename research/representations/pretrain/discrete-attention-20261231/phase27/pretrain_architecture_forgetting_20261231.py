"""Outward binary64 certificate of finite-horizon expected influence on an actual strictly positive low-bit source.
Requires CPython/NumPy IEEE-754 round-to-nearest operations and correctly rounded sqrt, no FTZ arithmetic.
Input companion identifiability_slm.py / trained SLM1 bytes; no corpus. The explanatory spectral radius is not the certificate.
"""
import time,json
import numpy as np
def certify(cp):
    t=time.perf_counter();a,n,o,qs=parse(cp);K=qs[1].shape[0];pairs=np.triu_indices(n,1);i,j=pairs;N=len(i)
    def up(v):return np.nextafter(v,np.inf)
    def dn(v):return np.maximum(0.,np.nextafter(v,-np.inf))
    def boundrows(q):
        ip=np.left_shift(np.ones(q.shape,dtype=np.int64),q.astype(np.int64));den=ip.sum(axis=-1,keepdims=True)
        assert np.all(den < 2**53)
        v=ip.astype(float)/den.astype(float);return dn(v),up(v)
    (el,eu),(gl,gu),(tl,tu),_=map(boundrows,qs)
    lo=np.zeros((K,n,n));hi=lo.copy()
    for h in range(o):
        lo=dn(lo+dn(gl[:,h,None,None]*tl[h]));hi=up(hi+up(gu[:,h,None,None]*tu[h]))
    lo=dn(el.T[:,:,None]*lo);hi=up(eu.T[:,:,None]*hi)
    B=np.zeros((N,N),float)
    for l,u in zip(lo,hi):
        # Include both signs for each determinant. Opposite corners in the enclosure are independent relaxations, hence safe.
        a=up(up(u[i[:,None],i]*u[j[:,None],j])-dn(l[i[:,None],j]*l[j[:,None],i]))
        b=up(up(u[i[:,None],j]*u[j[:,None],i])-dn(l[i[:,None],i]*l[j[:,None],j]))
        z=np.maximum(np.maximum(a,b),0.)
        B=up(B+up(np.sqrt(z)))
    assert np.min(B)>0 and np.all(np.isfinite(B))
    # For m nonnegative normal terms, rounded sum in any order understates true sum by factor no worse than (1−m*eps), conservatively eps=2^-52.
    def positive_sum_up(M): 
        m=M.shape[-1];z=M.sum(axis=-1);assert np.all(z>np.finfo(float).tiny) and m<2**51
        return up(z/(1-m*2.**-52))
    v=np.ones(N);L=254
    for _ in range(L):
        z=up(B*v[None,:]);assert np.all(z>np.finfo(float).tiny);v=positive_sum_up(z)
    tv=float(up(0.5*positive_sum_up(v)));C=2*((K-1).bit_length()+15);kl=float(up(C*tv))
    # exact dyadic upper emitted as integer ratio; human upward decimal rounded from that binary64 endpoint, not nearest decimal.
    from decimal import Decimal,localcontext,ROUND_CEILING
    def readable(x):
        n,d=x.as_integer_ratio()
        with localcontext() as c:c.prec=6;c.rounding=ROUND_CEILING;return str(Decimal(n)/d)
    return dict(wire=len(cp),sha=EXPECTED,states=n,categories=K,pair_states=N,suffix=L,uniform_prior_upper=True,elementwise_B_upper_min=float(np.min(B)),elementwise_B_upper_max=float(np.max(B)),B_row_sum_max_informative_only=float(np.max(B.sum(axis=1))),B_spectral_radius_informative_only=float(max(abs(np.linalg.eigvals(B)))),TV_upper=readable(tv),TV_upper_exact_dyadic=list(tv.as_integer_ratio()),KL_nats_upper=readable(kl),KL_upper_exact_dyadic=list(kl.as_integer_ratio()),osc_log_ratio_upper_nats=C,nonnegative_bound_matvecs=L,scope='probabilities from fitted SLM1, any entering prior, upper for learning first byte via hypothesis hidden-state reveal; not corpus quality',wall_s=time.perf_counter()-t)
if __name__=='__main__':
    import sys
    from pretrain_architecture_identifiability_slm_20261231 import parse,EXPECTED
    print(json.dumps(certify(open(sys.argv[1],'rb').read()),sort_keys=True))
