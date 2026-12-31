"""Pure integer enclosure of the exterior-square source-forgetting certificate for the pinned SLM1.
NumPy int64 is used only after explicit worst-case overflow checks; square-root proposal is checked with integer inequalities.
"""
import numpy as np
from fractions import Fraction as F
from decimal import Decimal,localcontext,ROUND_CEILING
import math,time,json
def integer_certificate(cp):
    t=time.perf_counter();a,n,o,qs=parse(cp);K=qs[1].shape[0];bits=(np.iinfo(np.int64).bits-2)//2;W=1<<bits;limit=2**63-1;N=n*(n-1)//2;i,j=np.triu_indices(n,1);assert W*(1<<15)<=limit and (W+o+4)**2<limit
    def rb(q):
        ip=np.left_shift(np.ones(q.shape,dtype=np.int64),q.astype(np.int64));den=ip.sum(axis=-1,keepdims=True)
        v=ip*W;assert int(v.max())+int(den.max())<limit
        return v//den,(v+den-1)//den
    (el,eu),(gl,gu),(tl,tu),_=map(rb,qs)
    # Sum over operation at fixed x,i,j: all summands nonnegative, T<=W and sum_o ceil(WG)<=W+o.
    lo=np.zeros((K,n,n),np.int64);hi=lo.copy()
    for h in range(o):lo+=gl[:,h,None,None]*tl[h];hi+=gu[:,h,None,None]*tu[h]
    assert lo.min()>=0 and int(hi.max())<limit-W
    lo=lo//W;hi=(hi+W-1)//W;lo=(el.T[:,:,None]*lo)//W;hi=(eu.T[:,:,None]*hi+W-1)//W
    big=int(hi.max());assert big**2<limit
    B=np.zeros((N,N),np.int64);ncorrect=0
    for l,u in zip(lo,hi):
        d1=u[i[:,None],i]*u[j[:,None],j]-l[i[:,None],j]*l[j[:,None],i]
        d2=u[i[:,None],j]*u[j[:,None],i]-l[i[:,None],i]*l[j[:,None],j]
        d=np.maximum(np.maximum(d1,d2),0);r=np.sqrt(d.astype(float)).astype(np.int64)
        assert (int(r.max())+2)**2<=limit
        fix=r*r<d;r=r+fix.astype(np.int64);ncorrect+=int(fix.sum())
        assert np.all(r*r>=d) and np.all((r==0)|((r-1)*(r-1)<d)) # mathematically exact ceiling sqrt, regardless of floating seed
        assert int(B.max())+int(r.max())<=limit;B+=r
    assert N*int(B.max())<limit;rows=B.sum(axis=1);R=int(max(rows));L=254
    # v_j * 2^ex upper-bounds real vector. Shift upward to largest usable signed mantissa. No flush-to-zero risk.
    v=np.full(N,W,np.int64);ex=-bits;fallback=0
    for _ in range(L):
        if R*int(v.max())<=limit:z=B@v
        else:z=B.astype(object)@v.astype(object);fallback+=1
        m=int(max(z));assert m>0
        sh=m.bit_length()-bits
        if sh>0:
            # ceil division via quotient plus nonzero remainder to avoid overflow adding 2^sh-1.
            v=(z//(1<<sh)+((z%(1<<sh))!=0)).astype(np.int64)
        else:v=(z*(1<<(-sh))).astype(np.int64)
        ex+=sh-bits
    assert N*int(v.max())<=limit
    tv=F(int(sum(map(int,v))),2)*F(2)**ex;C=2*((K-1).bit_length()+15);kl=C*tv
    def out(r):
        with localcontext() as c:c.prec=7;c.rounding=ROUND_CEILING;return str(Decimal(r.numerator)/r.denominator)
    return dict(sha=EXPECTED,pair_states=N,suffix=L,scale_bits=bits,row_sum_max_scaled=R,largest_grid_entry_scaled=int(B.max()),mantissa_exponent_final=ex,bigint_fallback_steps=fallback,integer_sqrt_roundup_count=ncorrect,TV_upper_exact=[tv.numerator,tv.denominator],TV_upper=out(tv),KL_nats_upper_exact=[kl.numerator,kl.denominator],KL_nats_upper=out(kl),method='integer-only outward arithmetic; FP seed for sqrt checked by adjacent integer squares',wall_s=time.perf_counter()-t)
if __name__=='__main__':
    from pretrain_architecture_identifiability_slm_20261231 import parse,EXPECTED
    import sys
    print(json.dumps(integer_certificate(open(sys.argv[1],'rb').read()),sort_keys=True))
