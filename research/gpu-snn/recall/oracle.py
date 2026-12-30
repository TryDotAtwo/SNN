"""Finite-design readout bound. Uses test labels only to bound an oracle.

The certificate is on *all* real affine functions of the stored normalized
binary32 count features, prior to rounding in a subsequent dot product.
See oracle.md for the inequality and assumptions on the numerical check.
"""
import argparse
from fractions import Fraction as F
from math import isqrt
import json
from pathlib import Path
import numpy as np
import torch

from witness import read_counts, profile
from paired import load


def gamma(n):
    # Use epsilon (twice binary64 unit roundoff) for the norm envelopes.
    t = F(n, 1 << 52)
    if t >= 1:
        raise ArithmeticError('dimension outside rounding model')
    return t / (1-t)


def contrasts(d, arm, cells):
    c = read_counts(d,arm)
    y = [int(row['target']) for row in load(d/'test.csv')]
    assert len(c)==len(y) and np.all(np.reshape(y,(-1,4))==[0,1,1,0])
    assert c.shape[-1]==len(cells)
    # The prefix has no interaction since each cue has two identical prefixes.
    assert np.array_equal(c[::2,:6],c[1::2,:6])
    divisor = (10*cells).astype(np.float32)
    def observed(i):
        # Exactly the normalization of normalize<false>: round to binary32
        # first, then use binary64 to preserve a signed sum of four values.
        return ((c[i::4,6:].astype(np.float32)*8) / divisor).astype(np.float64)
    u=observed(0)
    u-=observed(1)
    u-=observed(2)
    u+=observed(3)
    return torch.from_numpy(u.reshape(len(u),-1))


def inf(A):
    return float(A.abs().sum(1).max())


def one(A):
    return float(A.abs().sum(0).max())


def maximum(z):
    return float(z.abs().max())


def envelope(X,G,v,w,A):
    # Bound the error from an approximate inverse of the Gram matrix and
    # a nonzero normal-equation residual. No accuracy assumption on solve().
    m,p=X.shape
    nx=F(inf(X))/(1-gamma(p))
    cx=F(one(X))/(1-gamma(m))
    na=F(inf(A))/(1-gamma(p))
    ng=F(inf(G))/(1-gamma(p))
    nv=F(maximum(v))
    nw=F(maximum(w))
    eg=gamma(2*m)*cx*nx
    ev=gamma(m)*cx
    I=torch.eye(p,dtype=torch.float64)
    check=F(inf(I-A@G))/(1-gamma(p))
    eta=check+gamma(2*p+1)*(1+na*ng)+na*eg
    if eta>=1:
        raise ArithmeticError(f'inverse error {float(eta)}')
    inv=na/(1-eta)
    res=F(maximum(v-G@w))+gamma(2*p+1)*(nv+ng*nw)+ev+eg*nw
    # ||w-w*||_inf <= ||G_true^{-1}||_inf ||residual||_inf.
    # Also ||X(w-w*)||_inf^2 <= p ||G_true^{-1}||_inf res^2.
    root=1+isqrt(int(p*inv))
    err=gamma(2*p)*nx*nw+min(nx*inv,root)*res
    # ||X w*||^2 = v_true^T w*.
    sq=(F(float(v@w))+gamma(2*p)*p*nv*nw
        +p*ev*nw+p*(nv+ev)*inv*res)
    return eta,err,sq


def up(q):
    return float(np.nextafter(float(q),np.inf))


def certify(D):
    total=int(D.shape[0])
    # Keep the original trial order in the numerical witness.
    ids=torch.arange(total)
    steps=[]
    while len(ids):
        X=D[ids]
        cols=(X!=0).any(0)
        X=X[:,cols].contiguous()
        m,p=X.shape
        if p==0:
            return ids,steps,dict(kept=m,features=0,upper_bits=up(F(total-m,total)))
        if m<=p:
            raise ArithmeticError('no margin to certify after trimming')
        G=X.T@X
        v=X.sum(0)
        L=torch.linalg.cholesky(G)
        w=torch.cholesky_solve(v[:,None],L).flatten()
        z=X@w
        peak=maximum(z)
        steps.append(dict(m=m,p=p,projection=peak))
        print('PROJECTION',m,p,peak,flush=True)
        # Discarding a quartet sets its dual weight to zero and costs
        # one full bit in the bound. No performance selection is involved.
        if peak>=1:
            ids=ids[z.abs()<1]
            continue
        A=torch.cholesky_inverse(L)
        eta,err,sq=envelope(X,G,v,w,A)
        if F(peak)+err<1:
            assert sq>=0
            return ids,steps,dict(kept=m,features=p,max_projection=up(F(peak)+err),
                                  inverse_error=up(eta),projection_error=up(err),
                                  upper_bits=up((total-m+sq)/total))
        ids=ids[z.abs()+up(err)<1]
    raise ArithmeticError('empty certificate')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('data',type=Path)
    a.add_argument('out',type=Path)
    a.add_argument('--arm',default='joint')
    a.add_argument('--shape',type=Path,default=Path('.'))
    opt=a.parse_args()
    d,arm=opt.data,opt.arm
    cells=profile(opt.shape,arm)['cells']
    X=contrasts(d,arm,cells)
    opt.out.mkdir(exist_ok=True,parents=True)
    ids,steps,cert=certify(X)
    print('CERTIFIED',cert)
    prefix=opt.out/(arm+'-oracle')
    prefix.with_suffix('.json').write_text(json.dumps(dict(arm=arm,quartets=len(X),
                                      steps=steps,**cert),indent=2)+'\n')
    np.savetxt(str(prefix)+'-rows.txt',ids.numpy(),fmt='%d')
