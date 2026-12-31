"""Frozen SLM1 checkpoint-only contraction/precision applicability.
No raw data, no evaluation, no fitting; exact integer/rational arithmetic.
"""
from fractions import Fraction as F
from math import lcm,gcd
from pathlib import Path
import hashlib,struct,time,json

def read_cp(path,expect):
    b=Path(path).read_bytes()
    sh=hashlib.sha256(b).hexdigest()
    assert sh==expect and b[:4]==b"SLM1" and len(b)==8553
    L=struct.unpack_from("<H",b,4)[0];n,C=struct.unpack_from("<HH",b,6+L);K=L+int(L<256);p=10+L
    R=[]
    for m,z in ((n,K),(K,C),(C*n,n),(1,n)):
        N=m*z;q=int.from_bytes(b[p:p+(N+1)//2],"little");p+=(N+1)//2
        assert q>>(N*4)==0
        a=tuple(tuple(1<<((q>>(4*(i*z+j)))&15)for j in range(z))for i in range(m))
        R.append(a)
    assert p==len(b);return sh,L,n,C,K,R

def dyadic_old(e,beta,c):
    theta=1/c-1
    dmax=theta*e/(2+theta*(2-e))
    need=-((-dmax.denominator*beta.denominator)//(dmax.numerator*beta.numerator))
    p=(need-1).bit_length();D=1<<p
    assert 1/(D*beta)<=dmax and (not p or 2/(D*beta)>dmax)
    return p
def dyadic_cross(kappa,beta,c):
    theta=1/c-1
    def ok(p):
        x=(1<<p)*beta*theta-1
        return x>=0 and x*x>=kappa*(1+theta)**2
    hi=1
    while not ok(hi):hi*=2
    lo=0
    while lo<hi:
        p=(lo+hi)//2
        if ok(p):hi=p
        else:lo=p+1
    assert ok(lo)and(not lo or not ok(lo-1))
    return lo

def run(path,expect):
    t=time.perf_counter();sh,L,n,C,K,(E,G,T,pi)=read_cp(path,expect)
    Ed=tuple(map(sum,E));Ts=[];Td=[]
    for s in range(n):
        R=[T[o*n+s]for o in range(C)];d=lcm(*(sum(a)for a in R))
        Ts.append(tuple(tuple(x*(d//sum(a))for x in a)for a in R));Td.append(d)
    e_raw=F(1);e_norm=F(1);beta=F(1);kap=F(1);wi=None;wr=None;wb=None;we=None
    nratio=0;maxint=0;maxjoint=0
    for x,g in enumerate(G):
        A=[];R=[];g0=sum(g)
        for s in range(n):
            v=tuple(sum(g[o]*Ts[s][o][j]for o in range(C))for j in range(n));z=Td[s]*g0
            assert sum(v)==z and min(v)>0
            d=gcd(*v,z);v=tuple(q//d for q in v);z//=d
            A.append(v);R.append(z);maxint=max(maxint,max(v).bit_length(),z.bit_length())
            for j,w in enumerate(v):
                q=F(w,z)
                if q<beta:beta=q;wb=(x,s,j)
        # Actual joint and row-normalized column ratios, exact.
        for j in range(n):
            v=[F(A[s][j],R[s])for s in range(n)]
            p=min(v)/max(v)
            if p<e_norm:e_norm=p;we=(x,j)
            w=[v[s]*F(E[s][x],Ed[s])for s in range(n)]
            p=min(w)/max(w)
            if p<e_raw:e_raw=p;wr=(x,j)
            maxjoint=max(maxjoint,max(max(z.numerator.bit_length(),z.denominator.bit_length())for z in w))
        # Column pair ratio range, invariant to positive row/column scaling.
        for j in range(n):
            for k in range(j):
                lo=hi=0
                for s in range(1,n):
                    if A[s][j]*A[lo][k]<A[lo][j]*A[s][k]:lo=s
                    if A[s][j]*A[hi][k]>A[hi][j]*A[s][k]:hi=s
                    nratio+=2
                v=F(A[hi][j]*A[lo][k],A[hi][k]*A[lo][j])
                if v>kap:kap=v;wi=(x,hi,lo,j,k)
    out=[]
    for c in (F(9,10),F(99,100),F(999,1000)):
        p=dyadic_old(e_raw,beta,c);q=dyadic_old(e_norm,beta,c);r=dyadic_cross(kap,beta,c)
        out.append(dict(target=str(c),raw_eps_ticket_bits=p,row_norm_ticket_bits=q,cross_ticket_bits=r,
                        raw_eps_state_bytes=(1+n*p+7)//8,row_norm_state_bytes=(1+n*q+7)//8,cross_state_bytes=(1+n*r+7)//8))
    def fmt(a):return {"ratio":str(a),"decimal":float(a)}
    return dict(sha256=sh,bytes=8553,states=n,operations=C,raw_explicit_bytes=L,categories=K,
                raw_epsilon=fmt(e_raw),row_normalized_epsilon=fmt(e_norm),beta=fmt(beta),cross_ratio=fmt(kap),
                witnesses=dict(raw_epsilon=wr,row_normalized_epsilon=we,beta=wb,cross_ratio=wi),
                signed_ratio_comparisons=nratio,normalized_integer_row_bits_max=maxint,joint_entry_rational_bits_max=maxjoint,
                targets=out,seconds=time.perf_counter()-t,scope="checkpoint only; no raw score or new fit")
if __name__=="__main__":print(json.dumps(run("/tmp/asta_latent.Om1PpGui/latent.bin","de61cd6c051ed784ef95395c9315cb340ddd841e6f25e148b684c30cdf528c37")))
