"""General exact stopped-expert simplex certificate using prior aligned
source charts. Explicitly combines strong direct detached and linked
same-provider controls; no raw replay or new graph family.
"""
from fractions import Fraction as F
from pathlib import Path
import sys,time,struct,json,resource
import numpy as np
from scipy.optimize import minimize
from phase330_completed_span_panel import dy
from predictive_state_operations import ticks,ln2_ticks

def source(path):
    return tuple((F(h,n)*dy(a,b),F(h,n)*dy(c,d))if n else(F(1),F(1))for h,n,a,b,c,d in struct.iter_unpack('<QQQqQq',Path(path).read_bytes()))
def main(sec,out,paths):
    t=time.monotonic();R=tuple(map(source,paths));N=len(R[0]);assert all(len(r)==N for r in R);K=len(R);X=np.array([[float((a+b)/2)-1 for a,b in r]for r in R]);
    # Floating proposal only. Exact tangent certificate independent of convergence.
    def loss(w):return -np.log1p(w@X).mean()
    def jac(w):return -(X/(1+w@X)).mean(axis=1)
    from scipy.optimize import Bounds,LinearConstraint
    D=1<<N.bit_length();
    # Start at the strongest complete single-expert numeric point.
    Z=[]
    for j in range(K):
        lo,hi=0.,1-1/D
        for _ in range(D.bit_length()+1):
            m=(lo+hi)/2;g0=np.mean(X[j]/(1+m*X[j]));
            if g0>0:lo=m
            else:hi=m
        y=np.zeros(K);y[j]=(lo+hi)/2;Z.append(y)
    x0=min(Z,key=loss);r=minimize(loss,x0,jac=jac,method='SLSQP',bounds=Bounds(np.zeros(K),np.full(K,1-1/D)),constraints=[LinearConstraint(np.ones((1,K)),[0],[1-1/D])]);x=np.clip(min((r.x,x0),key=loss),0,1);z=[max(0,int(round(v*D)))for v in x];
    while sum(z)>=D:z[max(range(K),key=lambda k:z[k])]-=1
    w=tuple(F(v,D)for v in z);S=1<<24;raw=[0,0];g=[[0,0]for _ in R]
    for i,vals in enumerate(zip(*R,strict=True)):
        if i%1024==0 and time.monotonic()-t>sec:raise TimeoutError('actual aligned source certificate deadline')
        a=1+sum(p*(lo-1)for p,(lo,hi)in zip(w,vals));b=1+sum(p*(hi-1)for p,(lo,hi)in zip(w,vals));assert 0<a<=b;raw[0]+=ticks(a,24)[0];raw[1]+=ticks(b,24)[1]
        for j,(l,h) in enumerate(vals):
            lo=(l-1)*S/(a if l<1 else b);hi=(h-1)*S/(a if h>1 else b);g[j][0]+=lo.numerator//lo.denominator;g[j][1]+=-((-hi.numerator)//hi.denominator)
    candidates=[]
    for i in range(-1,K):
        v=[F(int(i==j))-p for j,p in enumerate(w)];candidates.append(sum(q*g[j][int(q>0)]for j,q in enumerate(v)))
    δ=max(F(0),*candidates);l2,h2=ln2_ticks(24);du=δ*S/l2;upper=raw[1]-((-du.numerator)//du.denominator)
    B=dict(scope='all real proper convex stopped expert rates, exact directed tangent to aligned source, no physical code price or global architecture claim',events=N,weights=[[a.numerator,a.denominator]for a in w],raw_bits=[a/S for a in raw],all_rate_raw_upper_bits=upper/S,gradient_ticks=g,numeric_proposal_converged=bool(r.success),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2],sys.argv[3:]),indent=2))
