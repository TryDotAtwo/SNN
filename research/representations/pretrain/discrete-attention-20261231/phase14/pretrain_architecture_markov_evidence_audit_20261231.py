"""Independent tiny real-curvature check and all-rational path-bound checks. No evaluation data."""
import numpy as np,math,itertools
from fractions import Fraction as Fr
from pretrain_architecture_markov_evidence_geometry_20261231 import geometry,kernels
def curvature():
 F=np.array([[(s+(y%3)+1)%3 for y in range(256)] for s in range(3)]);P=np.array([[1+(s+1)*(j%5) for j in range(256)] for s in range(3)],float);P/=P.sum(1)[:,None]
 docs=[bytes(a) for a in [(0,1,0,2),(2,2,1),(0,3),(1,2,0,3),(3,3,3),(2,2,3)]]
 G=geometry(docs,F,P);allx=np.zeros(256);v=np.array([2,-1,.5,1]);allx[G['J']]=v
 def prob(t):
    M=kernels(F,P,np.exp(t*allx));l,h=np.linalg.eig(M);j=np.argmax(l.real);H=h[:,j].real;H/=H[0];lam=float(l[j].real)
    return t*(np.stack([np.bincount(np.frombuffer(b,np.uint8),minlength=256) for b in docs])@allx)+np.log(H[G['end']])-G['lens']*math.log(lam)
 def obj(t):return float((np.logaddexp(prob(t),prob(-t))-math.log(2)).sum())
 d=2**-8;num=(-obj(2*d)+16*obj(d)-30*obj(0)+16*obj(-d)-obj(-2*d))/(12*d*d);ana=float(v@G['H']@v)
 assert abs(num-ana)<1e-6;return dict(hessian_direction=ana,independent_fourth_order_fd=num,absolute_difference=abs(num-ana))
def exact():
 P=[[Fr(1,2),Fr(1,4),Fr(1,4)],[Fr(1,4),Fr(1,4),Fr(1,2)]];F=[[0,1,0],[1,0,1]];K=[0,1,0];H=((3,4),(6,5));U=(Fr(3,2),Fr(2,3));prior=(Fr(2,5),Fr(3,5))
 L=[];R=[]
 for j,u in enumerate(U):
    norm=[sum(p*u**K[x]*H[j][F[c][x]]/H[j][c] for x,p in enumerate(row)) for c,row in enumerate(P)]
    L.append((min(norm)+max(norm))/2);R.append([n/L[j] for n in norm])
 lo=min(map(min,R));hi=max(map(max,R));checks=0;norms=0
 def h(c,n,t):return sum(prior[j]*u**n*H[j][c]/(L[j]**t*H[j][0]) for j,u in enumerate(U))
 def rec(c,n,t,qrel,individual):
    nonlocal checks,norms
    Q=h(c,n,t);truth=sum(w*v for w,v in zip(prior,individual))
    assert qrel*lo**t<=Q<=qrel*hi**t and truth*lo**t<=Q<=truth*hi**t;checks+=1
    if t==5:return
    vals=[h(F[c][x],n+K[x],t+1) for x in range(3)];avg=sum(p*v for p,v in zip(P[c],vals));assert lo<=avg/Q<=hi;norms+=1
    for x in range(3):
        nex=[v*U[j]**K[x]*H[j][F[c][x]]/(L[j]*H[j][c]*R[j][c]) for j,v in enumerate(individual)]
        rec(F[c][x],n+K[x],t+1,qrel*vals[x]/avg,nex)
 rec(0,0,0,Fr(1),[Fr(1),Fr(1)]);return dict(exact_path_certificates=checks,exact_local_normalizers=norms,raw_ratio_min=str(lo),raw_ratio_max=str(hi))
