"""Exact tangent dual for arbitrary graph hit in each [h0,h1],
arbitrary binary shared rows, both orientations. Numerical optimizer proposes
reference only; exact positive-law tangent cert covers whole simplex triangle.
Input TRAIN-only private posterior endpoints and opaque answers.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from big_factor_log_intervals import bounded
from scipy.optimize import minimize
import numpy as np
import json,base64,sys
def main(ep,ans,out):
    P=json.loads(Path(ep).read_text());Y={r['id']:base64.b64decode(r['answer'],validate=True)for r in map(json.loads,open(ans))};S=sorted(set(Y.values()));assert len(S)==2 and set(Y)=={r[0]for r in P}
    y=np.array([int(Y[i]==S[1])for i,*_ in P]);N=len(y)
    h0=[F(a)for i,a,b,m in P];h1=[F(b)for i,a,b,m in P]
    ln2=sum((F(2,(2*k+1)*3**(2*k+1))for k in range(32)),F(0))
    Q=1
    # Desired fixed-point sum error < 1/1000 nats, derived from N.
    while F(N,Q)>F(1,1000):Q*=2
    R=[]
    for orientation in (1,-1):
        H=[h1[i]if bool(y[i])==(orientation==1)else h0[i]for i in range(N)]
        Hf=np.array(list(map(float,H)))
        def p(r):return np.where(y,(1-Hf)*r[0]+Hf*r[1],1-(1-Hf)*r[0]-Hf*r[1])
        def loss(r):
            a=p(r)
            return -float(np.log(a).sum())if min(a)>0 else np.inf
        init=[float(y.mean())]*2
        opt=minimize(loss,init,bounds=[(0,1),(0,1)],constraints=[{'type':'ineq','fun':lambda r:orientation*(r[1]-r[0])}],method='SLSQP')
        a,b=[max(1,min(Q-1,round(float(r)*Q)))for r in opt.x]
        if orientation*(b-a)<0:a=b=round((a+b)/2)
        a,b=F(a,Q),F(b,Q)
        V=[(F(0),F(0)),(F(1),F(1)),(F(0),F(1))if orientation==1 else(F(1),F(0))]
        D=Counter();G=[0,0,0]
        for h,j in zip(H,y):
            r=(1-h)*a+h*b;x=r if j else 1-r;assert x>0
            D[x.denominator]+=1;D[x.numerator]-=1
            for k,(c,d)in enumerate(V):
                v=(1-h)*c+h*d;v=v if j else 1-v
                z=(v/x-1)*Q;G[k]+=-(-z.numerator//z.denominator)
        l,u,_=bounded(D.items(),F(1,8));g=max(F(0),F(max(G),Q))/ln2
        L=l-g;R.append(dict(orientation=orientation,reference=[str(a),str(b)],ref_NLL=[str(l),str(u)],max_tangent_nats_upper=str(F(max(G),Q)),relaxed_NLL_lower=str(L),relaxed_NLL_lower_display=float(L),numerical_proposal_success=bool(opt.success)))
    L=min(F(r['relaxed_NLL_lower'])for r in R);Z=dict(scope='TRAIN only: exact continuous arbitrary per-input graph hit interval, shared binary readout all precisions and no raw reserve (stronger)',rows=N,orientation=R,min_relaxed_NLL_lower=str(L),min_relaxed_NLL_lower_display=float(L),min_graph_paid_NLL_lower_display=float(L+8*45),OFF_paid_NLL_display=1158.84356274166)
    Path(out).write_text(json.dumps(Z,indent=2));print(json.dumps({k:v for k,v in Z.items()if k!='orientation'}))
if __name__=='__main__':main(*sys.argv[1:])
