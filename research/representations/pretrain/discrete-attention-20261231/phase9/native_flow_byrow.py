import numpy as np,json
from native_flow_bench import data
from native_flow import baserows,prepare
def report(cp):
 tr,te=data();B=baserows(tr);D=set(cp['mask']);r=cp['r']/256
 def w(ov):
    a=np.full(256,r);a[[int(x) for x in ov]]=[v/256 for v in ov.values()];return a
 a=w(cp['head']);b=w(cp['comp']);X,C,y,act=prepare(te,B,D);t=np.arange(len(y));p=X[t,y];c=C[t,y];M=(1-r)*p+r*c
 # Outside memory support all return exactly P
 Q=(1-C@a)*p+a[y]*c;S=((1-r)*p+b[y]*c)/((1-r)+C@b);M[~act]=p[~act];S[~act]=p[~act]
 def stats(v):
    n=0;rows=[]
    for doc in te:
        rows.append(float(v[n:n+len(doc)].sum()));n+=len(doc)
    A=np.array(rows);return dict(sum=float(A.sum()),pos=int((A>1e-8).sum()),neg=int((A < -1e-8).sum()),tie=int((abs(A)<=1e-8).sum()),median=float(np.median(A)),largest=float(max(A)),smallest=float(min(A)),leave_one_out_min=float(A.sum()-max(A)),leave_one_out_max=float(A.sum()-min(A)))
 return dict(versus_mixture=stats(np.log(Q/M)),versus_normalized_source=stats(np.log(Q/S)))
