"""Exact directed tangent at numerically proposed per-class simplex rows.
Valid when every source frame has exactly one known response class.
"""
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
from scipy.optimize import minimize

def optimum_rows(H):
    if not all(len(f.weights)==1 for f in H.frames):raise ValueError('actual separable known-class geometry')
    D=defaultdict(list)
    for f in H.frames:
        i,a=f.weights[0];D[i].append((f,a))
    K=1+len(H.answers);rows=[];ok=0
    for i in range(len(H.C)):
        V=D[i];r0=[];M=[];N=[]
        for f,a in V:
            r0.append(float((1-a)/f.old));q=[0.0]*K;q[0]=float(a)
            if f.target>=0:q[f.target]=float(a/f.old)
            M.append(q);N.append(f.count)
        r0=np.asarray(r0);M=np.asarray(M);N=np.asarray(N)
        if len(V)==1:
            x=np.zeros(K);x[np.argmax(M[0])]=1.
        else:
            def fun(x):
                y=r0+M@x
                if np.any(y<=0):return np.inf
                return -float(np.dot(N,np.log(y)))
            def jac(x):
                y=r0+M@x
                if np.any(y<=0):return np.zeros(K)
                return -(N/y)@M
            s=minimize(fun,np.ones(K)/K,jac=jac,method='SLSQP',bounds=[(0,1)]*K,constraints={'type':'eq','fun':lambda x:sum(x)-1,'jac':lambda x:np.ones(K)})
            x=np.maximum(0,s.x);ok+=bool(s.success)
        f0=tuple(F(float(v))for v in x);z=sum(f0);row=tuple(v/z for v in f0)if z else (F(1),)+(F(0),)*(K-1)
        # Reference must give all source frames positive relaxed ratio.
        if any((1-a)/f.old+a*(row[0]+(row[f.target]/f.old if f.target>=0 else 0))<=0 for f,a in V):row=(F(1),)+(F(0),)*(K-1)
        rows.append(row)
    return tuple(rows),ok
