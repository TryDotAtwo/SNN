
import raw_mixture_grammar_protocol as proto, raw_orbit_pointer as orb, raw_mixture_grammar as mixed
import time,json,math,numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
t=time.perf_counter();G=proto.groups('train',3,65400);docs=[e.raw for pair in G for e in pair];bg,lib,diag=mixed.compile_library(docs,orb.selectmask(docs))
W=[bytes.fromhex(x) for k,x in [[2,"010a20030200010200000000000302"],[2,"010a20030201020000000001000300"]]];ids=[next(j for j,(w,z) in enumerate(lib) if w==t) for t in W]
L=np.array([z for w,z in lib]);n=L.shape[1];old=logsumexp(L[ids],axis=0)-math.log(2);M=np.exp(L-old);base=float(np.sum(old))
# Max regret certificate and optimized common continuous prior (no extra data, no mode labels).
def evaluate(p):
    mix=p@M
    rr=M/mix
    g=rr.sum(1)-n;return float(np.log(mix).sum()),float(max(g)),int(np.argmax(g))
def fit(ids):
    A=M[ids];K=len(ids);w=np.full(K,1/K)
    z=minimize(lambda a: -np.log(a@A).sum(),w,jac=lambda a: -(A/(a@A)).sum(1),bounds=[(0,1)]*K,constraints={'type':'eq','fun':lambda a:a.sum()-1,'jac':lambda a:np.ones_like(a)},method="SLSQP",options={'maxiter':200,'ftol':1e-11});v=np.maximum(z.x,0);v/=v.sum();p=np.zeros(len(lib));p[ids]=v
    return p,z.success
p=np.zeros(len(lib));p[ids]=.5
oldbound=evaluate(p);history=[]
for _ in range(12):
    p,success=fit(ids);gain,ub,j=evaluate(p);history.append([gain,ub,int(j),int((p>1e-7).sum()),bool(success)])
    if j in ids or ub<1e-8:break
    ids=ids+[j]
print(json.dumps(dict(original_gain=base,initial_gap=oldbound,history=history,elapsed=time.perf_counter()-t,positive=[(lib[j][0].hex(),float(p[j])) for j in np.where(p>1e-7)[0]],highest_upper_rel_training=history[-1][0]+history[-1][1],diag=diag),separators=(',',':')))
