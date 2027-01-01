"""Actual complete source all-use selected relative age operator chart.
One data-derived guard, exact positive normalized donor scores, same
LDJ1 raw law neutral, no raw observer replay and no new source model.
"""
import json,pickle,time,sys,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from nominal_actual_source import acquire
from phase363_positional_residual import events
from positional_donor_model import Model,Guard,row,ratio
from predictive_state_operations import ticks

def main(sec,out):
    t=time.monotonic();O,Y,I,V=acquire(sec);old=O.old.wire();A=json.loads(Path('phase363_positional_residual.json').read_text());assert A['events']==O.N;g=Guard(*A['best']['test']);R=[];active=0;hit=0
    for e,Q in events(O,Y,I,V,g):
        T=row(e.old_mass,Q);active+=sum(d is not None for d in T[1]);R.append(T);hit+=sum(bool(H)for N,H,n,h in Q)
    assert len(R)==O.N;Path(out+'.private.bin').write_bytes(pickle.dumps((hashlib.sha256(old).hexdigest(),O.source.hex(),O.old.rates,A['best']['test'],tuple(R)),protocol=5));import numpy as np
    from scipy.optimize import minimize_scalar
    B=np.array([float((a+b)/2)for(a,b),Q in R]);X=[]
    for j in range(2):
        a=np.zeros(len(R));b=a.copy();c=a.copy();d=a.copy();p=a.copy();use=np.zeros(len(R),dtype=bool)
        for i,(_,Q) in enumerate(R):
            if Q[j] is not None:
                h,n,q,_=Q[j];a[i],b[i],c[i],d[i],p[i]=float(h[0]),float(h[1]),float(n[0]),float(n[1]),float(q);use[i]=True
        X.append((a,b,c,d,p,use))
    def loss(z):
        q=np.zeros(len(R));
        for j,(a,b,c,d,p,use)in enumerate(X):q[use]+=float(O.old.rates[j])*(((1-z)*a[use]+z*b[use])/((1-z)*c[use]+z*d[use])-p[use])
        z=1+q/B;return -np.log2(z).sum()if min(z)>0 else float('inf')
    z=minimize_scalar(loss,bounds=(0,1),method='bounded');n=len(R);Z={F(float(z.x)).limit_denominator(n),F(1,2),F(1,n),F(n-1,n)};offers=[];best=None;S=1<<24
    for r in sorted(x for x in Z if 0<x<1):
        a=b=0;valid=True
        for x in R:
            l,h=ratio(x,O.old.rates,r)
            if l<=0:valid=False;break
            a+=ticks(l,24)[0];b+=ticks(h,24)[1]
        if not valid:continue
        cp=Model(old,g,r).wire();assert Model.read(cp).wire()==cp;fee=8*(len(cp)-len(old));q=(a/S-fee,b/S-fee,a/S,b/S,len(cp),r);offers.append(dict(rate=[r.numerator,r.denominator],raw_bits=[a/S,b/S],paid_bits=[q[0],q[1]],cp_bytes=len(cp)))
        if best is None or q[0]>best[0]:best=q;M=cp
    if best and best[0]>0:Path(out+'.proposal.private.bin').write_bytes(M)
    B0=dict(scope='actual full natural same LDJ1 source, selected shared relative age guard, exact all-use positive donor reweight and finite decoded physical rates; no all-rate or independent quality claim',events=n,active_terms=active,prior_hit_tables=hit,guard=A['best']['test'],minimum_fee_bits=8*(len(Model(old,g,F(1,2)).wire())-len(old)),offers=offers,best_paid_bits=[best[0],best[1]]if best else None,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B0,indent=2));return B0
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
