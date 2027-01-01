"""Exact actual shared role proposal all-use source Bernstein chart and
finite rational actually decoded physical point. Numeric rate is only
proposal; exact directed query old mass and full code fee decide.
"""
import pickle,json,hashlib,time,sys,resource
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from subspan_role_program import Model as Role
from subspan_role_polynomial import Profile
from soft_atom_code import Bank,Chart
from joint_latent_parse import Limits,Refused
from structured_role_reweight import Model,table,ratio
from predictive_state_operations import ticks

def main(sec,cells,work,limbs,out):
    t=time.monotonic();oldhash,source,tickets,R=pickle.loads(Path('phase356_structured_donor_panel.private.bin').read_bytes());old=Path('phase234_causal_query_library.private.bin').read_bytes();assert oldhash==hashlib.sha256(old).hexdigest()and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest();role=Role.read(Path('phase361_role_residual_acquisition.role.private.bin').read_bytes());L=Limits(work,cells,sec,bits=limbs);n=0;H=Counter();rows=[];reason=None;S=1<<24
    try:
        for words,ports,atoms,assignments,B in R:
            bank=Bank(atoms,L,bytes.fromhex(source),owner_certified=True);cache={}
            try:
                def feat(s,w):
                    k=(s,w)
                    if k not in cache:
                        with Chart(bank,k,0,w)as C:
                            # Actual chosen decoded shared role operation.
                            P=Profile(C,role,(s,))
                            try:d=P.counts();cache[k]=sum(v for (r,a),v in d.items()if r==1)
                            finally:P.close()
                    return cache[k]
                Q=tuple(table(T,feat)for T in assignments);rows.append((B,Q));H.update(r[3]for r in Q if r is not None)
            finally:bank.close()
            n+=1
            if n%100==0:print('complete frames',n,'seconds',round(time.monotonic()-t,2),flush=True)
    except(Refused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    complete=n==len(R)and reason is None;best=None
    if complete:
        Path(out+'.private.bin').write_bytes(pickle.dumps((oldhash,source,tickets,role.wire(),tuple(rows)),protocol=5));
        import numpy as np
        from scipy.optimize import minimize_scalar
        from math import comb
        # Source-derived complete positive coefficients; floating proposal only.
        B=np.asarray([float((a+b)/2)for (a,b),Q in rows]);W=sum(tickets);T=[]
        for j in range(len(tickets)-1):
            D=max((len(Q[j][0])-1 for _,Q in rows if Q[j]is not None),default=0);a=np.zeros((len(rows),D+1));b=a.copy();c=np.zeros(len(rows));active=np.zeros(len(rows),dtype=bool)
            for i,(_,Q) in enumerate(rows):
                r=Q[j]
                if r is None:continue
                h,k,p,d=r;active[i]=True;c[i]=float(p)
                # Degree elevation to actual common D.
                def elev(P):
                    P=list(map(float,P));m=len(P)-1
                    while m<D:P=[P[0]]+[((i/(m+1))*P[i-1]+(1-i/(m+1))*P[i])for i in range(1,m+1)]+[P[-1]];m+=1
                    return P
                a[i]=elev(h);b[i]=elev(k)
            b[~active,0]=1;T.append((a,b,c,active,D))
        def loss(z):
            d=np.zeros(len(rows))
            for j,(a,b,c,active,k)in enumerate(T):
                s=np.asarray([comb(k,i)*z**i*(1-z)**(k-i)for i in range(k+1)]);q=b@s;n0=a@s;d[active]+=tickets[j+1]/W*(n0[active]/q[active]-c[active])
            q=1+d/B
            return -np.log2(q).sum()if min(q)>0 else float('inf')
        r=minimize_scalar(loss,bounds=(0,1),method='bounded');m=len(rows);rates={F(1,m),F(m-1,m),F(float(r.x)).limit_denominator(m),F(1,2)};offers=[]
        for v in sorted(z for z in rates if 0<z<1):
            a=b=0;ok=True
            for row in rows:
                u,w=ratio(row,tickets,v)
                if u<=0:ok=False;break
                a+=ticks(u,24)[0];b+=ticks(w,24)[1]
            if not ok:continue
            cp=Model(old,role,v).wire();assert Model.read(cp).wire()==cp;fee=8*(len(cp)-len(old));q=(a/S-fee,b/S-fee,a/S,b/S,len(cp),v);offers.append(dict(rate=[v.numerator,v.denominator],raw_bits=[a/S,b/S],paid_bits=[q[0],q[1]],cp_bytes=len(cp)))
            if best is None or q[0]>best[0]:best=q;M=cp
        if best is not None and best[0]>0:Path(out+'.proposal.private.bin').write_bytes(M)
    else:offers=[]
    O=dict(scope='actual source-born shared SRP1 role output changes all prior independent JQG2 donor weights, exact positive Bernstein ratios and full physical finite point; no global optimum/heldout',frames=n,expected=len(R),complete=complete,reason=reason,active_degrees=dict(H),role_bytes=len(role.wire()),min_fee_bits=8*(len(Model(old,role,F(1,2)).wire())-len(old)),offers=offers,best_paid_bits=None if best is None else [best[0],best[1]],limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(O,indent=2));return O
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
