"""Actual authorized full raw TRAIN source conditional form/identity law.
Neutral initial operation, arbitrary variable arity and prior atom dictionary at birth.
Same globally compatible pair masses for recombined and direct controls; lexical separate.
No raw query, answer, frozen evaluation or candidate grid.
"""
import sys,time,json,resource,hashlib,pickle
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from structured_source_owner import acquire
from causal_role_form_memory import Model,Engine
from subspan_role_program import Model as RoleModel
from joint_latent_parse import Limits,Arithmetic,Refused
from phase233_causal_query_fit import fit_rate
from predictive_state_operations import ticks,Refused as WRefused

def main(sec,cells,work,prec,limbs,out):
    t=time.monotonic();O=acquire(sec);L=Limits(work,cells,sec,bits=limbs);A=Arithmetic(L,prec);M=Model(O.base,RoleModel.neutral(),F(1,2));assert Model.read(M.wire()).wire()==M.wire();E=Engine(M,A,O.source_token,owner_certified=True,delimiters=O.delimiters);V=[[],[],[]];H=Counter();n=0;reason=None;geometry=None
    try:
        for e in O.events():
            z=E.step(e);q=z.ratios(A,e.old_mass)
            for R,r in zip(V,q):R.append(tuple(map(F,r)))
            H['active']+=z.active;H['recombined_hits']+=bool(z.hit[1]);H['direct_hits']+=bool(z.direct[1]);H['lexical_hits']+=bool(z.lexical[1]);H['new_support']+=bool(z.hit[0]and not z.direct[1]);n+=1
            if e.reset:H['frames']+=1
            if n%1000==0:print('source spans',n,'seconds',round(time.monotonic()-t,2),flush=True)
        geometry=E.receipt()
    except (Refused,WRefused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e);geometry=E.receipt()
    finally:E.close()
    complete=n==O.expected and reason is None;rows=[];S=1<<24
    if complete:
        for j,Q in enumerate(V):
            U=sum(ticks(max(F(1),b),24)[1]for a,b in Q)/S;offers=fit_rate(Q,24);best=None;fee=0 if j==2 else 8*(len(Model(O.base,M.role,F(1,2),bool(j)).wire())-len(O.base))
            for rate,lo,hi,upper in offers:
                cp=None if j==2 else Model(O.base,M.role,rate,bool(j)).wire();f=0 if cp is None else 8*(len(cp)-len(O.base));v=(lo/S-f,hi/S-f,lo/S,hi/S,rate,cp)
                if best is None or v[0]>best[0]:best=v
            b=best;rows.append(dict(mode=('recombined','same_valid_pair_direct','lexical_unpriced')[j],min_fee_bits=fee,free_raw_upper_bits=U,all_rate_upper_bits=min(x[3]for x in offers)/S-fee,paid_or_lexical_raw_bits=[b[0],b[1]],raw_bits=[b[2],b[3]],rate=[b[4].numerator,b[4].denominator],cp_bytes=len(b[5])if b[5]is not None else None))
            if b[5]is not None and b[0]>0:assert Model.read(b[5]).wire()==b[5];Path(out+f'.{j}.proposal.private.bin').write_bytes(b[5])
        Path(out+'.private.bin').write_bytes(pickle.dumps((O.source_token,hashlib.sha256(O.base).hexdigest(),V),protocol=5))
    B=dict(scope='actual same authorized structured raw TRAIN SOURCE all complete spans only; proper causal prior role-form compatible pair paths, original form matched and ordinary lexical controls; initial neutral role; no query/answer/test nor portable whole-reader claim',complete=complete,events=n,expected=O.expected,reason=reason,observations=dict(H),geometry=geometry,scores=rows,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]),indent=2))
