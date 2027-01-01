"""Actual complete structured raw TRAIN source multi-owner role-form law.
Same prior identity dictionary and renderer as broad Phase374, source
scorer uses proved zero-support only AFTER observed target (not decoder).
Same causal prior writes, independent product and same measure original
form controls; exact directed shared rate and physical checkpoint price.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import sys,time,json,resource,hashlib,pickle
from structured_source_owner import acquire
from causal_role_form_support import SupportEngine
from subspan_role_program import Model as RoleModel
from joint_latent_parse import Limits,Arithmetic,Refused
from predictive_state_operations import ticks,Refused as WRefused
from phase233_causal_query_fit import fit_rate

def main(sec,cells,work,prec,limbs,out):
    from causal_multi_role_memory import Model,Engine
    t=time.monotonic();O=acquire(sec);L=Limits(work,cells,sec,bits=limbs);A=Arithmetic(L,prec);M=Model(O.base,RoleModel.neutral(),F(1,2),mode=0,fields=());assert Model.read(M.wire()).wire()==M.wire();E=Engine(M,A,O.source_token,owner_certified=True,delimiters=O.delimiters);C=SupportEngine(O.delimiters,L,O.source_token,mode='coarse',owner_certified=True);V=[[],[],[],[]];H=Counter();n=0;reason=None;geometry=None;support=None
    try:
        for e in O.events():
            # Source scorer only; target belongs to the observed source
            # likelihood, never used as a free decoder's input.
            s=C.target(e);C.record(s);p=s.possible is not False
            z=E.step(e,broad_possible=p,support_certified=True,support_token=O.source_token);q=z.ratios(A,e.old_mass);assert len(q)==4
            if not s.active:assert all(a==b==1 for a,b in q)
            elif not p:assert all(a==b==0 for a,b in q)
            for j,(R,r) in enumerate(zip(V,q)):
                R.append(tuple(map(F,r)));H[f'hits_{j}']+=bool(s.active and r[0]>0)
            H['active']+=s.active;H['broad_possible']+=s.active and p;H['support_unknown']+=s.possible is None
            C.commit(e);n+=1
            if e.reset:H['frames']+=1
            if n%1000==0:print('complete source spans',n,'seconds',round(time.monotonic()-t,2),flush=True)
        geometry=E.receipt();support=C.receipt()
    except(Refused,WRefused,MemoryError,TimeoutError,RecursionError)as ex:reason=type(ex).__name__+': '+str(ex);geometry=E.receipt();support=C.receipt()
    finally:E.close();C.close()
    complete=n==O.expected and reason is None;rows=[];S=1<<24
    if complete:
        for j,Q in enumerate(V):
            U=sum(ticks(max(F(1),b),24)[1]for a,b in Q)/S;offers=fit_rate(Q,24);best=None;fee=0 if j==3 else 8*(len(Model(O.base,M.role,F(1,2),mode=j,fields=M.fields).wire())-len(O.base))
            for rate,lo,hi,upper in offers:
                cp=None if j==3 else Model(O.base,M.role,rate,mode=j,fields=M.fields).wire();f=0 if cp is None else 8*(len(cp)-len(O.base));v=(lo/S-f,hi/S-f,lo/S,hi/S,rate,cp)
                if best is None or v[0]>best[0]:best=v
            b=best;rows.append(dict(mode=('joint_same_owner_moments','detached_product_means','same_joint_valid_original_form','lexical_unpriced')[j],min_fee_bits=fee,free_raw_upper_bits=U,all_rate_upper_bits=min(x[3]for x in offers)/S-fee,paid_or_lexical_raw_bits=[b[0],b[1]],raw_bits=[b[2],b[3]],rate=[b[4].numerator,b[4].denominator],cp_bytes=len(b[5])if b[5] else None))
            if b[5] and b[0]>0:assert Model.read(b[5]).wire()==b[5];Path(out+f'.{j}.proposal.private.bin').write_bytes(b[5])
        Path(out+'.private.bin').write_bytes(pickle.dumps((O.source_token,hashlib.sha256(O.base).hexdigest(),V),protocol=5))
    B=dict(scope='actual authorized same structured raw TRAIN SOURCE full variable-arity multi-owner coupling versus independent means and same-valid joint direct original form, lexical separate, fixed neutral role, no independent quality; actual source only',complete=complete,events=n,expected=O.expected,reason=reason,observations=dict(H),geometry=geometry,support=support,scores=rows,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]),indent=2))
