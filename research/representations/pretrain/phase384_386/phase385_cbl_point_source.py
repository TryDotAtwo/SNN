"""Actual recovered TRAIN source normalized point-form open-value model.
One source-ranked two-hole template; roles/hazards from actual prior
raw proposal. Minimal supported integer branch tickets are initial
proposal only. Whole-source exact directed shared outer-gate score,
matched no-binding, direct and no-fresh controls. No prior frozen test.
"""
from pathlib import Path
from fractions import Fraction as F
from dataclasses import replace
from collections import Counter
import json,time,sys,resource,hashlib,pickle
from recovered_source_base import acquire
from recovered_ppm_reader import Model as OldModel
from point_role_writer import PointBank,Template
from causal_role_binding_policy import Model,Policy,Row,Rule,Action
from causal_bound_role_language import Engine
from joint_latent_parse import Limits,Arithmetic,Refused
from directed_source_score import ticks,fit_rate

def candidate(O):
    Q=json.loads(Path('phase383_point_relation_geometry.json').read_text());p=Path('phase382_point_template_proposal.proposal.private.bin').read_bytes();assert hashlib.sha256(p).hexdigest()==Q['template_sha256'];g=tuple(bytes.fromhex(x)for x in json.loads(Path('phase382_point_template_proposal.proposal.private.json').read_text())['anchors']);assert len(g)==3
    B=PointBank(2,(Template(g,((0,(0,)),(0,(1,)))),));h=tuple(F(*x)for x in Q['role_length_hazard_proposals']);a=Action(tickets=(0,0,0,1));r=(Rule((0,(0,)),Action(tickets=(1,0,1,1),hazard=h[0],nonempty=True)),Rule((0,(1,)),Action(tickets=(0,0,1,1),hazard=h[1],nonempty=True)));P=Policy((),(Row(a,r),));M=Model(O.base,O.delimiters,O.stop_floor,B,P,F(1,2));assert Model.read(M.wire(),verify_old=lambda old,cuts,floor:old==O.base and cuts==O.delimiters and floor==min(OldModel.read(old).h)).wire()==M.wire();return M

def without_fresh(M):
    def a0(a):
        t=tuple(v if i!=2 else 0 for i,v in enumerate(a.tickets));assert sum(t);return replace(a,tickets=t,hazard=None,nonempty=False)
    P=replace(M.policy,rows=tuple(Row(a0(r.default),tuple(Rule(q.sig,a0(q.action))for q in r.rules))for r in M.policy.rows));return replace(M,policy=P)

def main(sec,cells,work,prec,limbs,out):
    t=time.monotonic();O,P=acquire(sec,historical=True);M=candidate(O);M0=without_fresh(M);L=Limits(work,cells,sec,bits=limbs);A=Arithmetic(L,prec);E=Engine(M,A,O.source_token,owner_certified=True,delimiters=O.delimiters);V=[[],[],[],[]];H=Counter();n=0;reason=None;G=None
    try:
        for e in O.events():
            z=E.step(e,e.symbols);q=z.ratios(A,e.old_mass);assert len(q)==4 and all(a is not None for a in q)
            for i,(R,v) in enumerate(zip(V,q)):
                R.append(tuple(map(F,v)));H[f'hits_{i}']+=bool(z.active and v[0]>0)
            H['active']+=z.active;n+=1
            if e.reset:H['frames']+=1
            if n%1000==0:print('complete source spans',n,'seconds',round(time.monotonic()-t,2),flush=True)
        G=E.receipt()
    except(Refused,MemoryError,TimeoutError,RecursionError)as ex:reason=type(ex).__name__+': '+str(ex);G=E.receipt()
    finally:E.close()
    complete=n==O.expected and reason is None;R=[];S=1<<24
    if complete:
        assert V[0]==V[1] # no specialist register/relation in actual candidate
        for j,Q in ((0,V[0]),(2,V[2]),(3,V[3])):
            model=M0 if j==3 else M;fee=0 if j==2 else 8*(len(replace(model,rate=F(1,2)).wire())-len(O.base));U=sum(ticks(max(F(1),b),24)[1]for a,b in Q)/S;offers=fit_rate(Q,24);best=None
            for rate,a,b,upper in offers:
                cp=None if j==2 else replace(model,rate=rate).wire();f=0 if cp is None else 8*(len(cp)-len(O.base));v=(a/S-f,b/S-f,a/S,b/S,rate,cp)
                if best is None or v[0]>best[0]:best=v
            b=best;R.append(dict(mode={0:'open_role_policy_no_binding',2:'direct_prior_lexical_unpriced',3:'same_policy_no_fresh'}[j],min_fee_bits=fee,free_event_raw_upper_bits=U,all_rate_paid_or_direct_raw_upper_bits=min(x[3]for x in offers)/S-fee,point_paid_or_direct_raw_bits=[b[0],b[1]],raw_bits=[b[2],b[3]],rate=[b[4].numerator,b[4].denominator],cp_bytes=len(b[5])if b[5] is not None else None))
            if b[5] is not None and b[0]>0:assert Model.read(b[5]).wire()==b[5];Path(out+f'.{j}.proposal.private.bin').write_bytes(b[5])
        Path(out+'.private.bin').write_bytes(pickle.dumps((O.source_token,hashlib.sha256(O.base).hexdigest(),M.wire(),V),protocol=5))
    B=dict(scope='actual full same recovered public TRAIN source, historical JPP1 (not lost JML), source-born point form and open fresh old-symbol generator, exact matched no-binding/direct/no-fresh, held-in only',complete=complete,events=n,expected=O.expected,reason=reason,observations=dict(H),geometry=G,initial_cp_bytes=len(M.wire()),old_cp_bytes=len(O.base),scores=R,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]),indent=2))
