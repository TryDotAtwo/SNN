"""Exact one selected decoded equivariant transport profile, same source.
No all-pair sweep: fixed selected marker and its parent set-only control.
Same old source/positive renderer state and actual same-rate controls.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from dataclasses import replace
import json,pickle,hashlib,time,resource,sys
from phase379_equivariant_donor_fast import source,events
from causal_native_package import Reader,finish
from equivariant_donor_transport import Guard,Record,Event,Model
from donor_transport_source import Projection,Marker,Catalog
from learned_causal_clock import Score
from joint_latent_parse import Limits,Refused
from portable_predictive_instrument import Limits as ALimits
from predictive_state_operations import Work,Refused as WRefused

def projection(h):
    w=bytes.fromhex(h);R=Reader(w);g=Guard.read(R);finish(R,g.wire());p=[]
    for t in g.tests:
        assert t.equal and t.left.kind in (0,1) and t.right.kind==2;p.append((t.left,t.right.i))
    P=Projection(g.event_type,tuple(p));assert P.guard().wire()==w;return P

def main(sec,cells,work,limbs,out):
    t=time.monotonic();O,Y,I,V,A,M,old=source(sec);report=json.loads(Path('phase379_equivariant_donor_fast.json').read_text());s=report['selected'];cp=Path('phase379_equivariant_donor_fast.proposal.private.bin').read_bytes();assert report['complete'] and report['events']==O.N and s['derivative_ticks'][0]>0;high=s['score_high'];p=projection(s['guard_hex']);q=projection(s['clear_guard_hex'])if s['clear_guard_hex'] is not None else None;M0=Marker(p,q,True);M1=Marker(p);markers=(M0,)if M0==M1 else(M0,M1);assert M0.point(old,F(1,2),high=high).wire()==cp and Model.read(cp).wire()==cp;F0=hashlib.sha256(old).hexdigest();L=Limits(work,cells,sec,bits=limbs);W=Work(work,cells,sec);B0=ALimits(limbs,250000000,250000000,24,W);S=1<<24;n=0;reason=None;G=X0=None;profiles=False
    with Catalog(markers,Score.from_LDP(M),O.old.rates,L,B0,W,24,source_token=O.source.hex(),old_token=F0,owner_certified=True,retain=True,bound_mode='log',linked=False)as C:
        try:
            for B,clock,R,E,reset in events(O,Y,I,V,A):
                C.add(B,clock,R,E,reset);n+=1
                if n%10000==0:print('complete selected-profile spans',n,'seconds',round(time.monotonic()-t,2),flush=True)
            C.seal(O.N,owner_certified=True);G=C.geometry();X=C.shortlist(old);Q=X['offers'];S0=next(p0 for p0 in Q if p0.marker==M0 and not p0.current_only);S1=next(p0 for p0 in Q if p0.marker==M0 and p0.current_only);P1=next(p0 for p0 in Q if p0.marker==M1 and p0.current_only);assert S0.pair is None;J=tuple(replace(p0,high=high,cp=p0.marker.point(old,F(1,2),high=high,current_only=p0.current_only).wire())for p0 in (S0,S1,P1));X0=dict(guard_hex=s['guard_hex'],clear_guard_hex=s['clear_guard_hex'],score_high=high,cp_bytes=len(cp),cp_sha256=hashlib.sha256(cp).hexdigest(),all_rate_raw_upper_bits=[p0.raw_upper/S for p0 in (S0,S1,P1)],all_rate_paid_upper_bits=[p0.paid_upper/S for p0 in (S0,S1,P1)],same_orientation_derivative=[p0.derivative if p0.high==high else(-p0.derivative[1],-p0.derivative[0])for p0 in (S0,S1,P1)])
            assert tuple(X0['same_orientation_derivative'][0])==tuple(s['derivative_ticks']) and tuple(X0['same_orientation_derivative'][1])==tuple(s['matched_current_derivative_ticks']);assert G['active_recipe_cases']==report['source_geometry']['active'] and G['hit_recipe_cases']==report['source_geometry']['hit'] and G['prior_occurrences']==report['source_geometry']['physical_occurrences']
            if C.retain:
                R0,R1,R2=(tuple(C.profile(p0))for p0 in J);assert len(R0)==len(R1)==len(R2)==O.N;Path(out+'.private.bin').write_bytes(pickle.dumps((F0,O.source.hex(),tuple(O.old.rates),M0,high,R0,R1,M1,R2),protocol=5));profiles=True
        except(Refused,WRefused,MemoryError,TimeoutError,RecursionError)as ex:reason=type(ex).__name__+': '+str(ex)
    B=dict(scope='actual selected decoded equivariant persistent state and current-only controls, exact full source data profile and all-positive-score upper, no all-pair or new model claim',complete=n==O.N and reason is None,events=n,expected=O.N,reason=reason,geometry=G,selected=X0,profiles_retained=profiles,limits=L.receipt(),named_work=W.n,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
