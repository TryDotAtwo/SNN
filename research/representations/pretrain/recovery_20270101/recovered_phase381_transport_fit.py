"""One selected physical equivariant transport source fit and matched controls.
Complete retained actual all-use chart; invariant terms have exactly zero
change and may be skipped without changing the complete source objective.
"""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,pickle,time,sys,resource
from bernstein_recipe_selection import Panel
from joint_latent_parse import Limits,Refused
from portable_predictive_instrument import Limits as ALimits
from predictive_state_operations import Work
from equivariant_donor_transport import Model

def main(sec,cells,work,limbs,out):
    t=time.monotonic();F0,source,rates,marker,high,R,Q,parent,P=pickle.loads(Path('phase380_transport_selected_profile.private.bin').read_bytes());M=json.loads(Path('phase380_transport_selected_profile.json').read_text());old=Path('phase365_positional_source_chart.proposal.private.bin').read_bytes();assert M['complete'] and M['profiles_retained'] and hashlib.sha256(old).hexdigest()==F0 and M['events']==len(R)==len(Q)==len(P);D0=json.loads(Path('phase367_positional_old_mass.json').read_text());assert source==D0['source_token'] and high==M['selected']['score_high'] and marker.set.guard().wire().hex()==M['selected']['guard_hex'] and (marker.clear.guard().wire().hex() if marker.clear is not None else None)==M['selected']['clear_guard_hex'];assert hashlib.sha256(marker.point(old,F(1,2),high=high).wire()).hexdigest()==M['selected']['cp_sha256'];W=Work(work,cells,sec);L=Limits(work,cells,sec,bits=limbs);A=ALimits(limbs,250000000,250000000,24,W);S=1<<24;weights=(1-sum(rates),*rates);rows=[];fit=None
    def price(x,mark=marker,cur=False):return mark.point(old,x,high=high,current_only=cur).wire()
    r=tuple(e for e in R if any(t.active for t in e.terms));assert r
    # Distinct strict positive tickets preserve compact score-state
    # partition; one-byte minimal positive distinct values (1,2) or
    # (2,1) attain physical minimum for this fixed operation program.
    with Panel(r,weights,L,A,W,source_token=source,old_token=F0,expected=len(r),bits=24,owner_certified=True)as D:
        Z=D.search(old,price,fee_floor=lambda a,b,m:len(price(F(1,2))),decision=True);p=Z.pop('best');fit=dict(geometry=D.geometry(),decision=Z,active_paid_upper_bits=Z['active_paid_upper']/S if Z['active_paid_upper'] is not None else None,best=None if p is None else dict(rate=[p.rate.numerator,p.rate.denominator],raw_bits=[x/S for x in p.raw],paid_bits=[x/S for x in p.paid],cp_bytes=len(p.cp)))
        if p is not None and p.paid[0]>0:
            assert Model.read(p.cp).wire()==p.cp;Path(out+'.proposal.private.bin').write_bytes(p.cp);selected=p.rate
        else:selected=None
    if selected is not None:
        for label,mark,I in [('same_code_current_only',marker,Q),('parent_set_current_only',parent,P)]:
            q=tuple(e for e in I if any(t.active for t in e.terms));cp=price(selected,mark,True);fee=8*(len(cp)-len(old))
            if q:
                with Panel(q,weights,L,A,W,source_token=source,old_token=F0,expected=len(q),bits=24,owner_certified=True)as D:
                    a,b=D.point(selected);raw=[a/S if a is not None else None,b/S];paid=[a/S-fee if a is not None else None,b/S-fee]
            else:raw=[0,0];paid=[-fee,-fee]
            rows.append(dict(mode=label,changed_events=len(q),same_rate=[selected.numerator,selected.denominator],raw_bits=raw,paid_bits=paid,cp_bytes=len(cp)))
    B=dict(scope='actual one selected decoded nonlinear state-score full-source trained operation, complete retained invariant-zero change chart and same-rate current-only controls, no heldout',events=M['events'],selected_profile_changed=len(r),fit=fit,all_rate_current_raw_upper_bits=M['selected']['all_rate_raw_upper_bits'][1:],matched=rows,limits=L.receipt(),named_work=W.n,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
