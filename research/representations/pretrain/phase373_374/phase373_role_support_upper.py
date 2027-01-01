"""Actual complete source all-role support relaxation for existing CSF1.
No selected candidate, no pair weight or target denominator computation.
For active events, perfect-hit possible support is an optimistic expert
probability 1, impossible support 0; old law if empty prior. A single
physical shared gate pays every miss. Actual old interval and min codec.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,sys,time,resource
from structured_source_owner import acquire
from causal_role_form_memory import Model
from subspan_role_program import Model as RoleModel,Row,Action
from joint_latent_parse import Limits,Refused
from predictive_state_operations import ticks,Refused as WRefused
from phase233_causal_query_fit import fit_rate

def summarize(O,R,M0):
    # A valid physical role program needs >=one row, >=one type, >=one
    # reserve action; empty role list is the shortest possible encoding.
    # All other fixed CSF header/old blob/flag/strict rate/context nonnegative
    # varints are minimal in this actual neutral shortest wire.
    fee=8*(len(M0.wire())-len(O.base));S=1<<24
    Q=tuple((x,x)for x in R);U=sum(ticks(max(F(1),x),24)[1]for x in R)/S;offers=fit_rate(Q,24)
    allU=min(x[3]for x in offers)/S
    return dict(min_physical_fee_bits=fee,free_event_raw_upper_bits=U,all_shared_rate_raw_upper_bits=allU,all_shared_rate_active_paid_upper_bits=allU-fee,excluded_active_family=allU<fee)

def main(sec,cells,work,out,mode="auto"):
    from causal_role_form_support import SupportEngine
    O=acquire(sec);t=time.monotonic();L=Limits(work,cells,sec);M0=Model(O.base,RoleModel(0,1,(Row(Action(0,())),)),F(1,2));assert Model.read(M0.wire()).wire()==M0.wire();E=SupportEngine(O.delimiters,L,O.source_token,owner_certified=True,mode=mode);R=[];H=Counter();reason=None;geo=None;n=0
    try:
        for e in O.events():
            z=E.step(e)
            # z.active,z.supported are bool; only exact false excludes.
            a,h=z.active,z.possible is not False
            if type(a)is not bool or type(h)is not bool:raise ValueError('actual certified role-relaxed support flags')
            R.append(1/e.old_mass[0]if a and h else F(0)if a else F(1));H['active']+=a;H['supported']+=a and h;H['active_unsupported']+=a and not h;H['unknown']+=z.possible is None;n+=1
            if e.reset:H['frames']+=1
            if n%1000==0:print('complete spans',n,'seconds',round(time.monotonic()-t,2),flush=True)
        geo=E.receipt()
    except(Refused,WRefused,MemoryError,TimeoutError,RecursionError)as exc:reason=type(exc).__name__+': '+str(exc);geo=E.receipt()
    finally:E.close()
    complete=n==O.expected and reason is None;B=dict(scope=('actual authorized structured source union identity donor arbitrary independent-hole role-relaxed support upper, fixed birth atoms/form residual/renderer/shared positive gate, only pre-CP conditional bound under at least stated reference fee' if mode=='coarse' else 'actual authorized structured source whole-source role-relaxed support upper for all existing same donor-birth atom supports/renderer and any physical roles, shared positive gate; not other representations or learned identity birth'),mode=mode,complete=complete,events=n,expected=O.expected,reason=reason,geometry=geo,observations=dict(H),upper=summarize(O,R,M0)if complete else None,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5] if len(sys.argv)>5 else "auto"),indent=2))
