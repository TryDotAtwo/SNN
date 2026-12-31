"""Root-only actual same-source independent K1 row control + optional
fixed-state-trace diagnostic, sharing one needed source count pass.
No test/evaluator reader. Uses existing PST source loader SHA/AS.
"""
from time import perf_counter
START=perf_counter()
import argparse,json,math,resource
from pathlib import Path
from hashlib import sha256
from predictive_state_operations_cli import limit_as,load_source,atomic,atomic_json,nowusage

def main_fit(a):
    limit=limit_as(a.as_limit);deadline=START+a.seconds
    from predictive_state_operations import Model,Tape,Work,Refused
    from pst_row_only import fit_row_only,Atoms
    from pst_fixed_row_routing import fit_fixed_row
    from pst_trace_entropy import TraceRefinement
    from pst_guard_forest_v2 import absolute_floor
    from frozen_context_native import Unresolved
    from collections import Counter
    from fractions import Fraction as F
    if not math.isfinite(a.seconds)or a.seconds<=0:raise ValueError('actual source time')
    base=Path(a.base).read_bytes();old=Model(base);cp=old.wire();out=a.out
    atomic(out+'.bin',cp);source=None;W=None;T=None;report={};diag=None;row_report=None;transferred=None;verified=0;stateful=None;routing=None;route_verified=0;chosen_row=None
    status='source prep pending';pstart=perf_counter()
    def progress(M,info):
        nonlocal verified
        I=dict(info);z=I.pop('_wire')
        if M.K!=1 or M.dispatch or M.base!=base:raise AssertionError('independent no-state control')
        atomic(out+'.bin',z);verified+=1
        atomic_json(out+'.partial.json',dict(I,source=source,cp_bytes=len(z),cp_sha256=sha256(z).hexdigest(),elapsed=perf_counter()-START))
        print(json.dumps(dict(event='verified row-only source incumbent',cp_bytes=len(z),**I)),flush=True)
    def progress_route(M,info):
        nonlocal route_verified
        I=dict(info);z=I.pop('_wire')
        if M.K!=2 or M.base!=base:raise AssertionError('actual fixed-row causal routing')
        atomic(out+'.fixed_route.bin',z);route_verified+=1
        atomic_json(out+'.fixed_route.partial.json',dict(I,source=source,cp_bytes=len(z),cp_sha256=sha256(z).hexdigest(),elapsed=perf_counter()-START))
        print(json.dumps(dict(event='verified fixed-row source routing incumbent',cp_bytes=len(z),**I)),flush=True)
    try:
        raw,O,source=load_source(a);left=deadline-perf_counter()
        if left<=0:raise Refused('source read exhausted actual time')
        W=Work(math.inf if a.work is None else a.work,math.inf if a.records is None else a.records,left)
        t=perf_counter();T=Tape.from_raw(base,raw,O,W);del raw;report['tape_seconds']=perf_counter()-t
        bits=(8*max(1,T.N)).bit_length()+8
        H=Counter()
        if a.stateful:
            stateful=Model.read(Path(a.stateful).read_bytes())
            if stateful.base!=base:raise ValueError('same actual stateful public base')
            D=TraceRefinement(T,bits,W,external_records=len(T.P),public_counts=H)
            report['stateful_structure']=dict(states=stateful.K,map_count=len(stateful.ops),dispatch_count=len(stateful.dispatch),mode=stateful.mode,default_map=stateful.default)
        else:D=None
        # One necessary source count pass. Optional actual private
        # pre-byte state diagnostic collected during same chronology.
        t=perf_counter();occ=Counter()
        for R in T.docs:
            s=0
            for l,c in R:
                W.charge(1,T.N+len(T.P)+len(H),'row_control_source_counts');H[l,c]+=1
                if D is not None and D.available:
                    D.observe(l,s,c);occ[s]+=1;s=stateful.action(stateful.key(l,c))[s]
        report['count_diagnostic_seconds']=perf_counter()-t;report['actual_atom_count']=len(H)
        if D is not None:
            if D.available:
                # Actual stateful CP fee known, safe fixed-trace
                # unrestricted readout bound can price that structure.
                used=len(occ);fee_floor=8*(absolute_floor(old,used)-len(cp))if used>1 else 0
                diag=D.result(fee_floor);diag['actual_selected_cp_fee_bits']=8*(len(stateful.wire())-len(cp));diag['actual_fixed_state_count_fee_lower_bits']=fee_floor
                report['stateful_structure']['visited_prebyte_states']=len(occ)
                # Report source-known action summary only (not raw text).
                report['stateful_structure']['state_occupancy']=dict(occ)
            else:diag={'status':'optional diagnostic retention refused'}
            del D
        # Separate same-row transfer control derived from stateful rows,
        # not the independent source optimizer (no state, same FNG).
        if stateful is not None:
            A=Atoms(T,W,H);best=None
            for s,r in enumerate(stateful.rows):
                N=old.row(0,r);z=N.wire(W);l,h=A.gain(old.rows[0],r,bits);fee=8*(1<<bits)*(len(z)-len(cp))
                if best is None or l-fee>best[0]:best=(l-fee,h-fee,s,z,l,h,fee)
            if best is not None:
                L,U,s,z,l,h,fee=best
                # Exact source counts determine entire K1 likelihood.
                # Save this separate matched transferred arm, not claim
                # independently optimized; independent selected row
                # uses full decoded chronological verification below.
                Model.read(z);atomic(out+'.transferred_row.bin',z)
                transferred=dict(scope='same-stateful-row global K1 projection; not independent fit',row=s,cp_bytes=len(z),cp_sha256=sha256(z).hexdigest(),raw_ticks=(l,h),fee=fee,paid_ticks=(L,U),bits=bits)
                chosen_row=stateful.rows[s]
            del A
        # Decision-changing all-guard exact routing of the acquired row
        # BEFORE spending time on independent row-menu refinement. The
        # transferred K1 exact ticks already give a strong competitor.
        if chosen_row is not None and transferred is not None:
            R,routing=fit_fixed_row(T,chosen_row,W,competitor_paid=transferred['paid_ticks'][0],cp_cap=a.cp_cap,progress=progress_route,external_records=len(H))
            if R is not None and route_verified==0:atomic(out+'.fixed_route.bin',R.wire())
        M,row_report=fit_row_only(T,W,a.denominator_cap,a.cp_cap,progress,H)
        if verified==0:atomic(out+'.bin',M.wire())
        status=row_report['status']
    except (Refused,Unresolved,MemoryError)as e:status='resource partial: '+str(e)
    z=Path(out+'.bin').read_bytes();report.update(scope='same-source transferred K1 exact comparison, all offered fixed-row causal routing, independent finite same-row-menu K1 control',source=source,status=status,
        cp_bytes=len(z),cp_sha256=sha256(z).hexdigest(),base_cp_sha256=sha256(base).hexdigest(),verified_callbacks=verified,
        row_only=row_report,transferred_row=transferred,fixed_row_routing=routing,route_verified_callbacks=route_verified,fixed_trace=diag,actual_as_limit_bytes=limit,
        seconds_contract=a.seconds,elapsed_seconds=perf_counter()-START,named_work=None if W is None else W.n,
        peak_named_records=None if W is None else W.peak,work_by_kind=None if W is None else dict(W.stats),**nowusage())
    atomic_json(out+'.json',report);return report

def main():
    p=argparse.ArgumentParser()
    for k in ('raw','metadata','base','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--stateful');p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True)
    p.add_argument('--work',type=int);p.add_argument('--records',type=int);p.add_argument('--cp-cap',type=int);p.add_argument('--denominator-cap',type=int,action='append')
    a=p.parse_args();print(json.dumps(main_fit(a)),flush=True)
if __name__=='__main__':main()
