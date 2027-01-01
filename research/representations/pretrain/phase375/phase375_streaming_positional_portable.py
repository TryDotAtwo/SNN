"""Actual source prefix verification of physical positive relative-age reader.
Select first complete pair whose prior links activate both decoded score classes.
No target loss selection, heldout, or repeated full-source replay.
"""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import json,time,sys,resource,struct
from positional_donor_model import Model
from streaming_positional_donor_reader import Reader
from delimiter_template_transfer import Expert as Backward
from age_histogram import Classes
from causal_completed_span import Provider,STOP
from phase315_content_source import read
from jmr_online import Limits

def prefix(P,Y,g):
    # Independent chronological count reference, no model score lookups.
    start=clock=0;last=None;links=[];C=Classes.from_guard(g)
    for i,(y,) in enumerate(struct.iter_unpack('<H',Y)):
        z=P.push(y)
        if z is None:continue
        if z.reset:start=i+1;clock=0;last=None;links=[];continue
        ns=tuple(P.G.templates[z.template].namespaces);k=(ns,z.arguments)if ns else None
        if k is not None:
            if last is not None:links.append((last,k,clock))
            last=k
        clock+=1
        if len({C.at(clock-t)for s,k,t in links})==len(C.ids) and all(any(s==last and C.at(clock-t)==c for s,k,t in links)for c in C.ids):
            Q={}
            for s,k,t in links:
                c=C.at(clock-t);row=Q.setdefault(c,{});m,n=row.get(k,(0,0));row[k]=(m+int(s==last),n+1)
            return start,i+1,Q
    raise ValueError('actual source missing active paired age classes')

def rows(x):return {k:(m,n)for k,m,n in x}

def main(sec,cap,bits,work,out):
    t=time.monotonic();z=Path('phase365_positional_source_chart.proposal.private.bin').read_bytes();M=Model.read(z);o=Path('phase346_joint_donor_portable.trained.private.bin').read_bytes();old=Path('phase346_joint_donor_portable.initial.private.bin').read_bytes();assert M.old==old;w=M.trained(o);L=Limits(cap,bits,work,sec);R=Reader.restore(w,L,stm_route="stream");assert R.snapshot()==w
    J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);P=Provider(R.P.G,2);a,b,Q=prefix(P,Y,M.guard);print('actual structural prefix bytes',b-a,'offset',a,flush=True)
    for i,(y,) in enumerate(struct.iter_unpack('<H',Y[2*a:2*b])):
        p=R.observe(y);assert p>0
        if i%100==0:print('prefix',i,flush=True)
    assert not R.par
    ids=R.history.C.ids
    for c in ids:
        one={j:int(j==c)for j in ids};assert rows(R.weighted_counts(tickets=one))==rows(R.weighted_counts(force='direct',tickets=one))==Q[c]
    assert rows(R.weighted_counts())==rows(R.weighted_counts(force='direct'))
    assert all(T.root.count for T in R.T)
    # One independent exact finite branch at the actual active prefix;
    # same actual shared old immutable field, no old replay or mutation.
    before=time.monotonic();nw=L.n;S=R.old;S.prepare();assert S.path=="stream" and S.V is not None and S.b>0
    E=Backward(S.old.B.R.M,S.P.phase,S.P.D[S.P.phase],S.Budget.work,budget=S.Budget,project=False,_laws=S.old.B.R.F.A.A);R0=None
    try:
        R0=S.E.next(S.V);assert E.prefix_mass(S.par)==S.z
        assert all(E.prefix_mass(S.par+(y,))==R0.D.get(y,F(0))/S.E.normal for y in range(257))
    finally:
        if R0 is not None:R0.close()
        E.close();S.prepare()
    ref_seconds=time.monotonic()-before;ref_work=L.n-nw
    A=R.law();assert min(A)>0 and sum(A)==1;y=max(range(257),key=A.__getitem__)
    assert R.probability(y)==A[y] and R.observe(y)==A[y]
    while R.P.fields%2 or R.par or not R.history.reset_cut():
        A=R.law();assert R.probability(STOP)==A[STOP]and R.observe(STOP)==A[STOP]
    s=R.snapshot();R2=Reader.restore(s,L,stm_route="stream");assert R2.law()==R.law() and R2.snapshot()==s
    Path(out+'.initial.private.bin').write_bytes(z);Path(out+'.trained.private.bin').write_bytes(w)
    P=json.loads(Path('phase365_positional_source_chart.json').read_text());raw=next(x['raw_bits']for x in P['offers']if x['rate']==[M.rate.numerator,M.rate.denominator]);d=len(z)-len(old);f=len(w)-len(o)
    B=dict(scope='same actual LPT1 strongest trained checkpoint and Phase369 structural prefix, forced exact streaming shared STM reader; independent actual finite-component 257-law parity, direct age count parity, active full law and reset restore; CPU local continuation only, no independent quality/GPU',initial_bytes=len(z),old_initial_bytes=len(old),trained_bytes=len(w),old_trained_bytes=len(o),raw_bits=raw,paid_initial=[x-8*d for x in raw],paid_trained=[x-8*f for x in raw],prefix_events=b-a,active_classes=len(ids),active_rooted_counts={str(c):sum(m for m,n in Q[c].values())for c in ids},active_detached_counts={str(c):sum(n for m,n in Q[c].values())for c in ids},active_full_law_and_reset_restore=True,finite_full_law_backward_parity=True,reference_seconds=ref_seconds,reference_work=ref_work,implementation_seconds_excluding_reference=time.monotonic()-t-ref_seconds,implementation_named_work_excluding_reference=L.n-ref_work,stm_execution=R.receipt()["stm_execution"],seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limits=L.receipt());Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__': print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
