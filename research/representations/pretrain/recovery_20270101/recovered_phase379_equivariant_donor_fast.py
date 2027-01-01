"""Actual full same natural LDP stopped source donor-state acquisition.
Shared typed equality operations over anonymous prior records, complete
observed post events committed only after target. No raw names in code.
Selected source proposals and same-code current-only control retained;
finite full source fit in separate driver, not a derivative claim.
"""
from collections import Counter,defaultdict
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
import sys,time,resource,json,pickle,hashlib
from phase368_clock_acquisition import source,type_id,type_decode
from phase330_completed_span_panel import dy
from equivariant_donor_transport import Record,Event,Model
from donor_transport_source import proposals,RecordRow,Catalog,Timeline
from learned_causal_clock import Score
from joint_latent_parse import Limits,Refused
from portable_predictive_instrument import Limits as ALimits
from predictive_state_operations import Work,Refused as WRefused


def events(O,Y,I,V,A):
    history={};last=None;cache={};n=0
    for e in O.events(Y,I,V):
        ml,el,mh,eh=A[n];B=(dy(ml,el),min(F(1),dy(mh,eh)));R=[]
        if last is not None:
            for record,births in history.items():
                k=record.donor
                if k not in cache:
                    D=Counter()
                    for w,z in O.renderer(e.route,0,k):
                        if O.allowed(e.route,w):D[w]+=z
                    cache[k]=(sum(D.values()),D)
                z,D=cache[k]
                if z:R.append(RecordRow(record,births.view(),z,D.get(e.word,0),3 if record.root==last else 2))
        t=type_id(O.A.next_field,e.route,e.post,bool(e.word[0]),O.S);ts=O.S.types[e.post];assert len(ts)==len(e.values);E=Event(t,tuple(zip(ts,e.values,strict=True)))
        yield B,n,tuple(R),E,e.reset
        x,y=O.S.post[e.post];key=tuple(zip(y,e.values[len(x):],strict=True))if y else None
        if key is not None:
            if last is not None:history.setdefault(Record(last,key),Timeline()).append(n,n)
            last=key
        if e.word[0]:cache.clear()
        if e.reset:history={};last=None
        n+=1
    assert n==O.N

def menu(O):
    # Actual previously observed completed event-type support, not
    # all hypothetical schema combinations or an arbitrary family grid.
    P=json.loads(Path('phase371_clock_fast_source.json').read_text());assert P['complete']and P['geometry']['source_token']==O.source.hex();S=O.S
    a=tuple((tuple(q['post'][0]),tuple(q['post'][1]))for q in P['types']if all(q['post']));b=tuple((q['id'],tuple(q['post'][0]+q['post'][1]))for q in P['types']);return proposals(tuple(dict.fromkeys(a)),b,event_types=True,wildcard=True,global_event=False)

def main(sec,cells,work,limbs,out):
    t=time.monotonic();O,Y,I,V,A,M,old=source(sec);L=Limits(work,cells,sec,bits=limbs);W=Work(work,cells,sec);L0=ALimits(limbs,250000000,250000000,24,W);n=0;T=Counter();reason=None;R=None;G=None;M0=menu(O);F0=hashlib.sha256(old).hexdigest();S=1<<24
    with Catalog(M0,Score.from_LDP(M),O.old.rates,L,L0,W,24,source_token=O.source.hex(),old_token=F0,owner_certified=True,retain=False,bound_mode='none',linked=True)as C:
        try:
            for B,clock,Q,E,reset in events(O,Y,I,V,A):
                T['active']+=sum(any(r.mask>>j&1 for r in Q)for j in range(2));T['hit']+=sum(any(r.mask>>j&1 and r.hit for r in Q)for j in range(2));T['physical_occurrences']+=sum(len(r.births)for r in Q);C.add(B,clock,Q,E,reset);n+=1
                if n%10000==0:print('complete',n,'seconds',round(time.monotonic()-t,2),flush=True)
            C.seal(O.N,owner_certified=True);G=C.geometry();X=C.shortlist(old);p=X['best_linked'];p=p if p is not None and p.derivative[0]>0 else X['best'];R=[]
            if p is not None:
                q=next(q for q in X['offers'] if q.current_only and q.marker==p.marker and q.pair==p.pair);assert q.marker==p.marker and q.current_only
                z=replace(q,high=p.high,cp=p.marker.point(old,F(1,2),high=p.high,current_only=True).wire());assert Model.read(p.cp).wire()==p.cp and Model.read(z.cp).wire()==z.cp
                R=dict(best_index=p.index,pair=p.pair,score_high=p.high,guard_hex=p.marker.set.guard().wire().hex(),clear_guard_hex=None if p.marker.clear is None else p.marker.clear.guard().wire().hex(),cp_bytes=len(p.cp),same_current_cp_bytes=len(z.cp),derivative_ticks=p.derivative,linear_raw_upper_bits=None if p.raw_upper is None else p.raw_upper/S,linear_paid_upper_bits=None if p.paid_upper is None else p.paid_upper/S,profiles_retained=C.retain,minimum_fee_bits=p.fee/S,matched_current_derivative_ticks=q.derivative if q.high==p.high else (-q.derivative[1],-q.derivative[0]),marker_wire_hex=p.marker.transport((1,2)if p.high else (2,1)).wire().hex())
                if p.derivative[0]>0:Path(out+'.proposal.private.bin').write_bytes(p.cp)
                if p.derivative[0]>0 and C.retain:
                    parent=next(q0 for q0 in X['offers']if q0.current_only and q0.pair is None and q0.index==p.index+1);parent=replace(parent,high=p.high,cp=parent.marker.point(old,F(1,2),high=p.high,current_only=True).wire());Path(out+'.private.bin').write_bytes(pickle.dumps((F0,O.source.hex(),tuple(O.old.rates),p.marker,p.high,tuple(C.profile(p)),tuple(C.profile(z)),parent.marker,tuple(C.profile(parent))),protocol=5));Path(out+'.proposal.private.bin').write_bytes(p.cp)
        except(Refused,WRefused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    complete=n==O.N and reason is None;B=dict(scope='same actual whole natural TRAIN equivariant causal state selection, optimized timeline and grouped rectangle/pair residuals, no optional all-candidate U/retention; derivative not finite score',complete=complete,events=n,expected=O.N,reason=reason,source_geometry=dict(T),catalog=G,selected=R,limits=L.receipt(),named_work=W.n,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
