"""One actual decoded nominal entity-node source pilot and exact resource
admission. All actual owner source likelihood, strongest direct LDJ1 old,
no independent evaluation or new prior selection. Failed/partial point
never treated as complete or a mathematical exclusion.
"""
import json,time,resource,sys,hashlib
from pathlib import Path
from nominal_actual_source import acquire,encode,decode
from nominal_reification import Schema
from nominal_entity_builder import pilot
from nominal_binding_language import Filter
from nominal_witness_adapter import Witnesses
from joint_latent_parse import Limits,Arithmetic,Refused
from predictive_state_operations import ticks
from fractions import Fraction as F

def main(sec,cells,work,precision,limbs,out):
    t=time.monotonic();O,Y,I,V=acquire(sec);S0=O.S;S=Schema(S0.pre,S0.types,(None,)+tuple(tuple(range(len(X),len(X)+len(Z)))for X,Z in S0.post[1:]),tuple(0 for _ in S0.post))
    # Actual typed nonempty prior/current role pair. This is one offered
    # physical entity construction, not a sweep over masks/architectures.
    r=next((j for j,(X,Z)in enumerate(S0.post)if X and X==Z),None)
    if r is None:raise ValueError('actual no compatible recurrent typed source relation')
    P=pilot(S,S0.route(S0.post[r][0]),r,r,0);old=O.old.wire();M=P.coupled;cp=encode(old,M);assert encode(*decode(cp))==cp;size=tuple(len(encode(old,m))for m in (P.coupled,P.fresh,P.detached));Path(out+'.proposal.private.bin').write_bytes(cp)
    # Actual source geometry known peak435 directly observed distinct
    # pair links. Bound canonical candidate work by remaining named cell
    # budget divided by actual graph operation cost floor; no semantics.
    G=json.loads(Path('phase339_relational_source_geometry.json').read_text());canon=max(1,cells//max(1,G['peak_pair_unique_links']*len(M.P.templates)))
    L=Limits(work,cells,max(.001,sec-(time.monotonic()-t)),bits=limbs);A=Arithmetic(L,precision);W=Witnesses(cache_cells=0,retain=False);N=Filter(M,A,provider_token=hashlib.sha256(old).digest(),owner_certified=True,renderer=O.renderer,allowed=O.allowed,witnesses=W,canon_records=canon);n=0;factors=0;raw=[0,0];covered=0;reason=None;peak=1;resets=0
    try:
        for e in O.events(Y,I,V):
            _,z=N.observe(e.route,e.pre,e.word,e.old_mass,e.post,e.values,e.reset,relative=False);n+=1;peak=max(peak,len(N.states));resets+=e.reset
            if z is None:z=N.cut_point()
            if z is not None:
                if z[0]<=0:raise Refused('actual strict positive nominal factor unresolved')
                raw[0]+=ticks(F(z[0]),24)[0];raw[1]+=ticks(F(z[1]),24)[1];factors+=1;covered=n
        if n!=O.N:raise Refused('actual source extent not complete')
        if covered!=n:z=N.mass();raw[0]+=ticks(F(z[0]),24)[0];raw[1]+=ticks(F(z[1]),24)[1];covered=n;factors+=1
    except (Refused,TimeoutError,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    finally:stats=dict(N.stats);N.close();W.close()
    complete=reason is None and n==O.N and covered==n;S=1<<24;B=dict(scope='one actual nominal node coupling proposal on complete strongest LDJ1 old source; partial/refusal not an exclusion; fresh and detached physical controls priced, no separate fit or heldout',source_token=O.source.hex(),old_sha256=hashlib.sha256(old).hexdigest(),cp_sha256=hashlib.sha256(cp).hexdigest(),cp_bytes=size,coupled_extra_bytes=size[0]-len(old),events_completed=n,expected=O.N,factor_covered_events=covered,factors=factors,resets=resets,peak_worlds=peak,complete=complete,reason=reason,raw_bits=[v/S for v in raw]if complete else None,paid_bits=[v/S-8*(len(cp)-len(old))for v in raw]if complete else None,completed_factor_prefix_raw_bits=[v/S for v in raw],filter_stats=stats,witnesses=W.receipt(),canonical_records=canon,limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]),indent=2))
