"""Exact same admitted NDU1 deterministic source trajectory, incremental
occurrence-partition sufficient view. Independently compare general PGM
first complete epoch with actual unique matching effect, then exact full
source chart. No new model family, cap inflation or heldout.
"""
import json,time,resource,sys,hashlib,struct
from pathlib import Path
from fractions import Fraction as F
from nominal_actual_source import acquire,encode,decode
from nominal_reification import Schema
from nominal_unique_binding import Filter
from nominal_entity_partition import Contract,UniqueEngine
from nominal_witness_adapter import Witnesses
from joint_latent_parse import Limits,Arithmetic,Refused
from role_capture_prefix import endpoint
from predictive_state_operations import ticks

def main(sec,cells,work,limbs,out):
    t=time.monotonic();O,Y,I,V=acquire(sec);S0=O.S;S=Schema(S0.pre,S0.types,(None,)+tuple(tuple(range(len(X),len(X)+len(Z)))for X,Z in S0.post[1:]),tuple(0 for _ in S0.post));r=next(j for j,(X,Z)in enumerate(S0.post)if X and X==Z);route=S0.route(S0.post[r][0]);C=Contract(S,route,r,r,0);old=O.old.wire();z=Path('phase355_nominal_unique_source.anchor.private.bin').read_bytes();cp=encode(old,C.model());assert z==cp;_,M=decode(cp);C.check(M)
    L=Limits(work,cells,sec-(time.monotonic()-t),bits=limbs);P=UniqueEngine(M,C,L,provider_token=hashlib.sha256(old).digest(),owner_certified=True,renderer=O.renderer,allowed=O.allowed);A=Arithmetic(L);W=Witnesses(cache_cells=0,retain=True);G=Filter(M,A,provider_token=hashlib.sha256(old).digest(),owner_certified=True,renderer=O.renderer,allowed=O.allowed,witnesses=W,canon_records=0);n=parity=0;parity_done=False;rows=[];raw=[0,0];active=hits=0;reason=None
    try:
        for e in O.events(Y,I,V):
            u=P.observe(e.route,e.pre,e.word,e.old_mass,e.post,e.values,e.reset);a,h,lo,hi=u['a'],u['h'],*u['relative'];assert 0<lo<=hi
            if G is not None:
                Q=G.pending(e.route,e.pre);aa=hh=F(0)
                try:
                    for b,p in Q.rows:
                        assert p[0]==p[1]
                        if b.word is None:aa+=p[0]
                        elif b.word==e.word:hh+=p[0]
                    assert (a,h)==(aa,hh)
                    _,v=G.observe(e.route,e.pre,e.word,e.old_mass,e.post,e.values,e.reset,pending=Q,relative=False);Q=None
                    if v is None:v=G.cut_point()
                    assert v==(lo,hi);parity+=1
                finally:
                    if Q is not None:Q.close()
                if e.reset and P.stats['unique_render_effect']>0:
                    G.close();G=None;W.invalidate();parity_done=True
            raw[0]+=ticks(lo,24)[0];raw[1]+=ticks(hi,24)[1];n+=1
            if a==1:rows.append((0,0,1,0,1,0))
            else:
                assert a==F(1,2) and e.route==route;active+=1;hits+=bool(h);ml,el=endpoint(2*h/e.old_mass[1],False)if h else(1,0);mh,eh=endpoint(2*h/e.old_mass[0],True)if h else(1,0);rows.append((int(bool(h)),1,ml,el,mh,eh))
        assert n==O.N
    except (Refused,TimeoutError,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    finally:
        if G is not None:G.close()
        P.close();W.close()
    complete=reason is None and n==O.N;S=1<<24
    if complete:Path(out+'.private.bin').write_bytes(b''.join(struct.pack('<QQQqQq',*r)for r in rows))
    B=dict(scope='actual exact same NDU1 deterministic source and occurrence partition view; general PGM parity complete actual prefix including unique effect; no new architecture/heldout',source_token=O.source.hex(),old_sha256=hashlib.sha256(old).hexdigest(),cp_sha256=hashlib.sha256(cp).hexdigest(),cp_bytes=len(cp),old_bytes=len(old),events_completed=n,expected=O.N,complete=complete,reason=reason,parity_events=parity,parity_unique_effect_epoch_complete=parity_done,active=active,hits=hits,raw_bits=[v/S for v in raw]if complete else None,prefix_raw_bits=[v/S for v in raw],stats=dict(P.stats),limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
