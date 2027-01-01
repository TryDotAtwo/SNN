"""One actual deterministic evidence-conditioned nominal source trajectory.
Complete positive head support held fixed, exact all-path prior mass and
actual unique post-effect. Produce source chart for all positive shared
head rates, neutral no-effect comparator later. No stochastic approximation.
"""
import json,time,resource,sys,hashlib,struct
from pathlib import Path
from fractions import Fraction as F
from nominal_actual_source import acquire,encode,decode
from nominal_reification import Schema
from nominal_unique_binding import proposal,Filter
from nominal_witness_adapter import Witnesses
from joint_latent_parse import Limits,Arithmetic,Refused
from role_capture_prefix import endpoint
from predictive_state_operations import ticks

def main(sec,cells,work,limbs,out):
    t=time.monotonic();O,Y,I,V=acquire(sec);S0=O.S;S=Schema(S0.pre,S0.types,(None,)+tuple(tuple(range(len(X),len(X)+len(Z)))for X,Z in S0.post[1:]),tuple(0 for _ in S0.post));r=next(j for j,(X,Z)in enumerate(S0.post)if X and X==Z);route=S0.route(S0.post[r][0]);M=proposal(S,route,r,r,0);old=O.old.wire();cp=encode(old,M);assert encode(*decode(cp))==cp;Path(out+'.anchor.private.bin').write_bytes(cp)
    L=Limits(work,cells,sec-(time.monotonic()-t),bits=limbs);A=Arithmetic(L);W=Witnesses(cache_cells=0,retain=True);N=Filter(M,A,provider_token=hashlib.sha256(old).digest(),owner_certified=True,renderer=O.renderer,allowed=O.allowed,witnesses=W,canon_records=0);n=0;raw=[0,0];rows=[];active=hits=0;reason=None;R0=F(1,2)
    try:
        for e in O.events(Y,I,V):
            Q=N.pending(e.route,e.pre);a=h=F(0)
            try:
                for b,p in Q.rows:
                    assert p[0]==p[1]
                    if b.word is None:a+=p[0]
                    elif b.word==e.word:h+=p[0]
                lo=a+h/e.old_mass[1];hi=a+h/e.old_mass[0];assert 0<lo<=hi
                _,z=N.observe(e.route,e.pre,e.word,e.old_mass,e.post,e.values,e.reset,pending=Q,relative=False);Q=None
                if z is None:z=N.cut_point()
                assert z is not None and z[0]==lo and z[1]==hi
                raw[0]+=ticks(lo,24)[0];raw[1]+=ticks(hi,24)[1];n+=1
                if a==1:rows.append((0,0,1,0,1,0))
                else:
                    assert a==1-R0 and e.route==route;active+=1;hits+=bool(h);z0=h/R0/e.old_mass[1];z1=h/R0/e.old_mass[0];ml,el=endpoint(z0,False)if h else(1,0);mh,eh=endpoint(z1,True)if h else(1,0);rows.append((int(bool(h)),1,ml,el,mh,eh))
            finally:
                if Q is not None:Q.close()
            if n%10000==0:print('completed spans',n,'seconds',round(time.monotonic()-t,2),flush=True)
        assert n==O.N
    except(Refused,TimeoutError,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
    finally:stats=dict(N.stats);N.close();W.close()
    complete=reason is None and n==O.N;S0=1<<24
    if complete:Path(out+'.private.bin').write_bytes(b''.join(struct.pack('<QQQqQq',*r)for r in rows))
    B=dict(scope='one actual deterministic unique-effect positive-support trajectory vs strongest LDJ1; actual fixed-head source chart, refusal not exclusion',source_token=O.source.hex(),old_sha256=hashlib.sha256(old).hexdigest(),cp_bytes=len(cp),old_bytes=len(old),cp_sha256=hashlib.sha256(cp).hexdigest(),events_completed=n,expected=O.N,complete=complete,reason=reason,active=active,hits=hits,raw_bits=[v/S0 for v in raw]if complete else None,paid_bits=[v/S0-8*(len(cp)-len(old))for v in raw]if complete else None,prefix_raw_bits=[v/S0 for v in raw],filter_stats=stats,witnesses=W.receipt(),limits=L.receipt(),seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
