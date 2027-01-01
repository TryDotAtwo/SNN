"""Actual same natural TRAIN prior-field old template/capture/donor span law.
No new mutable learned state, no per-target parse or old PPM traversal.
"""
import json,hashlib,resource,struct,sys,time
from pathlib import Path
from causal_completed_span import Provider,STOP
from global_ppm_suffix import Model
from phase194_joint_local import read_jml
from role_capture_ppm import captures
from phase315_content_source import read
from phase330_completed_span_panel import mul,dy
from role_capture_prefix import endpoint
from shared_template_span import Expert
from predictive_state_operations import ticks

def main(sec,cap,out):
    t=time.monotonic();J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());Y=read(J['columns']['y']);I=read(J['columns']['inverse']);o=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(o).hexdigest()==J['binding']['old_sha256'];A=read_jml(Model.read(o).jml)[2];P=Provider(A.G,2);rows=[];field=bytearray();spans=stops=active=hits=positive=upper=work=fast=0;a=b=1;c=d=0
    def W(n):
        nonlocal work
        work+=n
        if work>cap or time.monotonic()-t>sec:raise TimeoutError('actual full source work or wall cap')
    X=Expert(A,0,P.D[0],W);fast+=X.cached is None
    for j,((y,),(ml,el,mh,eh))in enumerate(zip(struct.iter_unpack('<H',Y),struct.iter_unpack('<QqQq',I),strict=True)):
        if j%1024==0:W(1)
        a,c=mul(a,c,ml,el,False);b,d=mul(b,d,mh,eh,True)
        if y!=STOP:field.append(y)
        z=P.push(y)
        if z is None:continue
        q=X.mass(z.body,z.delimiter);h=bool(q);n=bool(X.normal);assert 0<=q<=1 and h<=n;active+=n;hits+=h;spans+=1
        if q:
            ml,el=endpoint(q,False);mh,eh=endpoint(q,True);a,c=mul(a,c,ml,el,False);b,d=mul(b,d,mh,eh,True);q0=dy(b,d)
            if q0>1:positive+=1;upper+=ticks(q0,24)[1]
        rows.append((int(h),int(n),a,c,b,d));a=b=1;c=d=0
        if y==STOP:
            A.update(bytes(field),z.phase);field.clear();stops+=1
            if j+1<J['events']:X=Expert(A,P.phase,P.D[P.phase],W);fast+=X.cached is None
    assert j+1==J['events'] and stops==J['binding']['fields'] and not P.buf
    Path(out+'.private.bin').write_bytes(b''.join(struct.pack('<QQQqQq',*r)for r in rows));B=dict(scope='actual complete source same existing prior-field finite template/atom/donor law, exact all valid rendering paths; no fitted point',events=J['events'],spans=spans,stops=stops,active=active,hits=hits,positive=positive,free_per_span_upper_bits=upper/(1<<24),factorized_fields=fast,work=work,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),indent=2))
