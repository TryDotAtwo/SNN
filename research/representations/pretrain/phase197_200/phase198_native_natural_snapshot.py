"""Actual native old PPM trained-state export. Same canonical natural TRAIN raw chronology.
No repeated full grammar benchmark; role state already verified Phase196."""
import json,time,sys,resource
from pathlib import Path
from fractions import Fraction as F
from native_positive_prefix import Lib,NativePPM,NativeField,Builder,field_cap,NIL
from phase194_joint_local import read_jml
from jmr_online import Limits,PPMConfig,PPM
cp=Path('phase192_natural_local_local.private.bin').read_bytes();P,g,M=read_jml(cp);C=PPMConfig.read(P)
data=Path('phase183_wikitext_input.private.raw').read_bytes();assert len(data)==319600
t=time.perf_counter();L=Limits(512*1024**2,2**22,sys.maxsize,60);lib=Lib(Path('libnative_positive_prefix.so').resolve());old=NativePPM(lib,C,L,physical_bytes=C.cap);a,b=C.length[0];B=Builder(1,L,F(0));B.raw_id(NIL,F(a,a+b),1,{},1);D=B.finish()
with NativeField(lib,D,L,native_cap=field_cap(L,D,old,len(data))) as field:
 # Field used only to advance the SAME native PPM on observed bytes;
 # hazard does not change PPM update. No grammar/field-law score here.
 z=field.feed(old,data);assert z['complete']
r=old.receipt();p=old.wire();q=PPM.read(C,L,p);assert q.wire()==p;state=Path('phase196_natural_role_state.private.bin').read_bytes();Path('phase198_natural_ppm_state.private.bin').write_bytes(p)
out=dict(scope='actual canonical trained natural PPM state, no grammar benchmark',raw_bytes=len(data),ppm=r,ppm_state_bytes=len(p),role_state_bytes=len(state),initial_bytes=len(cp),component_total_bytes=len(p)+len(state)+len(cp),restore=True,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);old.close();Path('phase198_natural_snapshot.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
