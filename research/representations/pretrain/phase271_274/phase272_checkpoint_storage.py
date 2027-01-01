"""Actual trained private JXQ1 lossless archive. No raw source read."""
from pathlib import Path
import json,time,resource
from causal_checkpoint_storage import layouts,wire,decode,encode
from causal_query_library_online import restore
from jmr_online import Limits
import sys
t=time.perf_counter();p=Path('phase261_query_trained.private.bin');z=p.read_bytes();D=[]
for k,a in layouts(z):
 w=wire(k,len(z),a);t0=time.perf_counter();assert decode(w,max_bytes=len(z))==z;D.append(dict(layout=k,wire_bytes=len(w),decode_seconds=time.perf_counter()-t0))
w=encode(z);assert len(w)==min(x['wire_bytes']for x in D);Path('phase272_storage_checkpoint.private.bin').write_bytes(w)
L=Limits(512*1024**2,2**22,sys.maxsize,90);t0=time.perf_counter();A,S,_,old=restore(decode(w,max_bytes=len(z)),L);assert S.frames==1000;assert old==Path('phase201_structured_trained_joint.private.bin').read_bytes()
r=dict(scope='lossless private portable storage of byte-identical trained JXQ1; no live state, quality or inference speed claim',snapshot_bytes=len(z),stored_bytes=len(w),layout=w[4],layouts=D,restored_frames=S.frames,exact_old_snapshot=True,actual_decode_restore_seconds=time.perf_counter()-t0,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase272_checkpoint_storage.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
