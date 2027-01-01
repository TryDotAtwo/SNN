"""Actual input-only cross-role identity core acquisition, then source-only
structural geometry. No answer labels in core proposal. Bound map admission
from actual compact whole-model floor, prior paid score and P(y)<=1.
"""
import json,base64,sys,time,resource
from pathlib import Path
from raw_typed_grammar import Grammar,Scheme
from raw_typed_core import InputTape,acquire
from raw_typed_answer import code_floor
from predictive_state_operations import Work,Refused
I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])));G=Grammar.read(Path(sys.argv[2]).read_bytes());cap=int(sys.argv[3]);seconds=float(sys.argv[4]);records=int(sys.argv[5]);W=Work(sys.maxsize,records,seconds);t=time.perf_counter()
try:
 T=InputTape(G,I,W,records);M,path,offers,R=acquire(T,W,records,cap);R['offers']=len(offers);R['path']=len(path);R['status']='prepared';R['seconds']=time.perf_counter()-t;R['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 if M:Path('phase169_core.private.bin').write_bytes(M.wire())
except (Refused,MemoryError,RecursionError)as e:R=dict(status='deferred',reason=str(e),seconds=time.perf_counter()-t,work=W.n)
Path('phase169_core.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
