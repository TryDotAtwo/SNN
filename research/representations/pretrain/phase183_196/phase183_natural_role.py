"""Actual natural-text TRAIN-only role capture check on independently
selected chronological stored-row framing; same matched PPM baseline.
No answer/TEST. No target-dependent parser or split selection.
"""
import json,base64,sys,time,resource
from pathlib import Path
from raw_typed_grammar import Grammar
from raw_typed_core import CoreBank
from role_capture_ppm import Packet,preflight,score_fields
from phase170_ppm_reserve_grammar import fit_gate
from predictive_state_operations import Work,Refused
I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open('phase183_wikitext_inputs.private.jsonl')));G=Grammar.read(Path(sys.argv[1]).read_bytes());P0=Path('phase183_wikitext_input_ppm.private.bin').read_bytes();L=Path('phase183_wikitext_ppm_byte.private.bin').read_bytes();C=CoreBank();P=Packet(I,P0,L,trusted=True);t=time.perf_counter();rec=int(sys.argv[2]);W=Work(sys.maxsize,rec,float(sys.argv[3]));O={}
try:
 Q,R=preflight(P,G,C,W,rec);R.pop('binding',None);O=dict(scope='actual natural WikiText TRAIN source-only role capture preflight and proper marginal, same PPM, no TEST',preflight=R,elapsed_preflight=time.perf_counter()-t,grammar_bytes=len(G.wire()),templates=len(G.templates))
 if R['complete']:
  W=Work(sys.maxsize,rec,float(sys.argv[4]));A,g,Z=score_fields(P,G,C,Q,W,rec);Z.pop('binding',None);O['marginal']=Z
  if Z['likelihood_complete']and Z['complete']:
   F,z=fit_gate(A,P0,g);O['fit']=F
   if F['paid_winner']:Path('phase183_natural_role.private.bin').write_bytes(z)
except (Refused,MemoryError,RecursionError)as e:O=dict(status='deferred',reason=str(e),previous=O)
P.close();O['seconds']=time.perf_counter()-t;O['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase183_natural_role.json').write_text(json.dumps(O,indent=2));print(json.dumps({k:v for k,v in O.items()if k!='preflight'}))
