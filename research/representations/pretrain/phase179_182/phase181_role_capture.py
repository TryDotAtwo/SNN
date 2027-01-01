"""Actual input-only role capture proposal, then proper all-path score.
No answers, no heldout, same original chronological PBI1 source receipt.
Canonical preflight ranks only; exact source full marginal and fee authority.
"""
import sys,json,base64,time,resource
from pathlib import Path
from raw_typed_grammar import Grammar
from raw_typed_core import CoreBank
from role_capture_ppm import Packet,preflight,score_fields
from phase170_ppm_reserve_grammar import fit_gate
from predictive_state_operations import Work,Refused
I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])));G=Grammar.read(Path(sys.argv[2]).read_bytes());C=CoreBank.body(Path(sys.argv[3]).read_bytes());pp=Path('phase166_joint_input_ppm.private.bin').read_bytes();L=Path('phase170_ppm_byte.private.bin').read_bytes();P=Packet(I,pp,L,trusted=True);rec=int(sys.argv[4]);t=time.perf_counter();W=Work(sys.maxsize,rec,float(sys.argv[5]));O={}
try:
 Q,R=preflight(P,G,C,W,rec);R.pop('binding',None);O=dict(scope='actual TRAIN role capture proper input candidate only, no answer/test',preflight=R,elapsed_preflight=time.perf_counter()-t)
 if R['complete'] and R['best']!=0:
  W=Work(sys.maxsize,rec,float(sys.argv[6]));A,g,Z=score_fields(P,G,C,Q,W,rec);Z.pop('binding',None);O['marginal']=Z
  if Z['likelihood_complete'] and Z['complete']:
   F,z=fit_gate(A,pp,g);old=json.load(open('phase170_ppm_reserve_grammar.json'))['best']['paid'];O['fit']=F;O['improvement_vs_current_input_paid']=[F['best']['paid'][0]-old[1],F['best']['paid'][1]-old[0]]
   if O['improvement_vs_current_input_paid'][0]>0:Path('phase181_role_capture.private.bin').write_bytes(z)
except (Refused,MemoryError,RecursionError)as e:O=dict(status='deferred',reason=str(e),previous=O)
P.close();O['seconds']=time.perf_counter()-t;O['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase181_role_capture.json').write_text(json.dumps(O,indent=2));print(json.dumps({k:v for k,v in O.items()if k!='preflight'}));
