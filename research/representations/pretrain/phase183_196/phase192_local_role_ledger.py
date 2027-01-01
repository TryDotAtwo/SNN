"""Actual local next-byte+STOP ratio ledger, full field parity and gate fit.
Same source/PBI receipt, positive exact directed prefix laws, no TEST.
"""
import json,base64,sys,time,hashlib,resource
from pathlib import Path
from fractions import Fraction as F
from raw_typed_grammar import Grammar
from raw_typed_core import CoreBank
from role_capture_ppm import Packet,Adaptive,preflight
from role_capture_prefix import prefix_fields
from phase182_joint_role import read_jmr
from phase168_field_mixture import score
from phase187_local_gate import fit,wire
from predictive_state_operations import Work,Refused

inp,ppcp,pbi,seed,prior,out=sys.argv[1:7];sec=float(sys.argv[7]);rec=int(sys.argv[8]);rate_sec=float(sys.argv[9]);t=time.perf_counter();I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(inp)));P0=Path(ppcp).read_bytes();L=Path(pbi).read_bytes();P=Packet(I,P0,L,trusted=True);R0=json.load(open(prior));O={}
try:
 if seed.endswith('.private.bin') and Path(seed).read_bytes().startswith(b'JMR1'):
  p,g,M=read_jmr(Path(seed).read_bytes());assert p==P0;gcp=M.initial_wire()
 elif Path(seed).read_bytes().startswith((b'JCR1',b'JAG1')):gcp=Path(seed).read_bytes()
 else:
  G=Grammar.read(Path(seed).read_bytes());W=Work(sys.maxsize,rec,sec);Q,Z=preflight(P,G,CoreBank(),W,rec);Z.pop('binding',None);assert Z['complete'];gcp=Adaptive(G,CoreBank(),Q).initial_wire();O['reconstructed_preflight']=dict(fields=Z['fields'],candidate_count=len(Z['candidate_rows']),initial_bytes=len(gcp),seconds=time.perf_counter()-t);Path(out+'_role_seed.private.bin').write_bytes(gcp)
 W=Work(sys.maxsize,rec,sec);tt=time.perf_counter();path=out+'_ratio.private.bin'
 with open(path,'wb')as f:pkt,Q,Z=prefix_fields(P,gcp,W,rec,sink=f.write)
 Z0=dict(Z);Z0.pop('binding',None);Z0.pop('grammar_cp_sha256',None);Z0.pop('RLI1_sha256',None);O['ledger']=Z0;O['ledger_seconds']=time.perf_counter()-tt
 if Z['complete']:
  assert Path(path).stat().st_size==Z['packet_bytes']and hashlib.sha256(Path(path).read_bytes()).hexdigest()==Z['RLI1_sha256']
  r=R0['fit']['best'];a,b=r['rate'];fee=8*(r['bytes']-len(P0));l=score(Q,a,b,fee);h=score(Q,a,b,fee,True);assert max(float(l),r['paid'][0])<=min(float(h),r['paid'][1]);O['field_parity']=dict(complete=True,prior_overlap=True,paid=[float(l),float(h)])
  A,z=fit(path,P0,gcp,rate_sec);O['local_fit']=A;O['local_minus_prior_field_paid']=[A.get('best_paid',[0,0])[0]-r['paid'][1],A.get('best_paid',[0,0])[1]-r['paid'][0]];Path(out+'_local.private.bin').write_bytes(z)
except (Refused,MemoryError,RecursionError)as e:O=dict(status='resource_partial',reason=str(e),previous=O)
P.close();O['scope']='actual chronological raw TRAIN local per-byte+STOP proper gate; no answers/TEST';O['seconds']=time.perf_counter()-t;O['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path(out+'.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
