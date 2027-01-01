"""Frozen JQG2 prospective fresh INPUT ONLY. No answer extraction,
no code/rate tuning, never reuse this input for fitting or selection.
"""
import sys,time,json,base64,hashlib,subprocess,resource
from pathlib import Path
from fractions import Fraction as F
from phase234_query_library import decode
from phase194_joint_local import read_jml,read_local
from role_capture_ppm import Packet
from role_capture_prefix import prefix_fields
from jml_field_mass import field_masses
from causal_join_emitter import View
from joint_latent_parse import Limits
from predictive_state_operations import Work,ticks
from causal_native_package import Reader

def key(a,b):return hashlib.sha256(len(a).to_bytes(8,'little')+a+b).digest()
def run(sec,records):
 t=time.perf_counter();m=json.loads(Path('phase252_query_transfer_freeze.json').read_text());assert not Path('phase252_query_transfer_result.json').exists()
 for p,v in m['models'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==v['sha256']and Path(p).stat().st_size==v['bytes']
 Z=set();old=['prontoqa_train_inputs.jsonl','prontoqa_raw_query_validation_inputs.jsonl','prontoqa_raw_query_gate_validation_inputs.jsonl','phase195_transfer_inputs.private.jsonl']
 for p in old:
  for q in map(json.loads,open(p)):Z.add(key(base64.b64decode(q['source'],validate=True),base64.b64decode(q['query'],validate=True)))
 A=[]
 for h,s in m['seeds'].items():
  B=[]
  for k,v in sorted(json.load(open(f'prontoqa_v1_source/{h}hop_random_seed{s}.json')).items(),key=lambda a:int(a[0].removeprefix('example'))):
   q=v['test_example'];B.append((q['question'].encode(),q['query'].encode())) # NO answer extraction
  A.append(B)
 X=[];seen=set();rejected=internal=0
 for P in zip(*A):
  for a,b in P:
   k=key(a,b)
   if k in Z:rejected+=1;continue
   if k in seen:internal+=1;continue
   seen.add(k);X.append((a,b))
 X=tuple(X);raw=b''.join(a+b for a,b in X);Path('phase252_transfer_input.private.raw').write_bytes(raw);Path('phase252_transfer_inputs.private.jsonl').write_text(''.join(json.dumps(dict(source=base64.b64encode(a).decode(),query=base64.b64encode(b).decode()))+'\n'for a,b in X));base=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,D,w=decode(base);jml,_=read_local(old);pp,g,M=read_jml(jml);assert G.wire()==M.G.wire();R=Reader(pp);assert R.raw(4)==b'JPP1';depth,cap=R.uint(),R.uint()
 with open('phase252_transfer_ppm.log','w')as f:subprocess.run(['./phase170_ppm_byte','phase252_transfer_input.private.raw',str(depth),str(cap),'phase252_transfer_ppm.private.bin'],stdout=f,stderr=subprocess.STDOUT,check=True)
 pbi=Path('phase252_transfer_ppm.private.bin').read_bytes();P=Packet(X,pp,pbi,trusted=True);W=Work(sys.maxsize,records,sec)
 try:
  with open('phase252_transfer_RLI.private.bin','wb')as f:_,_,E=prefix_fields(P,M.initial_wire(),W,records,sink=f.write)
 finally:P.close()
 assert E['complete'];rli=Path('phase252_transfer_RLI.private.bin').read_bytes();assert hashlib.sha256(rli).hexdigest()==E['RLI1_sha256'];Lo=Hi=A0=B0=0;bits=24;S=1<<bits;L=Limits(sys.maxsize,records,sec);C=[0]*len(D);N=0
 for (s,q),(_,j,(lo,hi)) in zip(X,field_masses(X,pp,F(*g),pbi,rli,trusted=True,select=(1,))):
  c=w[0];d=F(0)
  with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
   for k,(r,v) in enumerate(zip(D,w[1:])):
    n,h,_=r.counts(V,q);C[k]+=bool(h)
    if n:d+=v*F(h,n)
    else:c+=v
  a=(c+d/hi)/sum(w);b=(c+d/lo)/sum(w);Lo+=ticks(a,bits)[0];Hi+=ticks(b,bits)[1];A0+=ticks(1/hi,bits)[0];B0+=ticks(1/lo,bits)[1];N+=1
 assert N==len(X);fee=8*(len(base)-len(old));return dict(scope='FROZEN independent prospective input-only JQG2 transfer, fixed code/weights, same old JML shadow from initial, no answer or fit; never reuse source for model selection',frames=N,raw_bytes=len(raw),duplicate_previous_inputs_rejected=rejected,internal_duplicate_rejected=internal,old_query_NLL_bits=[A0/S,B0/S],query_raw_gain_bits=[Lo/S,Hi/S],incremental_cp_bits=fee,query_paid_gain_bits=[Lo/S-fee,Hi/S-fee],query_hit_frames_per_recipe=C,source_receipt_sha256=hashlib.sha256(Path('phase252_transfer_inputs.private.jsonl').read_bytes()).hexdigest(),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase252_query_transfer_result.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
