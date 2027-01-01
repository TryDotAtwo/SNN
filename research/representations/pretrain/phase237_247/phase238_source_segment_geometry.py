"""Actual source-only causal raw-segment geometry using learned typed
operations on earlier completed segments. No query or answer targets
used to propose source operations. Geometry/descriptor comparison only.
"""
import sys,time,json,base64,resource
from collections import Counter
from pathlib import Path
from fractions import Fraction as F
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,op_ref,blocks
from phase219_query_binding_bank import read as read_bank
from causal_span_binding import literal,STOP
from jml_symbol_mass import symbol_masses,first_delimiter_segments
from predictive_state_operations import Work,Refused,ticks

def segment(w,values,W):
 """Lossless physical proposal descriptor: prior segment+actual op or
 literal. No current target used as available source memory."""
 n=len(w);D=[None]*(n+1);D[n]=(len(STOP),(),())
 for p in range(n-1,-1,-1):
  best=None
  def put(q,z,selected,decoded):
   nonlocal best
   a=D[q];v=(len(z)+a[0],selected+a[1],decoded+a[2]);
   if best is None or v[0]<best[0]:best=v
  for q in range(p+1,n+1):put(q,literal(w[p:q]),(),(w[p:q],))
  for x,(i,j,z) in values.items():
   if x and w.startswith(x,p):put(p+len(x),z,((p,p+len(x),i,j),),(x,))
  W.charge(n-p+len(values),kind='actual earlier source operation descriptor');D[p]=best
 a,s,r=D[0];assert b''.join(r)==w;return a,s

def run(sec,records):
 t=time.perf_counter();X=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open('prontoqa_train_inputs.jsonl')));pp,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;s0=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);q0=read_bank(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);s1=read_bank(Path('phase224_composed_bank.private.bin').read_bytes(),G);bank=read_bank(Path('phase225_composed_query_bank.private.bin').read_bytes(),G);src=tuple(range(len(s0.ops)))+tuple(range(len(q0.ops),len(s1.ops)));assert bank.ops[:len(s1.ops)]==s1.ops
 D=tuple(G.tok.words[i]for i in G.source_delims);W=Work(sys.maxsize,records,sec);S=1<<24;a=b=seg=repeat=positive=raw=desc=served=coverage=multi=0;frames=parity=parity_nonempty=0;stops=0;reason=None;rupper=0
 try:
  for i,j,A in symbol_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(0,)):
   s=X[i][0];Z=tuple(first_delimiter_segments(s,D));C,_=blocks(G,s);parity+=tuple(s[l:r]for l,r,st in Z if l<r)==C;parity_nonempty+=tuple(s[l:r]for l,r,st in Z if l<r)==tuple(x for x in C if x);V={};past=Counter();n=0
   for l,r,st in Z:
    w=s[l:r];lo=hi=F(1)
    for x,y in A[l:r+int(st)]:lo*=x;hi*=y
    a+=ticks(1/hi,24)[0];b+=ticks(1/lo,24)[1];seg+=1;stops+=st
    if not st:
     if n and past[w]:
      repeat+=1;u=F(past[w],n)/lo
      if u>1:positive+=1;rupper+=ticks(u,24)[1]
     m,P=segment(w,V,W);raw+=len(literal(w))+len(STOP);desc+=m;served+=sum(y-x for x,y,i0,j0 in P);coverage+=bool(P);multi+=len(P)>1
     # Only after the actual delimiter event is complete is its raw
     # context made available to later source event providers.
     for j0 in src:
      x=bank.apply(j0,(w,));z=op_ref(n,j0);v=V.get(x)
      if x and (v is None or len(z)<len(v[2])):V[x]=(n,j0,z)
     past[w]+=1;n+=1
    W.charge(1,records=sum(len(x)+len(z)+4 for x,(i0,j0,z)in V.items()),kind='actual causal segment records')
   frames+=1
   if frames%100==0:print('source',frames,seg,coverage,round(time.perf_counter()-t,2),flush=True)
 except (Refused,MemoryError,RecursionError)as e:reason=str(e)
 return dict(scope='actual source-only causal first-delimiter/STOP events, prior completed learned operations only; descriptor geometry not raw likelihood gain; no answers/TEST',frames=frames,expected_frames=len(X),complete=frames==len(X)and reason is None,reason=reason,source_segment_events=seg,field_STOP_events=stops,actual_tokenizer_block_parity_frames_including_empty_trailing_block=parity,actual_nonempty_tokenizer_block_parity_frames=parity_nonempty,raw_source_nll_bits=[a/S,b/S],prior_exact_repeat_hits=repeat,prior_repeat_positive_events=positive,prior_repeat_all_rate_raw_upper_bits=rupper/S,descriptor_complete_events_with_copy=coverage,descriptor_events_with_multiple_refs=multi,descriptor_bytes_covered=served,old_literal_descriptor_bytes=raw,new_operation_descriptor_bytes=desc,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase238_source_segment_geometry.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
