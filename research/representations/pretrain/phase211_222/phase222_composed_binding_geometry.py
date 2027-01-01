"""Actual source-only repetition across decoded learned operation
outputs; exact separate-context code, no semantic score or answers."""
import json,base64,time,resource,sys
from pathlib import Path
from collections import Counter
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,blocks
from phase219_query_binding_bank import read as read_query_bank
from multi_span_binding import Memory
from causal_span_binding import literal,STOP
from predictive_state_operations import Work,Refused

t=time.perf_counter();sec=float(sys.argv[1]);rec=int(sys.argv[2]);W=Work(sys.maxsize,rec,sec);_,_,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());G=M.G;B=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);Q=read_query_bank(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);T=Counter();C=Counter();N=0;reason=None
try:
 for z in map(json.loads,open('prontoqa_train_inputs.jsonl')):
  s,q=(base64.b64decode(z[k],validate=True)for k in ('source','query'));S,_=blocks(G,s);m=Memory();roles=[];atoms=set();qv={Q.apply(i,(q,))for i in range(len(B.ops),len(Q.ops))};qv.discard(b'')
  for b in S:
   A=tuple(B.apply(i,(b,))for i in range(len(B.ops)))
   for i,w in enumerate(A):
    zz,X,vis=m.encode(w);assert m.decode(zz)==w;T['outputs']+=1;T['raw_output_bytes']+=len(w);T['baseline_bytes']+=len(literal(w)+STOP)if w else len(STOP);T['coded_bytes']+=len(zz);T['candidate_visits']+=vis
    for x in X:
     if x.kind:
      T['copy_segments']+=1;T['copied_bytes']+=x.end-x.start;T['cross_operation_refs']+=roles[x.context]!=i;atoms.add(w[x.start:x.end])
    W.charge(vis,records=sum(map(len,m.values))+len(atoms),kind='actual prior output span code')
   for i,w in enumerate(A):m.append(w);roles.append(i)
  C['query_values']+=len(qv);C['query_values_exact_shared_atom']+=sum(v in atoms for v in qv);C['query_values_containing_shared_atom']+=sum(any(a in v for a in atoms)for v in qv);C['distinct_shared_atoms']+=len(atoms);C['frames_with_shared_atoms']+=bool(atoms);N+=1
except (Refused,MemoryError,RecursionError)as e:reason=str(e)
out=dict(scope='actual input-only compositional source-output substring coding, no answer/TEST; not raw JML likelihood',frames=N,expected_frames=1000,complete=N==1000 and reason is None,reason=reason,geometry=dict(T),query_geometry=dict(C),paid_literal_saving_bytes=T['baseline_bytes']-T['coded_bytes']-4,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase222_composed_binding_geometry.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
