"""Actual input-only query-rooted pair motif proposal geometry.
Every offered anonymous two-event shape comes from a real shared address,
and is reused over all compatible occurrences; no gold answer.
"""
import pickle,json,hashlib,sys,time,resource
from pathlib import Path
from collections import Counter
from phase244_latent_key_geometry import load
from context_key_graph import Schema
from recurrent_answer_trace import pattern_of
from recurrent_raw_context import materialize
from recurrent_answer_model import Model,Readout
from recurrent_answer_codec import wire
from persistent_graph_program import _pat_wire
from persistent_incidence_memory import Spec
from joint_latent_parse import Limits
from latent_rule_provenance import Arena
def run(sec,records):
 t=time.perf_counter();base,bank,G,*_=load();w,old,source,T=pickle.loads(Path('phase280_recurrent_event_tape.private.bin').read_bytes());assert old==hashlib.sha256(base).hexdigest()and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest();S=Schema.read(w,G,bank);L=Limits(sys.maxsize,records,sec);A=Arena(L);D={};spec=Spec.from_schema(S);ceiling=435
 try:
  for i,V in enumerate(T):
   B=tuple(frozenset((p.namespace,u)for p,u in zip(S.routes[e.route].ports,e.values))for e in V);seen=set()
   for j,e in enumerate(V):
    L.charge();p=pattern_of(S,V,(j,))
    if p not in D:A.add(3+len(_pat_wire(p,spec)));D[p]=[0,0]
    D[p][1]+=1;seen.add(p)
    if S.routes[e.route].field!=1:continue
    for k,f in enumerate(V[:j]):
     L.charge()
     if S.routes[f.route].field==0 and B[j]&B[k]:
      p=pattern_of(S,V,(k,j))
      if p not in D:A.add(3+len(_pat_wire(p,spec)));D[p]=[0,0]
      D[p][1]+=1;seen.add(p)
   for p in seen:D[p][0]+=1
  Q=[]
  for p,(f,n)in D.items():
   K=materialize(S,(p,),());M=Model(base,K,(Readout(0),));z=wire(M)
   if len(z)<=ceiling:Q.append((p,f,n,len(z)))
  Q=tuple(sorted(Q,key=lambda x:(-x[1],x[3],_pat_wire(x[0],spec))));Path('phase281_recurrent_patterns.private.bin').write_bytes(pickle.dumps((old,source,S.wire(),tuple(x[0]for x in Q)),protocol=5))
  return dict(scope='actual input-only query-source linked pair and route singleton motifs, complete offered source known positive structural shapes, physical bound from TRAIN old answer NLL850.133; no all-pattern exclusion/answer quality',frames=len(T),distinct_offered=len(D),physical_admitted=len(Q),patterns_by_edges=dict(Counter(len(p.edges)for p,*_ in Q)),max_support=max(x[1]for x in Q),min_cp_bytes=min(x[3]for x in Q),max_cp_bytes=max(x[3]for x in Q),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 finally:A.close()
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase281_recurrent_pair_motifs.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
