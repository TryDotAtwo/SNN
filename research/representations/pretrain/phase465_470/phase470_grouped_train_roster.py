"""Prospective grouped raw TRAIN roster, exact same context identity.
Only official TRAIN file already owner supplied, first raw references,
no answer_start or other annotated offsets. No model evaluation here.
Do not call this independent DEV. Keep private group content separate.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from collections import defaultdict
import json,pickle,hashlib,time
def main():
 t=time.monotonic();I=fields();C={x[0]:(i,x[1],x[2])for i,x in enumerate(I)};assert len(C)==len(I)
 P=defaultdict(dict)
 raw=Path('squad_train_v1_1.private.json').read_bytes()
 for a in json.loads(raw)['data']:
  for p in a['paragraphs']:
   c=p['context'].encode('utf-8')
   if c not in C:continue
   for qa in p['qas']:
    if qa['answers']:
     q=qa['question'].encode('utf-8');y=qa['answers'][0]['text'].encode('utf-8')
     P[c].setdefault((q,y),None)
 groups=[];n=alt=pc=cross=0
 for c,(i,q,y) in sorted(C.items(),key=lambda x:x[1][0]):
  assert (q,y)in P[c]
  # Preserve official encountered order, dedup exact raw context and pair.
  Q=tuple(P[c]);A=tuple((v,w)for v,w in Q if v!=q and w!=y)
  groups.append((c,q,y,Q,A));n+=len(Q);alt+=len(A);pc+=bool(A)
  cross+=sum(v0!=v1 and w0!=w1 for j,(v0,w0)in enumerate(Q)for v1,w1 in Q[j+1:])
 Z=pickle.dumps(groups);Path('phase470_grouped_train_roster.private.bin').write_bytes(Z)
 R=dict(scope='same official TRAIN raw context roster, original 1000 contexts; complete raw-distinct question/first-reference pairs and all eligible original-vs-alternate distinct Q/A; private contents never published. No model scoring or independent claim.',original_contexts=len(groups),distinct_raw_qa=n,contexts_with_distinct_alternate=pc,additional_different_q_a=alt,all_within_context_distinct_q_a_pairs=cross,originals_matched_all=True,source_sha256=hashlib.sha256(raw).hexdigest(),seconds=time.monotonic()-t)
 Path('phase470_grouped_train_roster.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
