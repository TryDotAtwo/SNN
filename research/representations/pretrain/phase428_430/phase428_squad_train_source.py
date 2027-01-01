"""Public SQuAD v1.1 official TRAIN only. One raw QA frame per distinct
paragraph; actual article-order round-robin then paragraph order and
first ordinary raw answer text. No spans, labels, proof, dev/test,
or target-conditioned admission. Fixed 1000 raw frames matches earlier
source cohort for a natural-language pilot, not official benchmark.
"""
from pathlib import Path
from collections import deque
import json,base64,hashlib
def main():
 p=Path('squad_train_v1_1.private.json');z=p.read_bytes();sha=hashlib.sha256(z).hexdigest();assert sha=='3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'
 X=json.loads(z);assert X['version']=='1.1';articles=deque((i,iter(a['paragraphs']))for i,a in enumerate(X['data']));seen=set();rows=[];A=set();n=0;dup=0;raw=[0,0,0]
 while articles and len(rows)<1000:
  i,P=articles.popleft()
  try:p=next(P)
  except StopIteration:continue
  articles.append((i,P));n+=1;c=p['context'].encode()
  if c in seen:dup+=1;continue
  seen.add(c);q=p['qas'][0];w=(c,q['question'].encode(),q['answers'][0]['text'].encode());A.add(i)
  rows.append(dict(fields=[base64.b64encode(x).decode()for x in w]))
  for k,x in enumerate(w):raw[k]+=len(x)
 assert len(rows)==1000
 data=''.join(json.dumps(x)+'\n'for x in rows).encode();Path('phase428_natural_train.private.jsonl').write_bytes(data);R=dict(scope='official SQuAD v1.1 TRAIN raw reading-comprehension pilot, one distinct paragraph/frame, round-robin articles, first actual raw question/answer, no answer_start or dev/test, no target based admission',source_url='https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json',source_sha256=sha,source_bytes=len(z),original_articles=len(X['data']),participating_articles=len(A),candidate_paragraphs=n,duplicate_contexts_skipped=dup,frames=len(rows),raw_by_field=raw,raw_bytes=sum(raw),input_sha256=hashlib.sha256(data).hexdigest());Path('phase428_squad_train_source.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
