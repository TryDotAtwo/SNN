"""FIT-only raw adapter. Access exactly story/query/target_text columns;
all graph/proof/gender/ID/task fields discarded. No learner import."""
import csv,hashlib,json
from pathlib import Path
from collections import Counter
CAP=435294
src=Path('clutrr_train_only.csv');seen=set();U=bytearray();N=0;duplicates=0;targets=Counter();queries=Counter();story_newlines=0
with src.open(newline='',encoding='utf-8-sig')as f:
 r=csv.DictReader(f);assert all(k in r.fieldnames for k in ('story','query','target_text'))
 for x in r:
  a=x['story'].encode();b=x['query'].encode();c=x['target_text'].encode();z=a+b'\n'+b+b'\n'+c+b'\n\n';h=hashlib.sha256(z).digest()
  if h in seen:duplicates+=1;continue
  if len(U)+len(z)>CAP:break
  seen.add(h);U+=z;N+=1;targets[c]+=1;queries[b[:1]]+=1;story_newlines+=a.count(b'\n')
p=Path('clutrr_phase68_fit.raw');p.write_bytes(U);J=dict(scope='FIT only external CSV story/query/target_text raw serialization, no side graph fields to learner',raw_bytes=len(U),raw_sha=hashlib.sha256(U).hexdigest(),source_csv_bytes=src.stat().st_size,source_csv_sha=hashlib.sha256(src.read_bytes()).hexdigest(),records=N,duplicates_skipped=duplicates,story_internal_newlines=story_newlines,fields=['story','query','target_text'],source_url='https://raw.githubusercontent.com/kliang5/CLUTRR_huggingface_dataset/main/gen_train23_test2to10/train.csv',license='official source CC-BY-NC4.0 research only',split='gen_train23_test2to10/train');Path('clutrr_phase68_fit_meta.json').write_text(json.dumps(J,indent=2));print(J)
