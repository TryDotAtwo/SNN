"""Materialize only already-authorized official WTQ 1.0.2 TRAIN and its referenced raw TSV tables."""
from urllib.request import Request,urlopen
from urllib.parse import urlparse
from zipfile import ZipFile
from io import BytesIO
from pathlib import Path,PurePosixPath
from hashlib import sha256
from collections import Counter
import json,time,sys
URL='https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/WikiTableQuestions-1.0.2-compact.zip'
SHA='7c9ca7cc1ccd75fe4be0255b44be63f7b566761005f4ee6ce67e51c129d8b085'
TRAIN='38ed908ab897d1df37852d2c96a2c6c9e0a0c4fa9306cbef912965ef7670b9d0'
LICENSE='https://raw.githubusercontent.com/ppasupat/WikiTableQuestions/master/LICENSE'
LSHA='7abe19ec9bb73b36141b999b861d24ad855e808bafe0f81e84cce28556f6c297'
def sha(b):return sha256(b).hexdigest()
def read_train(root):
 """Returns tuples (id,utterance,table_path,targetValue) and table byte dict.
 The ID and path are external provenance, NEVER model features.
 Raw escaped TSV fields are preserved; list output split only evaluator-side.
 """
 root=Path(root);m=json.loads((root/'manifest.json').read_text())
 raw=(root/'training.tsv').read_bytes();assert sha(raw)==TRAIN
 rows=[];T={}
 for line in raw.splitlines()[1:]:
  i,q,k,y=line.split(b'\t');p=str(PurePosixPath(k.decode()).with_suffix('.tsv'))
  rows.append((i,q,p,y))
  if p not in T:T[p]=(root/p).read_bytes()
 assert len(rows)==14152 and len(T)==1679
 assert all(sha(T[z['path']])==z['sha'] for z in m['tables'])
 return rows,T,m
def main(root):
 t=time.perf_counter();root=Path(root);assert not root.exists()
 req=Request(URL,headers={'User-Agent':'Research corpus reproducibility (authorized TRAIN-only materialization)'})
 with urlopen(req,timeout=90)as r:raw=r.read();host=urlparse(r.geturl()).hostname
 assert host in ('github.com','release-assets.githubusercontent.com','objects.githubusercontent.com','github-releases.githubusercontent.com')and sha(raw)==SHA
 z=ZipFile(BytesIO(raw));I={x.filename:x for x in z.infolist() if not x.is_dir()}
 member='WikiTableQuestions/data/training.tsv';d=z.read(I[member]);assert sha(d)==TRAIN
 root.mkdir()
 (root/'training.tsv').write_bytes(d)
 counts=Counter()
 for row in d.splitlines()[1:]:
  i,q,p,y=row.split(b'\t');rel=PurePosixPath(p.decode());assert not rel.is_absolute() and '..'not in rel.parts and rel.parts[0]=='csv' and rel.suffix=='.csv'
  counts[str(rel.with_suffix('.tsv'))]+=1
 rows=[]
 for p,n in sorted(counts.items()):
  b=z.read(I['WikiTableQuestions/'+p]);f=root/p;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
  h=sha(b);rows.append(dict(path=p,sha=h,bytes=len(b),queries=n,content_group=h))
 assert len(rows)==1679 and sum(x['queries']for x in rows)==14152 and len({x['content_group']for x in rows})==1677
 with urlopen(Request(LICENSE,headers={'User-Agent':'Research license metadata'}),timeout=30)as r:lic=r.read();assert urlparse(r.geturl()).hostname=='raw.githubusercontent.com'
 assert sha(lic)==LSHA;(root/'LICENSE_CC_BY_SA_4_0').write_bytes(lic)
 h='WikiTableQuestions/data/pristine-unseen-tables.tsv'
 m=dict(source=URL,archive_sha=SHA,train_source_member=member,train_sha=TRAIN,license_source=LICENSE,license_sha=LSHA,
   heldout_metadata_only=dict(member=h,bytes=I[h].file_size,crc32=format(I[h].CRC,'08x')),tables=rows,
   official_split='table-ID disjoint publisher claim; actual heldout overlap verification deferred',train_queries=14152,
   train_tables=1679,unique_train_byte_contents=1677,seconds=time.perf_counter()-t)
 (root/'manifest.json').write_text(json.dumps(m,indent=2))
 print(json.dumps(dict(path=str(root),train_sha=TRAIN,queries=14152,tables=1679,unique_contents=1677,table_bytes=sum(x['bytes']for x in rows),seconds=m['seconds'])),flush=True)
if __name__=='__main__':main(sys.argv[1])
