"""Source-only access from documented Keras S3 mirror.
The heldout archive members are never opened by this program.
"""
from pathlib import Path
import hashlib,json,re,time,tarfile,io
import httpx
from babi_raw_source import stories,interleave,manifest
URL='https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz'
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 t=time.monotonic()
 with httpx.Client(follow_redirects=True,timeout=60.)as c:r=c.get(URL);r.raise_for_status();data=r.content
 Path('phase122_babi_archive_evaluator_only.tar.gz').write_bytes(data)
 T=tarfile.open(fileobj=io.BytesIO(data),mode='r:gz');train={};test={}
 for f in T.getmembers():
  if not f.isfile():continue
  z=re.search(r'(?:^|/)en/qa(\d+)_([^/]+)_(train|test)\.txt$',f.name)
  if z:
   k=int(z[1]);D=train if z[3]=='train' else test;assert k not in D;D[k]=f
 assert set(train)==set(test)==set(range(1,21)),(list(train),list(test))
 streams={};member_hashes={};source_bytes=0
 for k,f in train.items():
  b=T.extractfile(f).read();source_bytes+=len(b);member_hashes[k]={'sha':sha(b),'original_bytes':len(b)};streams[k]=stories(b.splitlines(),k)
 raw=bytearray();offsets=[0];rows={k:{'stories':0,'questions':0,'bytes':0}for k in train};h=0
 for S in interleave(streams):
  z=S.raw;raw.extend(z);offsets.append(len(raw));q=rows[S.task];q['stories']+=1;q['questions']+=len(S.frames);q['bytes']+=len(z)
  h=max(h,max((len(F.answer)for F in S.frames),default=0))
 assert all(q['questions']==1000 for q in rows.values()),{k:q['questions']for k,q in rows.items()}
 raw=bytes(raw);Path('phase122_babi_train.raw').write_bytes(raw)
 m={'scope':'documented Keras mirror, official-format all20 English1k TRAIN only, continuous original story docs interleaved, no task/support IDs in learner, archive test members unopened','url':URL,'archive_sha':sha(data),'archive_bytes':len(data),'source_original_bytes':source_bytes,'bytes':len(raw),'docs':len(offsets)-1,'offsets':offsets,'sha':sha(raw),'source_questions':sum(q['questions']for q in rows.values()),'source_answer_horizon':h,'tasks_evaluator_only':rows,'train_member_hashes':member_hashes,'test_member_names_checked':len(test),'protocol_sha':sha(Path('phase122_babi_protocol.md').read_bytes()),'seconds':time.monotonic()-t}
 Path('phase122_babi_train_meta.json').write_text(json.dumps(m,separators=(',',':')))
 print({k:v for k,v in m.items()if k not in ['offsets','tasks_evaluator_only','train_member_hashes']},flush=True)
if __name__=='__main__':main()
