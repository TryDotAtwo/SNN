"""Canonical one-stream adapter; learner receives literal bytes only.
Never produces a separate label, field-span, path or query-index file."""
from pathlib import Path
import zipfile,hashlib,json,sys
def main(archive,world,out,cap):
 z=Path(archive);assert hashlib.md5(z.read_bytes()).hexdigest()=='6aeda25d56251328dcdca0b23b4abe0a'
 member=f'comp_r10_n100_ov/train/rule_{int(world)}/train.jsonl';raw=zipfile.ZipFile(z).read(member)
 X=bytearray();n=0;nextb=0
 for line in raw.splitlines():
  d=json.loads(line);q=d['query'];x=json.dumps([d['edges'],q],ensure_ascii=True,separators=(',',':')).encode()+b'\n'
  if len(X)+len(x)>int(cap):nextb=len(x);break
  X+=x;n+=1
 p=Path(out+'.raw');p.write_bytes(X)
 M=dict(scope='one complete raw stream, entire full query serialized; no separate answer labels/field metadata or TEST access',world=int(world),member=member,member_sha=hashlib.sha256(raw).hexdigest(),retained_records=n,raw_bytes=len(X),next_frame_bytes=nextb,raw_sha=hashlib.sha256(X).hexdigest())
 Path(out+'_meta.json').write_text(json.dumps(M,indent=2));print(M)
if __name__=='__main__':main(*sys.argv[1:])
