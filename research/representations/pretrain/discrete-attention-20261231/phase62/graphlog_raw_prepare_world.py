"""Official new-world adapter: canonical raw input bytes ONLY, separate
opaque answer transport. Never expose query[2], paths/depth/rules to input.
No TEST access without separate frozen evaluator authorization."""
from pathlib import Path
import zipfile,json,hashlib,base64,sys
def main(zip_path,out,world):
 world=int(world)
 z=Path(zip_path);assert hashlib.md5(z.read_bytes()).hexdigest()=='6aeda25d56251328dcdca0b23b4abe0a'
 member=f'comp_r10_n100_ov/train/rule_{world}/train.jsonl';Z=zipfile.ZipFile(z);raw=Z.read(member);R=[];A=[];N=0;nextb=0
 b=lambda x:base64.b64encode(x).decode()
 for j,line in enumerate(raw.splitlines()):
  d=json.loads(line);q=d['query'];assert len(q)==3
  x=json.dumps(d['edges'],ensure_ascii=True,separators=(',',':')).encode();y=json.dumps(q[:2],ensure_ascii=True,separators=(',',':')).encode()
  if N+len(x)+len(y)>435294:nextb=len(x)+len(y);break
  N+=len(x)+len(y);R.append(dict(id=str(j),source=b(x),query=b(y)))
  A.append(dict(id=str(j),answer=b(json.dumps(q[2],ensure_ascii=True,separators=(',',':')).encode())))
 I=Path(out+'_inputs.jsonl');B=Path(out+'_answers.jsonl');I.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in R));B.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n'for r in A))
 M=dict(scope=f'new official rule{world} TRAIN prefix only; no TEST/open other members, separate answer file',member=member,member_sha=hashlib.sha256(raw).hexdigest(),retained=len(R),raw_bytes=N,next_frame_bytes=nextb,input_sha=hashlib.sha256(I.read_bytes()).hexdigest(),answer_sha=hashlib.sha256(B.read_bytes()).hexdigest())
 Path(out+'_meta.json').write_text(json.dumps(M,indent=2));print(M)
if __name__=='__main__':main(*sys.argv[1:])
