"""Streaming public official dataset prefix with complete document boundaries."""
from pathlib import Path
import hashlib,json,time,sys
import httpx
REV='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64';D=b'<|endoftext|>'
def fetch(split,limit):
 assert split in ('train','valid')and limit>0
 url=f'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}/TinyStories-{split}.txt'
 t=time.monotonic();out=bytearray();off=[0];buf=bytearray();retrieved=0;stopped=False
 with httpx.Client(follow_redirects=True,timeout=60.) as c:
  with c.stream('GET',url)as r:
   r.raise_for_status()
   for chunk in r.iter_bytes():
    retrieved+=len(chunk);buf.extend(chunk)
    while True:
     p=buf.find(D)
     if p<0:break
     x=bytes(buf[:p]);del buf[:p+len(D)]
     if not x.strip():continue
     if len(out)+len(x)>limit:stopped=True;break
     out.extend(x);off.append(len(out))
    if stopped:break
 assert stopped and len(off)>1
 raw=Path(f'phase117_tinystories_{split}.raw');raw.write_bytes(out)
 m={'scope':'official split deterministic first complete stories, delimiter removed, original body bytes retained, histories reset','dataset':'roneneldan/TinyStories','revision':REV,'url':url,'split':split,'limit':limit,'bytes':len(out),'docs':len(off)-1,'sha':hashlib.sha256(out).hexdigest(),'offsets':off,'retrieved_prefix_bytes':retrieved,'seconds':time.monotonic()-t}
 Path(f'phase117_tinystories_{split}_meta.json').write_text(json.dumps(m,separators=(',',':')));print({k:v for k,v in m.items()if k!='offsets'},flush=True)
if __name__=='__main__':fetch(sys.argv[1],int(sys.argv[2]))
