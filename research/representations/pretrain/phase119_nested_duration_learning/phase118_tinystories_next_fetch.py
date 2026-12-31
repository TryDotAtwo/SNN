"""Prospective disjoint complete stories after previously retrieved bytes.
Frozen manifest is verified before accessing any new validation content."""
from pathlib import Path
import hashlib,json,time
import httpx
from phase96_tinystories_fetch import REV,D
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fetch(manifest='phase118_validation_freeze.json'):
 m=json.load(open(manifest));assert m['revision']==REV
 for name,h in m['files'].items():assert sha(name)==h,name
 skip=m['skip_retrieved_prefix_bytes'];limit=m['limit'];assert skip>=0 and limit>0
 url=f'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}/TinyStories-valid.txt'
 t=time.monotonic();out=bytearray();off=[0];buf=bytearray();retrieved=0;buf_abs=0;start=None;stopped=False
 with httpx.Client(follow_redirects=True,timeout=60.) as c:
  with c.stream('GET',url) as r:
   r.raise_for_status()
   for chunk in r.iter_bytes():
    retrieved+=len(chunk);buf.extend(chunk)
    while True:
     p=buf.find(D)
     if p<0:break
     body=bytes(buf[:p]);end=buf_abs+p+len(D);del buf[:p+len(D)]
     if start is None:
      if buf_abs+p>=skip:start=end
     elif body.strip():
      if len(out)+len(body)>limit:stopped=True;break
      out.extend(body);off.append(len(out))
     buf_abs=end
    if stopped:break
 assert stopped and start is not None and start>skip and len(off)>1
 Path('phase118_tinystories_valid.raw').write_bytes(out)
 d={'scope':'first complete stories after first delimiter wholly at/after every previously retrieved byte; source frozen before access; original body bytes, independent histories','revision':REV,'url':url,'skip':skip,'start':start,'limit':limit,'bytes':len(out),'docs':len(off)-1,'offsets':off,'sha':hashlib.sha256(out).hexdigest(),'retrieved_prefix_bytes':retrieved,'freeze_sha':sha(manifest),'seconds':time.monotonic()-t}
 Path('phase118_tinystories_valid_meta.json').write_text(json.dumps(d,separators=(',',':')));print({k:v for k,v in d.items() if k!='offsets'})
if __name__=='__main__':fetch()
