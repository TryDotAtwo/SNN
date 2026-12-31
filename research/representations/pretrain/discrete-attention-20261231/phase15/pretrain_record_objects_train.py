"""Rebuild published 2022 training outputs; prospective 2023 not accessible here.
Use one optional output directory (clean) to serialize original wire and run manifest.
"""
import argparse,time,json,hashlib,resource
from pathlib import Path
from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_base import BG
from pretrain_record_objects_codec import pack
from pretrain_record_objects_fit import stats,fit
def run(output=None):
 t=time.monotonic();D,src=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878')
 sep,n=infer_sep(D);bg=BG.fit(D,sep);B=pack(bg);u=time.monotonic()
 S,st,_=stats(D,bg);v=time.monotonic();wa,a=fit(S,False);wb,b=fit(S,True);w=time.monotonic()
 dig=lambda x:hashlib.sha256(x).hexdigest()
 actual=[dig(q) for q in (B,wa,wb)]
 expected=['12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b','0ec196b3cfa0c461cb4e2072653a3498a052cbc77e61fde90eaaa14f2106df0e','4d86736e7224a45fc9d6a0a18c854e96aef7ac983ec745f9e8761905c6f51789']
 if actual!=expected:raise RuntimeError('reproduction differs: '+repr(actual))
 manifest=dict(archive_sha256=src['zip_sha'],panel_sha256=dig(b''.join(len(d).to_bytes(8,'big')+d for d in D)),raw_bytes=sum(map(len,D)),records=n,separator=sep,full_documents=len(D),stats=st,measured_wall_s=[u-t,v-u,w-v],combined_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sha256=actual,wire_bytes=list(map(len,(B,wa,wb))),control=a,keyed=b)
 if output is not None:
  out=Path(output);out.mkdir(exist_ok=True,parents=True)
  for name,value in zip(('record-base.ob1','record-control.ro1','record-keyed.ro1'),(B,wa,wb)):
   with (out/name).open('xb') as f:f.write(value)
  with (out/'record-fit.json').open('x') as f:json.dump(manifest,f,indent=2)
 return manifest
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output');print(json.dumps(run(p.parse_args().output),indent=2))
