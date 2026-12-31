from raw_record_schema import relational_fit
from pathlib import Path
from time import perf_counter
import json,base64,hashlib,sys,resource
def main(inp,sha,out):
 t=perf_counter();p=Path(inp);raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==sha;I=[];Q=[]
 for s in raw.splitlines():
  r=json.loads(s);assert set(r)=={'id','source','query'};I.append(base64.b64decode(r['source'],validate=True));Q.append(base64.b64decode(r['query'],validate=True))
 N=sum(map(len,I))+sum(map(len,Q));assert N<=435294
 cap=47.803
 # Candidate prep forecast from actual earlier 7.66s /320299 raw-byte panel.
 forecast=lambda D:7.660*sum(map(len,D))/320299
 M,R=relational_fit(I,3,True,max(0,cap-(perf_counter()-t)),forecast(I))
 print(json.dumps({'source':R}),flush=True)
 if M is None:return
 Path(out+'_source.bin').write_bytes(M.pack())
 rem=129.031-(perf_counter()-t)
 if rem<=0:return
 V,S=relational_fit(Q,2,False,rem,forecast(Q));print(json.dumps({'query':S}),flush=True)
 if V is None:return
 Path(out+'_query.bin').write_bytes(V.pack());R=dict(scope='input-only selected parser, answer file never opened',source=R,query=S,total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
