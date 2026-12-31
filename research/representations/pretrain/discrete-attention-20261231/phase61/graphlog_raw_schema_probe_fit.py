from raw_record_schema import relational_fit_probe
from pathlib import Path
from time import perf_counter
import json,base64,hashlib,sys,resource
def main(inp,sha,out):
 t=perf_counter();raw=Path(inp).read_bytes();assert hashlib.sha256(raw).hexdigest()==sha;I=[];Q=[]
 for s in raw.splitlines():
  r=json.loads(s);assert set(r)=={'id','source','query'};I.append(base64.b64decode(r['source'],validate=True));Q.append(base64.b64decode(r['query'],validate=True))
 assert sum(map(len,I))+sum(map(len,Q))<=435294
 M,R=relational_fit_probe(I,3,True,47.803);print(json.dumps({'source':R}),flush=True)
 if M is None:return
 Path(out+'_source.bin').write_bytes(M.pack())
 V,S=relational_fit_probe(Q,2,False,max(0,129.031-(perf_counter()-t)));print(json.dumps({'query':S}),flush=True)
 if V is None:return
 Path(out+'_query.bin').write_bytes(V.pack());R=dict(scope='actual input-only source probe schema, original unresolved attempt not repeated',source=R,query=S,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
