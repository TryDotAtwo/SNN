"""Single frozen official COGS test+gen evaluation, aggregate only."""
import pathlib,hashlib,zlib,json,time,resource
from contrast_retrieval_model import read,evaluate
from collections import Counter
PINS={'test':('0a954e9bde5089a186241f5cbf627bb7b2faef7b',521111),'gen':('a54a3c9b5f46464daf9b10fc6df7133796f1f293',5532102)}
F=json.loads(pathlib.Path('contrast_cogs_freeze.json').read_text())
b=pathlib.Path('contrast_retrieval_cogs_frozen.bin').read_bytes();assert hashlib.sha256(b).hexdigest()==F['sha256']
assert hashlib.sha256(pathlib.Path('contrast_retrieval_model.py').read_bytes()).hexdigest()==F['method_sha256']
assert hashlib.sha256(pathlib.Path('all_use_rewrite_learner.py').read_bytes()).hexdigest()==F['rewrite_sha256']
t=time.perf_counter();M=read(zlib.decompress(b));load=time.perf_counter()-t
R={}
for name,(sha,size)in PINS.items():
 data=pathlib.Path('cogs_official_'+name+'.tsv').read_bytes()
 assert len(data)==size and hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==sha
 L=[]
 for l in data.decode('utf-8').splitlines():
  x,y,*_=l.split('\t');L.append((tuple(x.split()),tuple(y.split())))
 r=evaluate(M,L);r.update(raw_rows=len(L),unique_inputs=len(set(x for x,y in L)),train_overlap_exact=sum(x in M[0]and M[0][x]==y for x,y in L),git_blob=sha,sha256=hashlib.sha256(data).hexdigest(),raw_bytes=len(data));R[name]=r
print(json.dumps(dict(splits=R,checkpoint_sha=F['sha256'],load_seconds=load,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
