"""External portable numerical experts already frozen before this work. No raw copy in artifact."""
import urllib.request,hashlib,gzip,base64,json,time,resource
from pretrain_architecture_numeric_router_20261231 import features,fit,eval_head,replay,wire
def source():
 u='https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt'
 with urllib.request.urlopen(u,timeout=60) as z:s=z.read()
 assert hashlib.sha256(s).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
 return s
def material(rows):
 d={r['name']:gzip.decompress(base64.b64decode(r['blob'])) for r in rows if r['name'] in ('tree-cap.bin','gru.bin')}
 for r in rows:
    if r['name'] in d:assert hashlib.sha256(d[r['name']]).hexdigest()==r['sha256']
 return d['gru.bin'],d['tree-cap.bin']
def train(rows):
 raw=source()[262144:327680];g,s=material(rows);tt=time.perf_counter();H,a,b=features(raw,g,s);fsecs=time.perf_counter()-tt;h,t=fit(H,a,b)
 check=max(abs(v['raw_gain']-eval_head(H,a,b,v['head'])) for v in h.values())
 return dict(sha=hashlib.sha256(raw).hexdigest(),GRUsha=hashlib.sha256(g).hexdigest(),SBTsha=hashlib.sha256(s).hexdigest(),bytes=len(raw),base_bpb=-float(a.mean())/0.6931471805599453,btree_bpb=-float(b.mean())/0.6931471805599453,density_aggregation_maxdiff=check,heads=h,seconds_extract=fsecs,seconds_fit=t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def test(rows,training):
 raw=source()[458752:524288];g,s=material(rows);H,a,b=features(raw,g,s);out={}
 for k,v in training['heads'].items():out[k]=eval_head(H,a,b,v['head'],True)
 best=training['heads']['all/mixed']['head']
 return dict(sha=hashlib.sha256(raw).hexdigest(),bytes=len(raw),base_bpb=-float(a.mean())/0.6931471805599453,btree_bpb=-float(b.mean())/0.6931471805599453,results=out,sequential_check_error=abs(out['all/mixed']['gain']-replay(H,a,b,best)))
