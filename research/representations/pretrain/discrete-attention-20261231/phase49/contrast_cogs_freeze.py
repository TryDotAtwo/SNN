"""Frozen TRAIN fit; no heldout is read by this program."""
from contrast_retrieval_model import *
import json,resource,pathlib,hashlib,time
P=[]
with open('cogs_official_train.tsv',encoding='utf-8')as f:
 for l in f:
  x,y,*_=l.rstrip('\n').split('\t');P.append((tuple(x.split()),tuple(y.split())))
assert len(P)==24155
t=time.perf_counter();M,R=learn(P);W=wire(M);L=wire(M,False);Z=zlib.compress(W,9);Z0=zlib.compress(L,9)
# Portable decode verifies paid representation and retains all TRAIN pairs.
N=read(W);assert W==wire(N)and N[0]==M[0]and N[1]==M[1]
pathlib.Path('contrast_retrieval_cogs_frozen.bin').write_bytes(Z)
out=dict(train=R,checkpoint_bytes=len(W),checkpoint_zlib_bytes=len(Z),lookup_only_bytes=len(L),lookup_only_zlib_bytes=len(Z0),sha256=hashlib.sha256(Z).hexdigest(),method_sha256=hashlib.sha256(pathlib.Path('contrast_retrieval_model.py').read_bytes()).hexdigest(),rewrite_sha256=hashlib.sha256(pathlib.Path('all_use_rewrite_learner.py').read_bytes()).hexdigest(),training_after_read_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,train_source_sha='220b3804b562c0156ee986eff1bdd15c27e52142549362a64f57baf86e304c78',domain='TRAIN only')
print(json.dumps(out,indent=2))
