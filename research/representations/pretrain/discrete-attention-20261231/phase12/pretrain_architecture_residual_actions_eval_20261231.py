"""One post-freeze evaluation on two new raw slices after training the candidates and matching full wire."""
import hashlib,json,base64,time,resource,urllib.request
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
from pretrain_architecture_finite_actions_20261231 import fit,pack,evaluate
from pretrain_architecture_finite_actions_codec_20261231 import Model
def sh(s):return hashlib.sha256(s).hexdigest()
def fresh(name):
 if name=='Shakespeare':
    u='https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt'
    with urllib.request.urlopen(u,timeout=60) as r:s=r.read()
    assert sh(s)=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    return s[720896:786432]
 u='https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet'
 with urllib.request.urlopen(u,timeout=60) as r:s=r.read()
 seq=[x.encode() for x in pq.read_table(pa.BufferReader(s),columns=['text']).column(0).to_pylist()];mid=len(seq)//2
 sort=lambda ys:sorted({s for s in ys if s.strip()},key=lambda s:hashlib.sha256(s).digest())
 l=sort(seq[:mid]);r=sort(seq[mid:]);seen=set()
 def take(xs,n):
    z=[];N=0
    for w in xs:
        if w in seen:continue
        z.append(w);seen.add(w);N+=len(w)
        if N>=n:break
    return z
 for _ in range(3):take(l,33108);take(r,28974)
 train=take(l,65536)
 take(r,65536)
 return b''.join(take(r,65536))[:65536]

from pretrain_architecture_residual_actions_bench_20261231 import score
from pretrain_architecture_residual_actions_20261231 import report
from pretrain_architecture_residual_actions_codec_20261231 import Model as RA
def evaluate_frozen(name,j,oldcp):
 raw=fresh(name);rz={};cp={k:base64.b64decode(v) for k,v in j['cp'].items()}
 for k,b in cp.items(): assert sh(b)==j['shas'][k];rz[k]=score(raw,b)
 z=RA(cp['full'])
 if z.f:
    F=np.array(z.f.f);m=F.shape[1];E=np.zeros((m,256),int)
    for s,row in z.ee.items():
        for x,i in row.items():E[s,x]=i
    det=report(raw,cp['base'],F,E)
 else:det=None
 old=Model(base64.b64decode(oldcp));l=0
 for t,x in enumerate(raw):
    if t%4096==0:old.reset()
    l+=np.log(old.mass(x)/65536);old.observe(x)
 return dict(source=name,eval_sha=sh(raw),n=len(raw),scores=rz,independent_counters=det,previous_standalone_bpb=float(-l/(len(raw)*np.log(2))))
