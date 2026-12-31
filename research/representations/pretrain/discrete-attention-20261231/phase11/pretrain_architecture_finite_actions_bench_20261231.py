import hashlib,json,base64,time,resource,urllib.request
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
from pretrain_architecture_finite_actions_20261231 import fit,pack,evaluate
from pretrain_architecture_finite_actions_codec_20261231 import Model
def sh(s):return hashlib.sha256(s).hexdigest()
def corpus(name,phase):
 if name=='Shakespeare':
    u='https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt'
    with urllib.request.urlopen(u,timeout=60) as r:s=r.read()
    assert sh(s)=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    return s[:65536] if phase=='train' else s[589824:655360]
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
 return (b''.join(train) if phase=='train' else b''.join(take(r,65536)))[:65536]
def training(name):
 raw=corpus(name,'train');F,E,G,H,z=fit(raw);b=pack(F,E);q=pack(G,H)
 return dict(source=name,train_sha=sh(raw),train=z,cp_sha=sh(b),seed_sha=sh(q),cp=base64.b64encode(b).decode(),seed=base64.b64encode(q).decode(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def arrays(b):
 z=Model(base64.b64decode(b));return np.array(z.f,int),np.array(z.e,dtype=np.uint8)
