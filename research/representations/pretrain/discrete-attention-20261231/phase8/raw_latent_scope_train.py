import raw_latent_scope as sc, raw_latent_scope_protocol as gg
import json,time,base64,hashlib,sys,pathlib
from record_fold import bgtrain
from record_fold_deploy import pack
ds=[e.raw for g in gg.groups('train',3,2,65400) for e in g];t=time.perf_counter();bg=bgtrain(ds);programs=[bytes.fromhex(w) for k,w in json.loads(pathlib.Path(sys.argv[1]).read_text())["components"]]
print('training',len(ds),sum(map(len,ds)),flush=True)
r=sc.fit(ds,bg,programs);winner=max(r,key=lambda q:r[q]['train_gain']);bo=max((q for q in r if q.startswith('global/')),key=lambda q:r[q]['train_gain']);si=max((q for q in r if q.startswith('iid/')),key=lambda q:r[q]['train_gain'])
def encode(k):
 g,t=k.split('/');extra=b''.join(bytes([len(p)])+p for p in programs)
 w=b'RS1'+bytes([['global','iid','operand','accumulator'].index(g),int(t)])+extra
 return len(w).to_bytes(2,'big')+w+pack(bg,b'')
cps={k:base64.b64encode(encode(k)).decode() for k in [winner,bo,si]};out=dict(n_docs=len(ds),n_bytes=sum(map(len,ds)),train_sha=hashlib.sha256(b''.join(ds)).hexdigest(),results=r,winner=winner,strong_global=bo,strong_iid=si,fitted_native=[p.hex() for p in programs],checkpoint_bytes=len(encode(winner)),sha=hashlib.sha256(encode(winner)).hexdigest(),cps=cps,wall=time.perf_counter()-t)
print("RESULT",json.dumps(out),flush=True)
