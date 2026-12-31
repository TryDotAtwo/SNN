"""Use a new disjoint whole-document split of already authorized prior FIT.
No previously evaluated conditional document is scored. Source model wire frozen.
"""
import sys,hashlib,json,time,struct
from pathlib import Path
import numpy as np
from joint_invocation import data

def docs():
 D,_=data();D.sort(key=lambda d:hashlib.sha256(b'cgmnative-v1'+d).digest());assert len(D)==2555
 # Previous JCG allocation exactly 513 FIT + 126 diagnostic whole docs.
 D=D[513+126:];A=[];i=0
 for cap in (262144,65536):
  n=0;B=[]
  while i<len(D) and n+len(D[i])<=cap:B.append(D[i]);n+=len(D[i]);i+=1
  A.append(B)
 return A

def docsha(D):
 h=hashlib.sha256()
 for d in D:h.update(struct.pack('<Q',len(d)));h.update(d)
 return h.hexdigest()
def prepare(D,cp,path):
 import shared_decode as C
 R,G=C.parse(cp);M,z=C.compile_ac(R,G);N=sum(map(len,D))*8;out=np.empty((N,4),np.uint8);i=0
 for d in D:
  state=M['root'];p=0
  for j,y in enumerate(d):
   q=M['bos'] if not j else M['oq'][M['out'][state]]
   for k,(ix,b)in enumerate(C.PATH[y]):
    a=int(q[ix]);out[i]=(k*2+p,b,a if b else 256-a,not j and not k);p=b;i+=1
   state=int(M['go'][state,y])
 assert i==N and min(out[:,2])>0;out.tofile(path)
 return dict(docs=len(D),bytes=N//8,docsha=docsha(D),file_sha=hashlib.sha256(out.tobytes()).hexdigest(),base_sha=hashlib.sha256(cp).hexdigest(),base_wire=len(cp))
if __name__=='__main__':
 tmp=Path(sys.argv[1]);sys.path.insert(0,str(tmp));D,V=docs();t=time.perf_counter();a=prepare(D,(tmp/'joint.current').read_bytes(),'coupled_bank_fit.bin');print(a,flush=True);open('coupled_bank_data_freeze.json','w').write(json.dumps(dict(fit=a,conditional_docs=len(V),conditional_bytes=sum(map(len,V)),conditional_docsha=docsha(V),seconds=time.perf_counter()-t,scope='new documents disjoint from previous backbone fit AND diagnostic, no raw conditional scoring yet'),indent=2))
