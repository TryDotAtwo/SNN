"""Primary same continuous raw segment evaluation for existing int8 QGR1 baseline."""
import sys,time,math,json,hashlib,resource
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tmp/asta_qrnn.JAGO9tWB')
from gru import unpack,vec
if __name__=='__main__':
 raw=Path(sys.argv[1]).read_bytes();cp=Path(sys.argv[2]).read_bytes();a,h,p=unpack(cp);K=len(a)+int(len(a)<256);m=np.full(256,len(a),np.int32);m[np.asarray(a)]=np.arange(len(a));y=m[np.frombuffer(raw,dtype=np.uint8)];state=np.zeros((1,h),np.float32);x=K;loss=0.;st=time.perf_counter();unknown=0
 for v in y:
    state,_,_,_,ll,_=vec(p,state,np.array([x],np.int32));loss-=float(ll[0,v]);unknown+=int(v==len(a));x=int(v)
 if len(a)<256:loss+=unknown*math.log(256-len(a))
 print(json.dumps(dict(bits=loss/math.log(2),bpb=loss/math.log(2)/len(raw),wire=len(cp),bytes=len(raw),hidden=h,seconds=time.perf_counter()-st,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='continuous one initial zero state; trained DOC256 as declared')))
