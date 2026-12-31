from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_base import BG
from pretrain_record_objects_codec import pack
from pretrain_record_objects_onebit import observations,loadwire
from pretrain_record_objects_onebit_deploy import Model
import base64,hashlib,json,math,time,resource,numpy as np
def run():
 D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);bb=pack(bg);assert hashlib.sha256(bb).hexdigest()=='12a7872f09d88ab9637b0a79f22729b85e2f1dbdecdc6ae3480afd6fc8128d1b'
 head=base64.b64decode('Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q==')
 out=[];t=time.monotonic()
 for i,raw in enumerate((D[0],D[1][:-9])):
  P,x,alt,y,f,d=observations([raw],bg,head)
  zero=Model(bb,head,b'');res={'bytes':len(raw),'active':len(f),'arms':{}}
  a0=zero.logp(raw)
  for name,z,v,control in [('address','4642310106223137386f77',x,False),('no_key','46423101022231',alt,True)]:
   w=bytes.fromhex(z);A=loadwire(w);mass=P[:,A].sum(axis=1);den=np.where(A[y],mass,1.-mass);expected=math.fsum(np.log1p(f*((A[v]==A[y])/den-1.)))
   m=Model(bb,head,w,control);logs=[];err=0.
   for b in raw:
    vec=m.probabilities();err=max(err,abs(math.fsum(vec)-1.));logs.append(m.observe(b))
   g=math.fsum(logs)-a0;addr=len(m.mem.addr);k=len(m.mem.bits);assert abs(g-expected)<1e-8 and err<1e-10 and k==(addr+7)//8
   res['arms'][name]=dict(loggain=g,sufficient_stat_gain=expected,largest_normalization_error=err,address_count=addr,payload_bytes=k)
  out.append(res)
 return dict(results=out,seconds=time.monotonic()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__': print(json.dumps(run()))
