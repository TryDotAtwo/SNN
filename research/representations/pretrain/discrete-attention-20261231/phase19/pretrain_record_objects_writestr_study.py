import json,time,resource,base64,math,hashlib,numpy as np
from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_base import BG
from pretrain_record_objects_onebit import Trainer,wire,loadwire
from pretrain_record_objects_writestr_observe import observations
from pretrain_record_objects_writestr_fit import WriteSolver,gains,unpack
def run():
 t=time.monotonic();D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);head=base64.b64decode('Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q==')
 P,x,alt,y,f,d,values,previous,versions,wraw,walt=observations(D,bg,head);legal=[i for i in range(257) if i not in bg.S];profile=time.monotonic()-t;res={}
 # A and R are both fitted using only current FIT labels. Structural raw corpus indexed once per arm.
 for tag,source,raw in [('address',x,wraw),('no_key',alt,walt),('value_only',x,values)]:
  start=time.monotonic();T=Trainer(P,source,y,f,d,legal);s=WriteSolver(raw);cases=[]
  for drop in [None]+list(range(len(D))):
   train=d!=drop if drop is not None else np.ones(len(d),dtype=bool)
   A,r=T.solve(drop)
   B=gains(P,source,y,f,A,np.zeros(len(x),dtype=bool));F=gains(P,source,y,f,A,np.ones(len(x),dtype=bool))
   z,p=s.solve(B,F,train);q=np.where(p,F,B);wirehex=z.pop('wire').hex()
   tot=math.fsum(q[train]);btrain=math.fsum(B[train]);assert abs(tot-btrain-z['raw'])<1e-7
   cases.append(dict(drop=drop,raw_gain_on_fit=tot,base_gain_on_fit=btrain,held_delta=math.fsum((q-B)[~train]),held_gain=math.fsum(q[~train]),wire_len=len(wirehex)//2,fb1_bytes=r['wire_bytes'],ops=z['guard_count'],net=z['net'],explicit_comparisons=z['checked'],**({'wire_hex':wirehex,'fb1_hex':wire(A,legal).hex()} if drop is None else {})))
  h=cases[1:];res[tag]=dict(unique_write_strings=len(s.I.words),indexed_bytes=s.I.raw_length,states=s.I.nodes,admissible_sam_classes=len(s.I.legal),fit=cases[0],loo_gain=sum(i['held_gain'] for i in h),loo_delta=sum(i['held_delta'] for i in h),loo_positive=sum(i['held_delta']>0 for i in h),loo_bytes=[min(i['wire_len'] for i in h),max(i['wire_len'] for i in h)],loo_each=h,wall=time.monotonic()-start)
 return dict(source='Retrosheet 2022 TRAIN only; upstream fixed',bytes=sum(map(len,D)),active_reads=len(x),upstream_prep=profile,arms=res,total=time.monotonic()-t,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run()))