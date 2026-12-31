import sys,types,math,json,time,resource,base64,numpy as np,hashlib
from pretrain_record_objects_writestr_pair import paired
from pretrain_record_objects_writestr_fit import WriteSolver
from pretrain_record_objects_writestr_index import verify
from pretrain_record_objects_onebit import loadwire
from pretrain_record_objects_writestr_observe import observations
from pretrain_record_objects_base import BG
from pretrain_record_objects_source import get,infer_sep
D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);P,x,alt,y,f,d,v,p,e,R,H=observations(D,bg,base64.b64decode('Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q=='));legal=[i for i in range(257) if i not in bg.S]
t=time.monotonic();S=WriteSolver(R);mid=time.monotonic();ans=paired(S,P,x,y,f,loadwire(bytes.fromhex('4642310106223137386f77')),legal);ans.update(index_seconds=mid-t,paired_seconds=time.monotonic()-mid,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,random_brute_checked_sam_classes=verify());print(json.dumps(ans))