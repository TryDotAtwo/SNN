"""Rebuild learned self-synchronizing object program on IANA TRAIN only. As released, only the direct heldout evaluator opens southamerica."""
import time,resource,json,math
from tz_src import fetch,TRAIN
from tz_base import profile
from tz_front import learn
from tz_objects import learn as memory
from tz_deploy import withmode
def run():
 t=time.monotonic();D,m=fetch(TRAIN);t0=time.monotonic();P,b=profile(D);t1=time.monotonic();S,front=learn(D);t2=time.monotonic();r=memory(D,P,S);t3=time.monotonic()
 lex=max(r,key=lambda e:e['lex_raw']-8*math.log(2)*len(bytes.fromhex(e['lex_wire'])))
 key=max(r,key=lambda e:e['key']['net']);decoy=max(r,key=lambda e:e['decoy']['net'])
 w=dict(base='',lex=lex['lex_wire'],key=key['key']['wire'],decoy=withmode(bytes.fromhex(decoy['decoy']['wire']),2).hex(),matched=withmode(bytes.fromhex(key['key']['wire']),2).hex())
 return dict(source=m,common=b,front=front,results=r,wires=w,seconds=dict(fetch=t0-t,baseline=t1-t0,front=t2-t1,memory=t3-t2,total=t3-t),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(),indent=2))
