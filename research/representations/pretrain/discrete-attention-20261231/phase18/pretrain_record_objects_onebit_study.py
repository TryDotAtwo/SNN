import base64,time,resource,json
from pretrain_record_objects_source import get,infer_sep
from pretrain_record_objects_base import BG
from pretrain_record_objects_onebit import study
D,_=get(2022,'6c8adaf2f318a29dca90ca62caf34ad6801ea9e26826038b4aa6f4d2b51e2878');bg=BG.fit(D,infer_sep(D)[0]);t=time.monotonic();out=study(D,bg,base64.b64decode('Uk8xDQIAAQQA/wQCAQkBHQQDAgQDhAcBAQcB5QcCAwABAgHKBwMDAAEDASIHBAIHBBQJAwEAA+IJBAA7dAoBAQoBDQoCAwABAgH/CgQDAAEEAf8KBQMJAwUE1Q=='));out['fit_study_seconds']=time.monotonic()-t;out['peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(out,separators=(',',':')))