
from affix_edges import baserows
from typed_writer import *
import base64,hashlib,json,time
def work(ds,aff,evald):
 s=time.perf_counter();bg=baserows(ds);best,z=train(ds,bg,aff);ret=dict(seconds=time.perf_counter()-s,train_docs=len(ds),eval_docs=len(evald),winner=best,diagnostics=z)
 if evald:ret['test_frozen_gain_by_nkeys']={k:score(v,evald,bg,aff) for k,v in z['best_by_number_declared_keys'].items()}
 return ret

if __name__=='__main__':
 import os
 D=[base64.b64decode(v) for v in json.load(open(os.environ['RAW_TRAIN_JSON']))['docs_base64']]; split=lambda d:hashlib.sha256(d).digest()[0]%2
 cfg=json.load(open(os.environ['AFFIX_RESULTS_JSON']));
 for k,ds,ev,q in [('full',D,[],cfg['full']),('cross',[d for d in D if not split(d)],[d for d in D if split(d)],cfg['cross'])]:print(k,json.dumps(work(ds,q['model'],ev)))
