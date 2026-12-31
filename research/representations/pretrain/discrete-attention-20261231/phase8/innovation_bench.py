import base64,json,hashlib,time,os
from affix_edges import baserows
import innovation as I
def job(ds,ee,aff,role):
    B=baserows(ds);t=time.perf_counter();tr=I.arrays(ds,B,aff,role)
    ev=I.arrays(ee,B,aff,role,tr['stride']) if ee else None
    r=dict(train_docs=len(ds),eval_docs=len(ee),prep_seconds=time.perf_counter()-t,stride=tr['stride'],train_base_ll=tr['base_ll'],eval_base_ll=ev['base_ll'] if ev else None,dense_ref_bytes=tr['V'].nbytes+(ev['V'].nbytes if ev else 0),modes={})
    for mod in ('mentions','document','stride'):
        h,z=I.fit(tr,mod);z['selected']=h
        if ev:
            gain,edges=I.score(ev,h);z['eval_gain']=gain;z['eval_edges']=len(edges)
        r['modes'][mod]=z
    r['total_seconds']=time.perf_counter()-t;return r
