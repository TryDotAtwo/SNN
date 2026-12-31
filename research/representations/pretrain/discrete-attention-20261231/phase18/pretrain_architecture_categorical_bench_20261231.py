"""Standalone reproduction with the two exact 65,536-byte input files and frozen FWA1 source bundle.
Example: python <this.py> fork_attention_results.json Shakespeare train.raw eval.raw
For full byte-for-byte source sampling use sampler module.generate; no external run is required.
"""
import sys,json,math,time,base64,hashlib,resource
from pathlib import Path
import numpy as np
from pretrain_architecture_finite_actions_codec_20261231 import Model
from pretrain_architecture_categorical_attention_codec_20261231 import pack,FactoredCatLM
from pretrain_architecture_categorical_attention_20261231 import Trace,train_structure,train_values,L2
from pretrain_architecture_categorical_partition_codec_20261231 import PartLM,unpack_part,labels
from pretrain_architecture_categorical_partition_20261231 import PartTrace,fitparts
from pretrain_architecture_categorical_hierarchy_codec_20261231 import TreeLM,unpacktree
from pretrain_architecture_categorical_hierarchy_20261231 import mat,treefit
from pretrain_architecture_categorical_controls_20261231 import wb,ticket_on,audit_part
def sh(raw):return hashlib.sha256(raw).hexdigest()
def corpus(n,label):return DATA[label]
def cat_trainrun(n,b):
    model=Model(base64.b64decode(b));raw=corpus(n,'train');t0=time.perf_counter()
    z=Trace(model,raw,4096);st,ctrl,d=train_structure(z,len(base64.b64decode(b)))
    v,vd=train_values(z,st,len(base64.b64decode(b)))
    out={}
    for label,x in list(ctrl.items())+[('fitted_keys',st),('fitted_values',v)]:
        rc=pack(*x[:4]);out[label]=dict(wire=rc.hex(),bytes=len(rc),gain=x[4],priced=x[4]-8*L2*len(rc),rate=x[0],diagonal=x[1],rectangles=len(x[2]),value_rows=len(x[3]))
    return dict(sha=sh(raw),base_sha=sh(base64.b64decode(b)),source=n,bytes=len(raw),results=out,structure=d,values=vd,
                trace_count_bytes=z.C.nbytes+z.H.nbytes,train_seconds=time.perf_counter()-t0,process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def score_any(model,cp,raw,kind,page=4096,explicit=False):
    if kind=='part' and explicit:return audit_part(model,cp,raw,page)
    obj=(TreeLM if kind=='tree' else PartLM if kind=='part' else FactoredCatLM)(model,cp)
    nll=base=0.;cnt=0;pk=0;T=time.perf_counter()
    if kind=='tree':
        t,e,nd,V=unpacktree(cp);sv=mat(e,nd);v=np.asarray(labels(V,256));X=np.frombuffer(raw,np.uint8).astype(int)
        q=np.roll(X,1);q[::page]=256;vs=v[X];hist=int(0);pmin=int(sv.min());shift=((-pmin) if pmin<0 else 0)
        # (Re)build from literal score table and raw positions, independently of tree accumulators.
        # Per row group scores to accumulate big integer sums over direct raw record indices.
        by_score=[np.unique(row) for row in sv]
    for idx,y in enumerate(raw):
        if idx%page==0:obj.reset();start=idx
        a,b=obj.raw(y);p=obj.B.mass(y);nll+=math.log(b)-math.log(a);base+=math.log(65536)-math.log(p)
        if explicit and kind=='tree':
            if idx==start or not t:c,d=p,65536
            else:
                r=sv[q[idx],q[start:idx]];hv=(vs[start:idx]==vs[idx]);ww=dd=0
                for lev in by_score[q[idx]]:
                    bit=1<<(int(lev)+shift);sel=r==lev;dd+=bit*int(sel.sum());ww+=bit*int((sel&hv).sum())
                g=sum(1+256*obj.B.e[obj.B.state][j] for j in range(256) if v[j]==vs[idx])
                c,d=(256-t)*p*dd*g+t*65536*ww*p,256*65536*dd*g
            assert a*d==b*c;cnt+=1
        obj.observe(y)
        if kind=='tree' and ((idx+1)%page==0 or idx+1==len(raw)):pk=max(pk,sum(len(vv) for vv in obj.h.values()))
    return dict(gain=base-nll,bytes=len(raw),bpb=nll/(len(raw)*math.log(2)),direct_exact_targets=cnt,
           peak_stored_node_outcome_cells=pk,seconds=time.perf_counter()-T)
def cat_eval(n,b,allfits):
    model=Model(base64.b64decode(b));raw=corpus(n,'eval');a=allfits['cell'];p=allfits['partition'];t=allfits['tree'];wt=allfits['wb']['tickets'];out={}
    save={}
    for key,w,kind,direct in [('native',a['results']['off']['wire'],'cell',False),('unigram_cache',a['results']['cache']['wire'],'cell',False),('exact_key',p['controls']['equality']['wire'],'part',False),('new_key',p['controls']['K']['wire'],'part',False),('value',p['controls']['V']['wire'],'part',False),('partition',p['controls']['joint']['wire'],'part',True),('tree',t['wire'],'tree',True)]:
        ref=(w,kind,direct)
        if ref not in save:save[ref]=score_any(model,bytes.fromhex(w),raw,kind,explicit=direct)
        out[key]=save[ref]
    base,pr=wb(model,raw);wo={}
    for ix,(g,aa) in enumerate(zip(wt,pr),1):
        p0=(1-g/256)*base+(g/256)*aa
        wo[ix]=dict(ticket=g,pure_bpb=float(-np.log2(aa).mean()),learned_bpb=float(-np.log2(p0).mean()))
    return dict(name=n,eval_sha=sh(raw),results=out,witten_bell=wo)

if __name__=='__main__':
    result,n,tr,ev=sys.argv[1:];j=json.loads(Path(result).read_text());b=j['base_fwa1'][n]
    DATA={'train':Path(tr).read_bytes(),'eval':Path(ev).read_bytes()};assert sh(DATA['train'])==j['raw'][n]['raw_sha']
    c=cat_trainrun(n,b);model=Model(base64.b64decode(b));z=PartTrace(model,DATA['train'],4096);cap=len(base64.b64decode(b))
    p=fitparts(z,cap);tree=treefit(z,bytes.fromhex(p['controls']['joint']['wire']),cap);base,wp=wb(model,DATA['train'])
    a=dict(cell=c,partition=p,tree=tree,wb=dict(tickets=[ticket_on(base,v) for v in wp]));print(json.dumps(dict(training=a,eval=cat_eval(n,b,a)),indent=2))
