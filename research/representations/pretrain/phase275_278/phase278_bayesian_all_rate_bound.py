"""Actual complete owner-generated private tape, no source reparse.
Exact positive coefficient streaming tangent; full prior marginal bound.
"""
import json,pickle,hashlib,sys,time,resource
from pathlib import Path
from fractions import Fraction as F
from math import ceil
from phase244_latent_key_geometry import load
from phase234_query_library import decode
from phase194_joint_local import read_local
from latent_join_keys import Feature
from dynamic_clause_memory import Ref
from bayesian_map_head import Model,Bucket
from joint_latent_parse import Limits
from jbm_stream_tangent import bound_all_rates
def run(sec):
 t=time.perf_counter();prev=json.load(open('phase276_bayesian_static_bound.json'));C=prev['resource_offer'];extra=C['additional_virtual_cap'];vm=int(next(x for x in open('/proc/self/status')if x.startswith('VmSize:')).split()[1])*1024;soft,hard=resource.getrlimit(resource.RLIMIT_AS);cap=vm+extra
 if soft!=resource.RLIM_INFINITY:cap=min(cap,soft)
 if hard!=resource.RLIM_INFINITY:cap=min(cap,hard)
 resource.setrlimit(resource.RLIMIT_AS,(cap,hard))
 # ONLY our prior actual generated local private artifact. Never load
 # external/untrusted pickle or share derived sensitive tape contents.
 model_binding,srcid,oldid,ref,bits,priors,frames=pickle.loads(Path('phase276_factor_tape.private.bin').read_bytes())
 assert len(frames)==prev['result']['tape']['expected']==1000 and len(priors)==3
 base,bank,G,D,w,pp,g,src=load();old,*_=decode(base);_,A=read_local(old);B=A[-1]if isinstance(A,tuple)else A;k=prev['recipe'];ids=tuple(prev['features']);f=tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids);M=Model(base,bank,D[k],f,B.answers,2,F(1,2),buckets=tuple(Bucket(g,0,None)for g in sorted({x.group for x in f})),head=True,local=True)
 assert M.binding()==model_binding and hashlib.sha256(base).hexdigest()==oldid and hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest()==srcid and ref==bytes.fromhex(oldid)
 L=Limits(sys.maxsize,C['named_cells'],sec,bits=2**22);L.take(prev['result']['tape']['factor_named']);Z=1<<bits;fee=8*(len(M.wire())-len(base))*Z
 U=int(F(prev['result']['universal_bound'])*Z);r=bound_all_rates(priors,frames,L,bits,fee,tape_rate=M.rate,owner_certified=True)
 for label in ('upper','paid_upper','point_lower','point_paid_lower'):
  if r.get(label) is not None:r[label]=r[label]/Z
 return dict(scope='actual complete same local JBM1 positive factor tape, streaming exact all-static and ALL outer gates, bounds ANY fixed positive prior marginal, no Bayes estimate',frames=len(frames),terms=sum(len(f.joint.terms)for f in frames),cp_bytes=len(M.wire()),fee_bits=fee/Z,result=r,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]));Path('phase278_bayesian_all_rate_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
