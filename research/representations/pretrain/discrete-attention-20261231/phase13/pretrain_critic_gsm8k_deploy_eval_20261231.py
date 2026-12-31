"""Run independent prospective GSM8K evaluator using frozen GRA1+GBG1 models.
Root must authorize TEST opening only after all checkpoint/source SHA freeze.
Do not call in preflight. No labels or marker offsets passed to LM.
"""
import argparse,hashlib,json,math,time,resource,os,sys
from pathlib import Path
from pretrain_critic_gsm8k_eval_20261231 import read_jsonl,raw_digest
from pretrain_critic_gsm8k_runner_20261231 import evaluate
from gsm_arithmetic_deploy import unpackbase,unpackgrammar,LM
from gsm_compose_deploy import unpack_comp,ComposedLM
TRAIN_DIGEST='182ebeaf47d111f57c1768d0feb4b8837126a735c5d8c53cadbe481cee99cbc4'
BASE_SHA='c4ba8535702c331ab7dbe202fe61b33a09fd5db6df72a1def867461e6d55573c'
def sha(b):return hashlib.sha256(b).hexdigest()
def parse_arm(spec):
    # name=checkpoint_path@expected_sha256 or OFF (provided base only)
    if spec=='OFF':return 'OFF',None,None,None,None
    name,rest=spec.split('=',1);parts=rest.split(';')
    if len(parts)>2:raise ValueError('one optional composition')
    p,z=parts[0].rsplit('@',1);cp,cz=parts[1].rsplit('@',1) if len(parts)==2 else (None,None)
    if len(z)!=64 or (cz is not None and len(cz)!=64):raise ValueError('frozen SHA required')
    return name,p,z,cp,cz
class Adapter:
    def __init__(self,model):self.model=model
    def reset(self):self.model.reset();return self
    def logprob(self,b):return self.model.logprob(b)
    def observe(self,b):return self.model.observe(b)
    def greedy(self):return int(self.model.greedy())
    def audit_start(self):
        # External introspection after consuming raw prefix, never used
        # to change the model or choose generation. Return useful coverage.
        z=self.model
        if z.pending is None:return {'active':False}
        just_started=z.start==z.pos and z.at==0
        op=None
        if just_started and z.pair is not None:
            a,b,raw_op=z.pair;q=z.rules.get((raw_op,bytes(z.gap)))
            if q is not None:op=q[1]
        return {'active':True,'just_started':just_started,'gate':z.g,
                'operator_id':op,'pending':bytes(z.pending[z.at:])}
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--train',required=True);a.add_argument('--test',required=True)
    a.add_argument('--test-sha',required=True);a.add_argument('--base',required=True)
    a.add_argument('--base-sha',default=BASE_SHA);a.add_argument('--arm',action='append',required=True)
    a.add_argument('--output',required=True)
    a.add_argument('--annotations-only',action='store_true',help='No full-Q generation, explicitly no word-problem accuracy claim')
    args=a.parse_args()
    start=time.perf_counter()
    # Verify all frozen arm files first, before opening TEST.
    base=Path(args.base).read_bytes();assert sha(base)==args.base_sha
    B,o=unpackbase(base)
    arms=[]
    for spec in args.arm:
        name,path,z,cpath,cz=parse_arm(spec)
        if path is None:R=[];wire=0
        else:
            blob=Path(path).read_bytes();assert sha(blob)==z,(name,'checkpoint mismatch')
            oo,R=unpackgrammar(blob);assert oo==o;wire=len(blob)
        conf=None
        if cpath:
            comp=Path(cpath).read_bytes();assert sha(comp)==cz,(name,'composition SHA mismatch')
            conf=unpack_comp(comp);wire+=len(comp)
        arms.append((name,z,cz,wire,R,conf))
    assert len({x[0] for x in arms})==len(arms)
    train=read_jsonl(args.train);assert raw_digest(train)==TRAIN_DIGEST
    test_bytes=Path(args.test).read_bytes();assert sha(test_bytes)==args.test_sha,'test file pin'
    # Parse only once, after all source and checkpoint validation.
    test=[json.loads(l) for l in test_bytes.split(b'\n') if l.strip()]
    prep=time.perf_counter()-start
    out={'base_sha':args.base_sha,'base_bytes':len(base),'test_file_sha':args.test_sha,'prep_seconds':prep,
         'full_q_generation':not args.annotations_only,'arms':{}}
    for name,z,cz,wire,R,conf in arms:
        M=Adapter(LM(B,o,R) if conf is None else ComposedLM(B,o,R,conf))
        # Reset same model; reusable exact base argmax cache, no target conditioning.
        res=evaluate(M.reset,train,test,free_answer=not args.annotations_only)
        out['arms'][name]={'module_sha':z,'composition_sha':cz,'module_bytes':wire,'total_checkpoint_bytes':len(base)+wire,
                           'base_argmax_cache_entries':len(M.model.argmax_cache),'metrics':res}
        print(json.dumps({'arm':name,'raw':res['raw'],'full_q':res['full_q_only'],'annotation_all':res['annotation_strata'].get('all'), 'seconds':res['seconds']}),flush=True)
    out['wall_seconds']=time.perf_counter()-start
    out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with open(args.output,'w') as f:json.dump(out,f,sort_keys=True,indent=2)
if __name__=='__main__':main()
