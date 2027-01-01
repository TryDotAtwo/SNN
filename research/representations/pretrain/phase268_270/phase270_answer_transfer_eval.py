"""One-use FROZEN conditional answer evaluation, no answer/model fitting.
Fresh generator seeds; exact input-pair dedup before reading answer.
"""
import json,sys,hashlib,base64,time,resource
from pathlib import Path
from fractions import Fraction as F
from phase234_query_library import decode
from phase194_joint_local import read_local
from phase190_structural_direct import features
from predictive_state_operations import Work,ticks

def key(a,b):return hashlib.sha256(len(a).to_bytes(8,'little')+a+b).digest()
def run(sec,records):
 t=time.perf_counter();m=json.load(open('phase270_answer_transfer_freeze.json'));assert not Path('phase270_answer_transfer_result.json').exists()
 for p,v in m['models'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==v['sha256'] and Path(p).stat().st_size==v['bytes']
 base=Path('phase234_causal_query_library.private.bin').read_bytes();old,*_=decode(base);assert old==Path('phase194_local_joint_direct.private.bin').read_bytes()
 bcp=Path('phase194_local_joint_baseline.private.bin').read_bytes();J0,B=read_local(bcp);J1,(S,k,n,R,B1)=read_local(old);assert J0==J1 and B.answers==B1.answers and B.default==B1.default
 Z=set();seen=set();oldfiles=('prontoqa_train_inputs.jsonl','prontoqa_raw_query_validation_inputs.jsonl','prontoqa_raw_query_gate_validation_inputs.jsonl','phase195_transfer_inputs.private.jsonl','phase252_transfer_inputs.private.jsonl')
 for f in oldfiles:
  for q in map(json.loads,open(f)):Z.add(key(base64.b64decode(q['source'],validate=True),base64.b64decode(q['query'],validate=True)))
 bits=24;T=1<<bits;W=Work(sys.maxsize,records,sec);out=[];tot=[0]*8;fee=8*(len(old)-len(bcp));A=[]
 for h,s in m['seeds'].items():
  A.append((h,tuple(v['test_example']for j,v in sorted(json.load(open(f'prontoqa_v1_source/{h}hop_random_seed{s}.json')).items(),key=lambda kv:int(kv[0].removeprefix('example'))))))
 stats={h:[0]*10 for h,_ in A};H=hashlib.sha256()
 for batch in zip(*(q for h,q in A)):
  for (h,_),e in zip(A,batch):
   a=e['question'].encode();q=e['query'].encode();j=key(a,q);r=stats[h]
   if j in Z:r[8]+=1;continue
   if j in seen:r[9]+=1;continue
   seen.add(j);y=e['answer'].encode();assert y in B.answers
   H.update(j);H.update(hashlib.sha256(y).digest())
   new=R[int(features(S,a,q,W).get(k,0)>n)];p=new.prob(B.answers,y);v=B.default.prob(B.answers,y)
   l,u=ticks(1/p,bits);ll,uu=ticks(1/v,bits);g,gg=ticks(p/v,bits)
   r[0]+=1;r[1]+=new.map(B.answers)==y;r[2]+=B.default.map(B.answers)==y;r[3]+=l;r[4]+=u;r[5]+=ll;r[6]+=uu;r[7]+=g;r.append(gg) # accumulate independent directed gain upper separately
 def row(h,r):
  return dict(hop=h,frames=r[0],model_correct=r[1],prior_correct=r[2],model_accuracy=r[1]/r[0],prior_accuracy=r[2]/r[0],model_NLL_bits=[r[3]/T,r[4]/T],prior_NLL_bits=[r[5]/T,r[6]/T],raw_gain_bits=[r[7]/T,sum(r[10:])/T],duplicate_previous=r[8],duplicate_internal=r[9])
 for h,r in stats.items():out.append(row(h,r))
 N=sum(r[0]for r in stats.values());G=[sum(r[7]for r in stats.values())/T,sum(sum(r[10:])for r in stats.values())/T]
 return dict(scope='FROZEN fresh conditional answer ONLY, exact all-string MAP, same embedded trained answer prior, no source selection or fit; do not reuse for training/model selection',frames=N,model_correct=sum(r[1]for r in stats.values()),prior_correct=sum(r[2]for r in stats.values()),model_accuracy=sum(r[1]for r in stats.values())/N,prior_accuracy=sum(r[2]for r in stats.values())/N,model_NLL_bits=[sum(r[k]for r in stats.values())/T for k in (3,4)],prior_NLL_bits=[sum(r[k]for r in stats.values())/T for k in (5,6)],raw_gain_bits=G,incremental_answer_cp_bits=fee,paid_gain_bits=[g-fee for g in G],by_hop=out,source_receipt_sha256=H.hexdigest(),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase270_answer_transfer_result.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
