"""Actual trained JXQ1 full joint continuation; free query+answer, no target length or quality claim."""
import json,sys,time,random,hashlib,base64
from fractions import Fraction as F
from pathlib import Path
from jmr_online import Limits
from causal_query_joint_online import restore,STOP
from phase190_structural_direct import features
from predictive_state_operations import Work
t=time.perf_counter();sec=float(sys.argv[1]);L=Limits(512*1024**2,2**22,sys.maxsize,sec);cp=Path('phase261_query_trained.private.bin').read_bytes();R,S,_=restore(cp,L,4000000,2000000);rng=random.Random(int.from_bytes(hashlib.sha256(R.X.cp).digest(),"little"))
s=base64.b64decode(json.loads(next(open('prontoqa_train_inputs.jsonl')))['source'],validate=True)
for y in (*s,STOP):R.observe(y)
q=bytearray();a=bytearray();p=F(1);g=None
while R.phase==1:
 Q=R.law();y=R.sample(rng.getrandbits)
 if y==STOP:g=R.rows[int(features(R.S,s,bytes(q),Work(sys.maxsize,2000000,sec)).get(R.k,0)>R.threshold)]
 assert R.observe(y)==Q[y]
 if y!=STOP:q.append(y)
while R.phase==2:
 Q=R.law();y=R.sample(rng.getrandbits);b=R.observe(y);assert b==Q[y];p=L.mul(p,b)
 if y!=STOP:a.append(y)
assert R.phase==0 and R.answers==1 and g is not None and p==g.prob(R.B.answers,bytes(a))
out=dict(scope="actual trained complete source-conditioned free query and answer, exact old JDL1 answer byte/STOP parity, not quality or throughput",prior_frames=S.frames,query_bytes=len(q),answer_bytes=len(a),completed_joint_frame=True,answer_probability_parity=True,seconds=time.perf_counter()-t,limits=L.receipt())
Path('phase262_joint_free_generation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
