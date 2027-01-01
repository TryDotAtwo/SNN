"""Actual same-input conditional code structural upper prior to full search.
Optimistic joint wrapper tariff uses minimum blob length, not a hard
exclusion of other grammars/carriers. Full Bare same-input law controls.
"""
import sys,json,time,resource,dataclasses
from pathlib import Path
from collections import Counter
from raw_lexical_odds import read_frames
from raw_typed_answer import Model,Bare,AnswerRow,AnswerStats,build_trace,verify
from phase171_joint_answer_train import joint
from rta_structural_price import structural_bound
from predictive_state_operations import Work,Refused
from fractions import Fraction
I,Y=read_frames(sys.argv[1],sys.argv[2]);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));bits=(len(X)*128).bit_length()+1;scale=1<<bits;A=tuple(sorted(set(Y)));H=AnswerStats(tuple(sorted(Counter(Y).items())),bits);B=Bare(A,AnswerRow.counts(H,A));seed=Model.read(Path(sys.argv[3]).read_bytes());S=seed.scheme;K=seed.effects.K;G=S.G;P=Path('phase166_joint_input_ppm.private.bin').read_bytes();gate=tuple(json.load(open('phase170_ppm_reserve_grammar.json'))['best']['rate']);W=Work(sys.maxsize,int(sys.argv[4]),float(sys.argv[5]));t=time.perf_counter();z=verify(B,X,bits,W);base=joint(P,gate,G,B.wire());active=joint(P,gate,G,seed.wire());prefix=len(active)-len(seed.wire())-(1 if len(seed.wire())<128 else 2);old_bytes=len(base)-prefix-1;cap=old_bytes+(-z['raw'][0])//(8*scale)
try:
 T,AA,R=build_trace(X,S,W,bits,int(sys.argv[4]));q=structural_bound(T,K,S,A,bits,W,int(sys.argv[4]),old_bytes=old_bytes,cp_cap=cap,required=z['raw'][0],proposal=True);D={}
 for f in dataclasses.fields(q):
  n=f.name;v=getattr(q,n)
  if n in ('atlas','state','cert','certificate','witness','proposal','proposals','detail') or not isinstance(v,(int,bool,str,float,type(None),Fraction)):continue
  D[n]=str(v)if isinstance(v,Fraction)else v
 out=dict(scope='TRAIN same-input optimistic code structural bound fixed carrier; no heldout',trace=R,old_bytes_optimistic=old_bytes,physical_cap=cap,baseline_raw=[v/scale for v in z['raw']],bound=D,seconds=time.perf_counter()-t,work=W.n,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
except (Refused,MemoryError,RecursionError)as e:out=dict(status='deferred',reason=str(e),seconds=time.perf_counter()-t,work=W.n)
Path('phase172_joint_structural_bound.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
