"""Actual frozen-input pure role semantic shadow trace, TRAIN only, no answer.
Independent existing RLI1 product checks all field masses; optional exact fact replay.
"""
import sys,json,time,base64,struct,resource
from pathlib import Path
from fractions import Fraction as F
from joint_latent_parse import Limits,Arithmetic,RoleProvider,Refused
from latent_event_trace import TraceBuilder
from latent_relation_memory import template_program
from phase194_joint_local import read_jml
from role_capture_ppm import Packet

sec=float(sys.argv[1]);records=int(sys.argv[2]);replay=bool(int(sys.argv[3]));t=time.perf_counter();I=tuple((base64.b64decode(z['source'],validate=True),base64.b64decode(z['query'],validate=True))for z in map(json.loads,open('prontoqa_train_inputs.jsonl')));p,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());P=template_program(M.G,tuple((j,k)for j in range(2)for k in range(len(M.G.templates))));Q=Packet(I,p,Path('phase170_ppm_byte.private.bin').read_bytes(),trusted=True);L=Limits(sys.maxsize,records,sec);A=Arithmetic(L,Q.prec);it=iter(Q);done=events=replays=nodes=peak=largest=0;reason=None;prep=rep=0.;replay_reason=None
R=Path('phase192_structured_local_ratio.private.bin').read_bytes();assert R[:4]==b'RLI1';N=struct.unpack_from('<Q',R,4)[0]
def rat(n,e):return F(n<<e)if e>=0 else F(n,1<<(-e))
def check(w,length,z):
 global events
 m=A.one
 for _ in range(len(w)+1):
  a,b,c,d=struct.unpack_from('<QqQq',R,12+32*events);m=A.mul(m,A.bound(rat(a,b),rat(c,d)));events+=1
 m=A.div(m,A.number(length))
 if max(m[0],z[0])>min(m[1],z[1]):raise ArithmeticError('actual pure trace vs independent RLI field mass disjoint')
try:
 for k in range(len(I)):
  token=object();tt=time.perf_counter()
  with TraceBuilder(A,M.G,dag_cells=(records-L.live)//2,source_token=token,pure_grammar=True) as B:
   for _ in (0,1):
    j,w,PL,PU,length=next(it);provider=RoleProvider(M.snapshot(j));z=B.field(dict(M=provider.field,w=w,j=j,old_prefix=tuple(zip(PL,PU)),capture_provider=provider,gate=F(1)));check(w,length,z);del provider;M.update(w,j)
   T=B.finish()
  prep+=time.perf_counter()-tt
  with T:
   done+=1;nodes+=len(T.nodes);peak=max(peak,T.cells);largest=max(largest,len(T.nodes))
   if replay and replay_reason is None:
    try:
     tt=time.perf_counter()
     with T.to_forest(A,P,source_token=token,fact_token=token,dag_cells=(records-L.live)//2,normalize_fields=True) as FF:
      assert FF.mass[0]<=1<=FF.mass[1];replays+=1
     rep+=time.perf_counter()-tt
    except (Refused,MemoryError,RecursionError)as e:replay_reason=str(e);rep+=time.perf_counter()-tt
except (Refused,MemoryError,RecursionError)as e:reason=str(e)
Q.close();out=dict(scope='actual TRAIN pure-role semantic input trace, no answer; prior independent RLI field mass overlap',complete=done==len(I),frames=done,expected_frames=len(I),events_checked=events,expected_events=N,allocated_named_cap=records,peak_trace_cells=peak,retained_nodes_total=nodes,largest_nodes=largest,trace_seconds=prep,semantic_replays=replays,semantic_replay_reason=replay_reason,semantic_replay_seconds=rep,reason=reason,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase200_trace_train.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
