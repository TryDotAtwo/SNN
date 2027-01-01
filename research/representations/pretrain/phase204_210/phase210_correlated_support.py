"""Actual source-born all-use semantic rule/head learning over strongest local JDL1.
Input-only rule/query proposals, pure grammar shadow semantic distribution,
all original physical rule bits; direct class baseline on same JML input.
No heldout or prospective transfer reuse.
"""
import sys,json,time,resource,hashlib
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
from raw_lexical_odds import read_frames
from phase194_joint_local import read_local,read_jml
from phase190_structural_direct import features
from phase188_rule_packet import prepare
from phase165_joint_raw_grammar import blob,readblob
from predictive_state_operations import Work,Refused,ticks
from joint_latent_parse import Limits,Arithmetic,RoleProvider,Refused as ParseRefused
from role_capture_ppm import Packet
from latent_event_trace import TraceBuilder
from latent_rule_provenance import Compiler,relevant_rules
from latent_relation_memory import Program
from latent_relation_head import Head
from latent_rule_forest import ForestPanel,ForestDriver
from latent_pre_replay import contract_trace
from latent_static_rule_fee import query_caps
from weak_answer_witness import Replay,DiagramLimit

def run(seconds,records):
 t=time.perf_counter();end=t+seconds;inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I0,Y=read_frames(inp,ans);I=tuple((x['source'],x['query'])for x in I0);oldcp=Path('phase194_local_joint_direct.private.bin').read_bytes();jml,(S,key,n,R0,B0)=read_local(oldcp);p,g,M=read_jml(jml);A=B0.answers;bits=(128*len(I)).bit_length()+1;scale=1<<bits;source=hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest();oldtok=hashlib.sha256(oldcp).hexdigest();W=Work(sys.maxsize,records,seconds);L=Limits(sys.maxsize,records,seconds);P,D,R,Q,meta=prepare(I,None,end-time.perf_counter(),records);assert P.G.wire()==M.G.wire();R=tuple(relevant_rules(P,R,Q));oldrows=tuple(R0[int(features(S,s,q,W).get(key,0)>n)]for s,q in I);oldprob=tuple(r.prob(A,y)for r,y in zip(oldrows,Y));rawcap=sum(ticks(1/x,bits)[1]for x in oldprob);physical=len(oldcp)+rawcap//(8*scale);C=Compiler(P,R,Q,L,physical-len(oldcp));caps=query_caps(C,A,physical,lambda P:len(b'JSM1'+blob(oldcp)+blob(P.wire())+blob(b'')));assert min(caps)>=0;C=Compiler(P,R,Q,L,max(caps));S0=ForestPanel(C,source,oldtok,P.fact_wire(),W,records,prep_work=sys.maxsize,prep_cells=records)
 oldledger=Path('phase170_ppm_byte.private.bin').read_bytes()
 def trace(M,rows,token):
  l=Limits(sys.maxsize,records,end-time.perf_counter());a=Arithmetic(l,max(2,(128*320299).bit_length()))
  with TraceBuilder(a,M.G,dag_cells=records//2,source_token=token,pure_grammar=True)as b:
   for j,w,PL,PU,length in rows:
    provider=RoleProvider(M.snapshot(j));b.field(dict(M=provider.field,w=w,j=j,old_prefix=tuple(zip(PL,PU)),capture_provider=provider,gate=F(1)));del provider;M.update(w,j)
   return b.finish()
 P0=Packet(I,p,oldledger,trusted=True);it=iter(P0);done=0;reason=None;failure=None;prep=semantic=0.;maxcells=0;counts={}
 try:
  for i in range(len(I)):
   token0=object();token1=object();tt=time.perf_counter();T=trace(M,(next(it),next(it)),token0);prep+=time.perf_counter()-tt
   with T:
    tt=time.perf_counter();packet,rec=contract_trace(C,T,S0.pool,source_token=token0,response_token=token1,prep_work=sys.maxsize,prep_cells=max(0,(records-L.live)//2),packed=True,paid_support=True,support_route="trace",filter_support=True);semantic+=time.perf_counter()-tt;S0.add_response(packet,token1,Y[i],oldprob[i]);done+=1;maxcells=max(maxcells,L.peak)
    for k in ('potential_ground_input_facts','actual_effect_transitions','reached_residual_classes','dead_start_uses','kept_start_uses'):
      counts[k]=counts.get(k,0)+rec.get(k,0)
    if done%20==0:print('progress',done,round(time.perf_counter()-t,3),flush=True)
 except (Refused,ParseRefused,DiagramLimit,MemoryError,RecursionError)as e:reason=str(e);failure=getattr(e,'receipt',None)
 finally:P0.close()
 out=dict(scope='actual TRAIN pure-role shadow all-path query/rule response, strongest JDL1 baseline, no TEST',packet=meta,relevant_rules=len(R),queries=len(Q),frames=done,expected_frames=len(I),complete=done==len(I),reason=reason,trace_seconds=prep,semantic_seconds=semantic,counts=counts,peak_named=max(maxcells,L.peak),physical_cap=physical,optional_rule_cap=max(caps),failure_receipt=failure)
 if done==len(I):
  S0.seal(expected_frames=len(I))
  def build(P,H):
   if not H.wire():return oldcp
   return b'JSM1'+blob(oldcp)+blob(P.wire())+blob(H.wire())
  def decode(z):
   if z==oldcp:return None,None
   assert z[:4]==b'JSM1';a,i=readblob(z,4);b,i=readblob(z,i);c,i=readblob(z,i);assert a==oldcp and i==len(z);P=Program.read(b,M.G);H=Head.read(c,P,A);assert build(P,H)==z;return P,H
  def verify(z):
   P,H=decode(z)
   if P is None:return Replay(z,source,oldtok,bits,len(I),(0,0),True)
   _,_,M0=read_jml(jml);P1=Packet(I,p,oldledger,trusted=True);it1=iter(P1);lo=hi=0
   try:
    for i in range(len(I)):
     token=object()
     with trace(M0,(next(it1),next(it1)),token)as T0:
      def head(k):return T0.A.number(H.prob(k,oldrows[i],Y[i]))
      rec=T0.to_direct(T0.A,P,source_token=token,head=head,normalize_fields=True);a,b=rec['conditional_answer'];x,y=ticks(F(a)/oldprob[i],bits)[0],ticks(F(b)/oldprob[i],bits)[1];lo+=x;hi+=y
   finally:P1.close()
   return Replay(z,source,oldtok,bits,len(I),(lo,hi),True)
  def floor(P):return 8*(len(b'JSM1'+blob(oldcp)+blob(P.wire())+blob(b''))-len(oldcp))*scale
  def feehead(P,n):return 8*(len(b'JSM1'+blob(oldcp)+blob(P.wire())+blob(bytes(n)))-len(oldcp))*scale
  D=ForestDriver(S0,A,len(oldcp),0,build,verify,floor,W,bits,records,physical=physical,global_fee_floor=0,fee_by_head=feehead)
  Z=D.solve(query_sets=tuple(q for n in range(1,len(Q)+1)for q in combinations(range(len(Q)),n)),compile=True)
  out.update(complete_offered=Z.complete_offered,all_rate_excluded=Z.all_rate_excluded,upper_bits=Z.upper/scale,stats=Z.stats,winner=bool(Z.winner))
  if Z.winner:
   out.update(winner_bytes=len(Z.winner.cp),paid_vs_current=[v/scale for v in Z.winner.paid]);Path('phase210_joint_semantic.private.bin').write_bytes(Z.winner.cp)
 S0.close();out['seconds']=time.perf_counter()-t;out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;return out
if __name__=='__main__':
 try:r=run(float(sys.argv[1]),int(sys.argv[2]))
 except (Refused,ParseRefused,DiagramLimit,MemoryError,RecursionError)as e:r=dict(status='deferred',reason=str(e))
 Path('phase210_correlated_support.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
