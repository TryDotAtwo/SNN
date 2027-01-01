"""Actual source-born dynamic clause constructor model, canonical
semantic mode1 explicitly encoded; strongest JDL1 same input control.
Candidate acquisition uses actual learned source/query span ops and
all compatible extracted bindings, never answer labels. TRAIN only.
"""
import json,sys,time,resource,hashlib
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import read_frames
from phase194_joint_local import read_local,read_jml
from phase190_structural_direct import features as old_features
from phase216_shared_binding_code import read_code
from phase219_query_binding_bank import read as read_bank
from causal_span_binding import encode
from dynamic_clause_memory import Model,Constructor,context_storage,canonical_observe,RawContext
from dynamic_clause_acquire import Catalog,canonical_input,completed_references,offered_family
from dynamic_clause_family import frame_packet
from joint_write_family import Pool,Panel,Driver
from latent_relation_head import Head
from joint_latent_parse import Limits,Arithmetic,Refused as ParseRefused
from predictive_state_operations import Work,Refused,ticks
from phase165_joint_raw_grammar import blob,readblob
from weak_answer_witness import Replay,DiagramLimit

def run(sec,records):
 t=time.perf_counter();end=t+sec;inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I0,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'])for r in I0);old=Path('phase194_local_joint_direct.private.bin').read_bytes();base=Path('phase194_local_joint_baseline.private.bin').read_bytes();jml,(S,key,n,R0,B)=read_local(old);_,_,M0=read_jml(jml);G=M0.G;A=B.answers;sourcebank=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);bank=read_bank(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);ns=len(sourcebank.ops);assert tuple(bank.ops[:ns])==sourcebank.ops
 bits=(len(X)*128).bit_length()+1;scale=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);oldprob=tuple(B.default.prob(A,y)for y in Y);dl=dh=0
 for (s,q),y,p in zip(X,Y,oldprob):
    z=R0[int(old_features(S,s,q,W).get(key,0)>n)].prob(A,y);a,b=ticks(z/p,bits);dl+=a;dh+=b
 fee=8*(len(old)-len(base))*scale;required=dh-fee;raw=sum(ticks(1/p,bits)[1]for p in oldprob);physical=len(base)+(raw-required)//(8*scale)
 routes=tuple((j,k)for j in (0,1)for k in range(len(G.templates)));P=context_storage(G,routes,captures=False,block=True,delimiter=True);M=Model(G,P,tuple(Constructor()for _ in P.sigs),span=bank,mode=1)
 by_pred={i:tuple(range(ns))if j==0 else tuple(range(ns,len(bank.ops)))for j,t,i in P.routes};R,fields=completed_references(P,by_pred);C=Catalog(M,R,fields,W,records,physical-len(base),L=L)
 frames=[];reason=None;tt=time.perf_counter()
 try:
  for i,(s,q)in enumerate(X):
   _,Z,_=encode(s,q);copies=tuple(q[x.start:x.end]for x in Z if x.kind)
   F0=canonical_input(M,((0,s),(1,q)),copies,object(),L);C.observe(F0,source_fields=(0,),query_fields=(1,),all_subsets=True,allow_nullary=True);frames.append(F0)
 except (Refused,ParseRefused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual TRAIN dynamic source-born clauses, canonical semantic mode1; same strongest JML input and JDL1 control; no TEST',frames_acquired=len(frames),expected_frames=len(X),source_definitions=len(C.defs),witness_masks=len(C.witness),acquire_stats=dict(C.stats),acquire_seconds=time.perf_counter()-tt,acquire_reason=reason,physical_cap=physical,required_direct_paid_bits=required/scale,source_op_count=ns,query_op_count=len(bank.ops)-ns)
 if len(frames)!=len(X):return out|dict(complete=False,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 def explicit(M,H):return b'JDC1'+blob(base)+blob(M.wire())+blob(H)
 def empty(M):return len(explicit(M,b''))
 offers=[];offer_reason=None;tt=time.perf_counter()
 try:
  for x in C.offers(A,physical,empty,unions=False):
   offers.append(x);W.charge(1,records=C.rec+len(offers),kind='actual admitted dynamic model options')
 except (Refused,ParseRefused,MemoryError,RecursionError)as e:offer_reason=str(e)
 out.update(admitted_structures=len(offers),offer_complete=offer_reason is None,offer_reason=offer_reason,offer_stats=dict(C.stats),offer_seconds=time.perf_counter()-tt)
 if not offers:return out|dict(complete=offer_reason is None,winner=False,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 source=hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest();oldtok=hashlib.sha256(base).hexdigest();F0=offered_family(M,offers,L);pool=Pool(F0,W,records);T=Panel(F0,pool,source,oldtok);done=0;stats={};tt=time.perf_counter();reason=None
 try:
  for I,y,p in zip(frames,Y,oldprob):
   packet,z=frame_packet(F0,pool,((I.DB,(1,1)),),I.context,I.token,W,records,complete_storage=True);T.add(packet,I.token,y,p);done+=1
   for k,n in z.items():
    if type(n)is int:stats[k]=stats.get(k,0)+n
 except (Refused,ParseRefused,DiagramLimit,MemoryError,RecursionError)as e:reason=str(e)
 out.update(response_frames=done,response_stats=stats,response_reason=reason,response_seconds=time.perf_counter()-tt)
 if done==len(X):
  T.seal(len(X))
  def build(M,H):return explicit(M,H.wire())if H.wire()else base
  def decode(z):
   if z==base:return None,None
   assert z[:4]==b'JDC1';b,i=readblob(z,4);m,i=readblob(z,i);h,i=readblob(z,i);assert b==base and i==len(z);M=Model.read(m,G);H=Head.read(h,M,A);assert build(M,H)==z and M.mode==1;return M,H
  def verify(z):
   M,H=decode(z)
   if M is None:return Replay(z,source,oldtok,bits,len(X),(0,0),True)
   lo=hi=0;L0=Limits(sys.maxsize,records,max(1,end-time.perf_counter()));Ar=Arithmetic(L0)
   for (s,q),y,p in zip(X,Y,oldprob):
    z=canonical_observe(Ar,M,((0,s),(1,q)),head=lambda k:Ar.number(H.prob(k,B.default,y)));a,b=z['conditional_answer'];lo+=ticks(a/p,bits)[0];hi+=ticks(b/p,bits)[1]
   return Replay(build(M,H),source,oldtok,bits,len(X),(lo,hi),True)
  def floor(M):return 8*(empty(M)-len(base))*scale
  D=Driver(T,A,len(base),required,build,verify,floor,W,bits,records,physical=physical,global_fee_floor=0,project_offer=True)
  Z=D.solve(((0,),));out.update(complete=Z.complete_offered and offer_reason is None,winner=bool(Z.winner),upper_bits=Z.upper/scale,fit_stats=Z.stats)
  if Z.winner:
   out.update(winner_bytes=len(Z.winner.cp),paid_vs_Bare_bits=[v/scale for v in Z.winner.paid],paid_vs_JDL1_lower_bits=(Z.winner.paid[0]-required)/scale);Path('phase223_dynamic_clause.private.bin').write_bytes(Z.winner.cp)
 else:out.update(complete=False,winner=False)
 T.close();pool.close();out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 try:r=run(float(sys.argv[1]),int(sys.argv[2]))
 except (Refused,ParseRefused,DiagramLimit,MemoryError,RecursionError)as e:r=dict(complete=False,reason=str(e))
 Path('phase223_dynamic_clause_train.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
