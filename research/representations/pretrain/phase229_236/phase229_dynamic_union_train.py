"""Actual source-born dynamic constructor UNION learner with contextual
same-law code sharing and composed operator bank. TRAIN only.
"""
import json,sys,time,resource,hashlib,struct
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import read_frames,put
from phase194_joint_local import read_local,read_jml
from phase190_structural_direct import features as old_features
from phase216_shared_binding_code import read_code,blocks
from phase219_query_binding_bank import read as read_bank
from causal_span_binding import encode as span_encode
from dynamic_clause_memory import Model,Constructor,context_storage,canonical_observe,Clause,Goal
from dynamic_clause_acquire import canonical_input,completed_references
from dynamic_union_acquire import DefinitionCatalog as Catalog
from dynamic_clause_union import DefinitionFamily,union_frame_packet,UnionDriver
from joint_write_family import Pool,Panel
from latent_relation_head import Head
from latent_static_rule_fee import nonneutral_head_min
from joint_latent_parse import Limits,Arithmetic,Refused as ParseRefused
from predictive_state_operations import Work,Refused,ticks
from phase165_joint_raw_grammar import blob,readblob
from weak_answer_witness import Replay,DiagramLimit
from dynamic_contextual_cp import encode,decode,lower

def run(sec,records):
 t=time.perf_counter();end=t+sec;inp='prontoqa_train_inputs.jsonl';ans='prontoqa_train_answers.jsonl';I0,Y=read_frames(inp,ans);X=tuple((r['source'],r['query'])for r in I0);old=Path('phase194_local_joint_direct.private.bin').read_bytes();base=Path('phase194_local_joint_baseline.private.bin').read_bytes();jml,(S,key,n,R0,B)=read_local(old);_,_,M0=read_jml(jml);G=M0.G;A=B.answers
 sourcebank=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);qbank=read_bank(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);sbank=read_bank(Path('phase224_composed_bank.private.bin').read_bytes(),G);bank=read_bank(Path('phase225_composed_query_bank.private.bin').read_bytes(),G)
 ns=len(sourcebank.ops);nq=len(qbank.ops);ns2=len(sbank.ops);assert tuple(bank.ops[:ns])==sourcebank.ops and tuple(bank.ops[:nq])==qbank.ops and tuple(bank.ops[:ns2])==sbank.ops
 src=tuple(range(ns))+tuple(range(nq,ns2));qry=tuple(range(ns,nq))+tuple(range(ns2,len(bank.ops)))
 bits=(len(X)*128).bit_length()+1;scale=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);oldprob=tuple(B.default.prob(A,y)for y in Y);dl=dh=0
 for (s,q),y,p in zip(X,Y,oldprob):
    z=R0[int(old_features(S,s,q,W).get(key,0)>n)].prob(A,y);a,b=ticks(z/p,bits);dl+=a;dh+=b
 fee=8*(len(old)-len(base))*scale;required=dh-fee;raw=sum(ticks(1/p,bits)[1]for p in oldprob);physical=len(base)+(raw-required)//(8*scale)
 routes=tuple((j,k)for j in (0,1)for k in range(len(G.templates)));P=context_storage(G,routes,captures=False,block=True,delimiter=True);M=Model(G,P,tuple(Constructor()for _ in P.sigs),span=bank,mode=1)
 by_pred={i:src if j==0 else qry for j,t,i in P.routes};R,fields=completed_references(P,by_pred);C=Catalog(M,R,fields,W,records,physical-len(base),L=L)
 frames=[];reason=None;tt=time.perf_counter();augmented=0;acquired=0
 try:
  for i,(s,q)in enumerate(X):
   _,Z,_=span_encode(s,q);copies=list(q[x.start:x.end]for x in Z if x.kind);contexts,_=blocks(G,s);V={bank.apply(j,(b,))for j in src for b in contexts};V.discard(b'')
   for j in qry:
    w=bank.apply(j,(q,))
    if w and w in V and w not in copies:copies.append(w);augmented+=1
   F0=canonical_input(M,((0,s),(1,q)),tuple(copies),object(),L);C.observe(F0,source_fields=(0,),query_fields=(1,),all_subsets=True,allow_nullary=True);frames.append(F0);acquired+=1
   if acquired%100==0:print('acquire',acquired,len(C.defs),len(C.witness),round(time.perf_counter()-t,2),flush=True)
 except (Refused,ParseRefused,MemoryError,RecursionError)as e:reason=str(e)
 out=dict(scope='actual TRAIN definition-only acquisition and union of source-born dynamic clauses, canonical semantic mode1; contextual JDC2 full physical code, matched direct and strongest JDL1; no TEST',frames_acquired=acquired,expected_frames=len(X),source_definitions=len(C.defs),witness_masks=None,definition_only=True,source_receipt=hashlib.sha256(Path(inp).read_bytes()).hexdigest(),acquire_stats=dict(C.stats),augmented_query_values=augmented,acquire_seconds=time.perf_counter()-tt,acquire_reason=reason,physical_cap=physical,required_direct_paid_bits=required/scale,source_op_count=len(src),query_op_count=len(qry))
 # Retain actual source-born portable definition bytes, not raw source.
 # On future actual code repricing use exact same source/bank binding.
 if C.defs:
  buf=b'DCF1'+blob(bank.wire())+blob(P.wire())+put(len(C.defs))
  for p,x in C.defs:buf+=put(p)+bytes((0 if isinstance(x,Clause)else 1,))+blob(x.wire(P.sigs[p]))
  Path('phase229_dynamic_definitions.private.bin').write_bytes(buf)
 if acquired!=len(X) or not C.complete or C.stats['complete_definition_frames']!=len(X):return out|dict(complete=False,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if not C.defs:return out|dict(complete=True,winner=False,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 source=hashlib.sha256(Path(inp).read_bytes()+Path(ans).read_bytes()).hexdigest();oldtok=hashlib.sha256(base).hexdigest()
 def absolute_lower(m,h):
  a=max(0,m-4);b=max(0,h-4);return len(base)+len(put(a))+a+len(put(b))+b
 F0=DefinitionFamily(M,tuple(C.defs),L);keep,Q=F0.screen(((0,),),A,physical,absolute_lower)
 out.update(screened_definitions=len(keep),screen_price_certificate=F0.monotone)
 if not Q:return out|dict(complete=True,winner=False,physical_all_excluded=True,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 J={j:i for i,j in enumerate(keep)};seeds=tuple(tuple(J[j]for j in z)for z in C.witness if all(j in J for j in z));F0=DefinitionFamily(M,tuple(C.defs[j]for j in keep),L)
 pool=Pool(F0,W,records);T=Panel(F0,pool,source,oldtok);done=0;stats={};tt=time.perf_counter();reason=None
 try:
  for I,y,p in zip(frames,Y,oldprob):
   packet,z=union_frame_packet(F0,pool,((I.DB,(1,1)),),I.context,I.token,W,records,complete_storage=True);T.add(packet,I.token,y,p);done+=1
   for k,n in z.items():
    if type(n)is int:stats[k]=stats.get(k,0)+n
   if done%100==0:print('response',done,round(time.perf_counter()-t,2),flush=True)
 except (Refused,ParseRefused,DiagramLimit,MemoryError,RecursionError)as e:reason=str(e)
 out.update(response_frames=done,response_stats=stats,response_reason=reason,response_seconds=time.perf_counter()-tt)
 if done==len(X):
  T.seal(len(X))
  def build(M,H):return encode(base,M,H)
  def verify(z):
   if z==base:return Replay(z,source,oldtok,bits,len(X),(0,0),True)
   b,M,H,B0=decode(z);assert b==base and M.mode==1 and B0.wire()==B.wire()
   lo=hi=0;L0=Limits(sys.maxsize,records,max(1,end-time.perf_counter()));Ar=Arithmetic(L0)
   for (s,q),y,p in zip(X,Y,oldprob):
    z=canonical_observe(Ar,M,((0,s),(1,q)),head=lambda k:Ar.number(H.prob(k,B.default,y)));a,b=z['conditional_answer'];lo+=ticks(a/p,bits)[0];hi+=ticks(b/p,bits)[1]
   return Replay(build(M,H),source,oldtok,bits,len(X),(lo,hi),True)
  def floor(M):return 8*(lower(base,M,A)-len(base))*scale
  D=UnionDriver(T,A,len(base),required,build,verify,floor,W,bits,records,physical=physical,global_fee_floor=0,project_offer=True,absolute_lower=absolute_lower)
  Z=D.solve(Q,seed_masks=seeds);out.update(complete=Z.complete_offered,winner=bool(Z.winner),upper_bits=Z.upper/scale,fit_stats=Z.stats)
  if Z.winner:
   out.update(winner_bytes=len(Z.winner.cp),paid_vs_Bare_bits=[v/scale for v in Z.winner.paid],paid_vs_JDL1_lower_bits=(Z.winner.paid[0]-required)/scale);Path('phase229_dynamic_union.private.bin').write_bytes(Z.winner.cp)
 else:out.update(complete=False,winner=False)
 T.close();pool.close();out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);return out
if __name__=='__main__':
 try:r=run(float(sys.argv[1]),int(sys.argv[2]))
 except (Refused,ParseRefused,DiagramLimit,MemoryError,RecursionError)as e:r=dict(complete=False,reason=str(e))
 Path('phase229_dynamic_union_train.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
