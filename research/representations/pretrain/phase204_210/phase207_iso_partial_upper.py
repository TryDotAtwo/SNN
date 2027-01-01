"""Certified fixed-menu partial posterior answer upper, actual TRAIN only.
Known canonical parse mass + perfect unresolved mass; no winner/model claim.
"""
import json,sys,time,resource,struct
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import read_frames
from phase188_rule_packet import prepare
from phase194_joint_local import read_local,read_jml
from phase190_structural_direct import features
from phase165_joint_raw_grammar import blob
from role_capture_ppm import Packet
from joint_latent_parse import Limits,Arithmetic,RoleProvider,Refused
from latent_rule_provenance import Compiler,relevant_rules
from latent_static_rule_fee import query_caps
from partial_semantic_posterior_upper import Restricted,Panel
import partial_semantic_posterior_upper as partial
from typed_relational_iso import IsoClasses
from predictive_state_operations import Work,ticks
t=time.perf_counter();sec=float(sys.argv[1]);rec=int(sys.argv[2]);I0,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');I=tuple((r['source'],r['query'])for r in I0);old=Path('phase194_local_joint_direct.private.bin').read_bytes();jml,(S,key,n,R0,B)=read_local(old);p,g,M=read_jml(jml);P,D,R,Q,meta=prepare(I,None,sec,rec);R=tuple(relevant_rules(P,R,Q));answers=B.answers;bits=(128*len(I)).bit_length()+1;scale=1<<bits;W=Work(sys.maxsize,rec,sec);L=Limits(sys.maxsize,rec,sec)
oldprob=tuple(R0[int(features(S,s,q,W).get(key,0)>n)].prob(answers,y)for(s,q),y in zip(I,Y));physical=len(old)+sum(ticks(1/x,bits)[1]for x in oldprob)//(8*scale);C=Compiler(P,R,Q,L,physical-len(old));outer=lambda P:len(b'JSM1'+blob(old)+blob(P.wire())+blob(b''));caps=query_caps(C,answers,physical,outer);C=Compiler(P,R,Q,L,max(caps));required=8*(physical-max(caps)-len(old))*scale
oldledger=Path('phase170_ppm_byte.private.bin').read_bytes();RLI=Path('phase192_structured_local_ratio.private.bin').read_bytes();assert RLI[:4]==b'RLI1';N=struct.unpack_from('<Q',RLI,4)[0];assert len(RLI)==12+32*N;packet=Packet(I,p,oldledger,trusted=True);it=iter(packet);Ar=Arithmetic(L,packet.prec);e=0;known=0;missing=0;reason=None
def dy(n,e):return F(n<<e)if e>=0 else F(n,1<<(-e))
def denom(w,length):
 global e
 m=Ar.one
 for _ in range(len(w)+1):
  a,b,c,d=struct.unpack_from('<QqQq',RLI,12+32*e);m=Ar.mul(m,Ar.bound(dy(a,b),dy(c,d)));e+=1
 return Ar.div(m,Ar.number(length))
iso=IsoClasses(L);partial.response_key=iso.key
with Panel(answers,bits,L)as H:
 try:
  for i in range(len(I)):
   lower=()
   with Restricted(Ar,C)as T:
    for _ in (0,1):
     j,w,PL,PU,length=next(it);X=RoleProvider(M.snapshot(j));T.field(X,w,j,tuple(zip(PL,PU)),denom(w,length));del X;M.update(w,j)
    lower=T.finish(compile_proofs=False);known+=bool(lower)
   H.add(lower,Y[i],oldprob[i]);missing+=not lower
 except (Refused,MemoryError,RecursionError)as err:
  reason=str(err)
 # Fill all not-acquired frames with perfect unknown posterior,
 # using actual current old answer target, never omit from bound.
 for i in range(H.N,len(I)):H.add((),Y[i],oldprob[i]);missing+=1
 z=H.screen(required,len(I));u=z.pop('known_mass_sum');z.update(iso_tests=iso.tests,iso_merged=iso.merged,iso_fallback=iso.fallback,known_mass_mean=float(F(*u)/len(I)),raw_upper_bits=z['raw_upper_ticks']/scale,required_raw_bits=required/scale,relaxed_lower_bits=None if z['relaxed_lower_ticks'] is None else z['relaxed_lower_ticks']/scale,known_frames=known,unknown_frames=missing,acquisition_error=reason,events_checked=e,seconds=time.perf_counter()-t,peak_named=L.peak,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 # Only retained known masses and exact typed incidence graphs; no raw text.
 def rat(p):return [p.numerator,p.denominator]
 cache={'classes':[(i,G) for v in iso.buckets.values() for i,G in v],'panel_class_ids':[(k[1],i)for k,i in H.C.items()],'frames':[(list((i,rat(w))for i,w in f.weights),rat(f.old),f.target,f.count)for f in H.frames]}
 Path('phase207_iso_panel.private.json').write_text(json.dumps(cache))
iso.close();packet.close();Path('phase207_iso_partial_upper.json').write_text(json.dumps(z,indent=2));print(json.dumps(z))
