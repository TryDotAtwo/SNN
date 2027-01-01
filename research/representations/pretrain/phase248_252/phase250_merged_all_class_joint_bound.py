"""All actual key-feature pairs on the two strongest direct query
recipes. Full-source matched independent private-feature control,
class-map-relaxed probability upper, no learned class claims yet.
"""
import sys,time,json,base64,hashlib,resource,itertools
from pathlib import Path
from fractions import Fraction as F
from phase234_query_library import decode as decode_base
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code
from phase219_query_binding_bank import read as read_bank
from dynamic_clause_memory import Ref
from causal_join_emitter import View
from latent_join_keys import Problem,Feature,Panel
from jml_field_mass import field_masses
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WorkRefused
from phase233_causal_query_fit import fit_rate
from phase165_joint_raw_grammar import blob
from raw_lexical_odds import put,read_frames
from phase194_joint_local import read_local
from phase190_structural_direct import features
from phase234_query_library import wire as wire_query
from phase243_source_rate_certificate import bound
from partial_key_fractional_bound import panel_joint_uppers
from math import prod

def load():
 base=Path('phase234_causal_query_library.private.bin').read_bytes();old,bank,G,D,w=decode_base(base);pp,g,M=read_jml(Path('phase192_structured_local_local.private.bin').read_bytes());assert M.G.wire()==G.wire();s0=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);q0=read_bank(Path('phase219_query_binding_bank.private.bin').read_bytes(),G);s1=read_bank(Path('phase224_composed_bank.private.bin').read_bytes(),G);assert bank.ops[:len(s1.ops)]==s1.ops;src=tuple(range(len(s0.ops)))+tuple(range(len(q0.ops),len(s1.ops)));return base,bank,G,D,w,pp,g,src

def current(V,D,w,q,bx):
 lo,hi=bx;a=w[0]*lo;b=w[0]*hi
 for x,v in zip(D,w[1:]):
  n,h,_=x.counts(V,q)
  if n:a+=v*F(h,n);b+=v*F(h,n)
  else:a+=v*lo;b+=v*hi
 return a/sum(w),b/sum(w)

def direct_ratios(P):
 A=[]
 for f in P.frames:
  n=prod(sum(v[0]for v in R.values())for R in f.roles);h=sum(prod(sum(v[j]for v in R.values())for R in f.roles)for j in range(1,f.k));assert 0<=h<=n;A.append(P.ratio(f,n,h,fallback='current'))
 return A

def direct_wire(base,G,recipe,rate):return b'JQD1'+blob(base)+blob(recipe.wire(G))+put(rate.numerator)+put(rate.denominator)

def run(sec,records):
 t=time.perf_counter();inp=Path('prontoqa_train_inputs.jsonl');I,Y=read_frames(str(inp),'prontoqa_train_answers.jsonl');X=tuple((r['source'],r['query'])for r in I);base,bank,G,D,w,pp,g,src=load();old,_,_,_,_=decode_base(base);_,(S0,key,n0,rows,B0)=read_local(old);A0=B0.answers;Q=tuple(field_masses(X,pp,F(*g),Path('phase170_ppm_byte.private.bin').read_bytes(),Path('phase192_structured_local_ratio.private.bin').read_bytes(),trusted=True,select=(1,)));assert len(Y)==len(Q)==len(X) and all(i==k and j==1 for k,(i,j,v) in enumerate(Q));bits=24;S=1<<bits;W=Work(sys.maxsize,records,sec);L=Limits(sys.maxsize,records,sec);source=hashlib.sha256(inp.read_bytes()).hexdigest();oldtok=hashlib.sha256(base).hexdigest();out=[];done=0;reason=None
 from role_capture_prefix import r32
 from jml_field_mass import endpoint
 P=[];K=[]
 for k,x in enumerate(D):
  for ids in itertools.product(src,repeat=len(x.atoms)):
   F0=tuple(Feature(i,Ref.call(i,Ref.completed(0,1)))for i in ids);P.append(Problem(G,bank,x,F0));K.append((k,ids))
 A=[[]for x in P];U=[0]*len(P);cells=[0]*len(P);done_frames=0
 try:
  for (s,q),y,(_,j,bx) in zip(X,Y,Q):
   by=rows[int(features(S0,s,q,W).get(key,0)>n0)].prob(A0,y)
   with View(G,bank,((0,s),),1,L,cache_cells=records)as V:
    cur=current(V,D,w,q,bx)
    for k,P0 in enumerate(P):
     H=Panel(P0,L,W,bits,source,oldtok)
     try:
      H.add(V,q,bx,cur,object());H.seal(1);[(mult,hi,mandatory,hit)]=tuple(panel_joint_uppers(H,((by,by),),fallback='original',resolution=None,owner_certified=True));assert mult==1;U[k]+=bool(mandatory);cells[k]+=len(H.post)
      A[k].append(r32(hi,hi)if hi else (0,0,0,0));W.charge(1,records=4*len(P)*(done_frames+1),kind='actual streamed directed ratio rows')
     finally:H.close()
   done_frames+=1
   if done_frames%100==0:print('joint all-class stream',done_frames,len(P),round(time.perf_counter()-t,2),flush=True)
  for k,(P0,(j,ids)) in enumerate(zip(P,K)):
   R=tuple((endpoint(c,d),endpoint(c,d))if a else (F(0),F(0)) for a,b,c,d in A[k]);x0=P0.direct();assert x0.arity<128 and all(len(a.columns)<128 for a in x0.atoms)
   # Actual merged JQG2: old primitive relative weights force integer
   # scale≥1, new weight≥1; bank cannot shrink, added key columns
   # cannot shorten existing one-byte variables, head payload≥0.
   fee0=8*(len(wire_query(old,bank,G,D+(x0,),w+(1,)))-len(base))*S;z=fit_rate(R,bits);v=min(a[3]for a in z)-fee0
   refined=None
   if v>0:
    u,n,rr=bound(R,bits,fee0);v=min(v,u);refined=dict(iterations=n,reason=rr)
   out.append(dict(recipe=j,features=list(ids),summed_actual_cells=cells[k],mandatory_active_frames=U[k],perfect_joint_all_class_paid_upper=v/S,physical_min_fee_bits=fee0/S,refined=refined));done+=1
 except (Refused,WorkRefused,MemoryError,RecursionError)as e:reason=str(e)
 return dict(scope='actual TRAIN all 32 source feature pairs, mandatory same-cell equality blocks and optional chord relaxed per frame; arbitrary class map and ideal answer, one shared merged JQG2 rate original empty fallback, conservative full physical code lower; no TEST',frames=done_frames,expected_frames=len(X),feature_families=done,expected=sum(len(src)**len(x.atoms)for x in D),complete=done_frames==len(X) and all(len(a)==len(X) for a in A) and done==sum(len(src)**len(x.atoms)for x in D)and reason is None,reason=reason,families=out,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 r=run(float(sys.argv[1]),int(sys.argv[2]));Path('phase250_merged_all_class_joint_bound.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items()if k!='families'}))
