"""Evaluate only AFTER frozen preregistered approval. One independent region, raw bytes unmodified.
No parameters, front, confidence or acceptance threshold are chosen using this file. Evaluation routine
can check frozen scalar next probs vs full law; no role/target labels passed to model.
"""
from tz_src import fetch,TEST
from tz_deploy import Model
import zlib,math,time,resource,hashlib,json
def run(wires,docs,meta):
 out={};seen={}
 for name,w in wires.items():
  if w in seen:out[name]=dict(out[seen[w]],same_wire_as=seen[w]);continue
  seen[w]=name;m=Model(w);rows=[];t=time.monotonic()
  for d in docs:
   m.reset();R=[];V=[];B=[];gain=[];norm=0;mp=0;mv=0
   for i,c in enumerate(d):
    was=m.acting()[1][0] is not None
    if i<12:
     p=m.vec();norm=max(norm,abs(math.fsum(p)-1.));r,q,b=m.step(c);assert abs(r-p[c])<3e-13
    else:r,q,b=m.step(c)
    R.append(-math.log(r));V.append(-math.log(q));B.append(-math.log(b))
    if was:gain.append(math.log(r/q))
    mp=max(mp,len(m.payloads));mv=max(mv,len(m.latest))
   nll=math.fsum(R);rows.append(dict(n=len(d),nll=nll,bpb=nll/(len(d)*math.log(2)),lex_nll=math.fsum(V),base_nll=math.fsum(B),object_active_gain=math.fsum(gain),activated_byte_steps=m.obj_emits,reentries=m.revisits,registered_handle_changes=m.acq,writes=m.writes,peak_object_slots=mp,peak_lexical_slots=mv,raw_model_bytes=len(w),finite_vector_normalization_error=norm,wire_sha=hashlib.sha256(w).hexdigest()))
  out[name]=dict(rows=rows,arm_wall_s=time.monotonic()-t)
 return dict(source=meta,arms=out,zlib_bytes=[len(zlib.compress(d,9)) for d in docs],peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('wirefile');p.add_argument('--authorized-once',action='store_true');args=p.parse_args()
 if not args.authorized_once:raise SystemExit('sealed until explicit once-only authorization')
 with open(args.wirefile) as stream:w={k:bytes.fromhex(v) for k,v in json.load(stream).items()}
 D,m=fetch(TEST);print(json.dumps(run(w,D,m),indent=2))
