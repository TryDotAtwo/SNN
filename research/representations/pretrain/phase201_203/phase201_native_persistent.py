"""Native persistent descriptor TRAIN, same prior exact input law and RLI parity."""
import time,json,base64,sys,struct,resource,math
from pathlib import Path
from fractions import Fraction as F
from phase194_joint_local import read_jml
from role_capture_online import Frontier,model_named
from jmr_online import Limits,PPMConfig,Program
from native_positive_prefix import Lib,NativePPM,NativeField,compile_role,field_cap,box
from role_capture_state import role_state_wire
from native_descriptor_arena import open_arena
from joint_trained_state import encode,decode
name=sys.argv[1];sec=float(sys.argv[2]);t=time.perf_counter()
inp='prontoqa_train_inputs.jsonl' if name=='structured' else 'phase183_wikitext_inputs.private.jsonl'
cp=Path('phase192_'+name+'_local_local.private.bin').read_bytes();P,g,M=read_jml(cp);C=PPMConfig.read(P)
L=Limits(512*1024**2,2**22,sys.maxsize,sec);prog=Program(M.G,L);lib=Lib(Path('libnative_positive_prefix.so').resolve())
R=Path('phase192_'+name+'_local_ratio.private.bin').read_bytes();assert R[:4]==b'RLI1';N=struct.unpack_from('<Q',R,4)[0];assert len(R)==12+32*N
events=fields=nb=0;prep=runtime=verify=adapt=0.;rho=F(*g);raw_log=0.;max_desc=0;visits=0;reason=None
def dy(n,e):return F(n<<e)if e>=0 else F(n,1<<(-e))
def audit(lo,hi):
 global events,raw_log
 a,b,c,d=struct.unpack_from('<QqQq',R,12+32*events);l,h=dy(a,b),dy(c,d)
 if max(lo,l)>min(hi,h):raise ArithmeticError('native vs independent RLI interval disjoint: event '+str(events))
 x=(lo+hi)/2;raw_log+=math.log2(float((1-rho)+rho*x));events+=1
old=NativePPM(lib,C,L,physical_bytes=C.cap)
external=len(R)+len(cp)+prog.named
arena=open_arena(M,L,external+old.named+old.scratch)
try:
 for line in open(inp):
  q=json.loads(line)
  for j,key in enumerate(('source','query')):
   w=base64.b64decode(q[key],validate=True);tt=time.perf_counter();arena.set_external(external+old.named+old.scratch);D=arena.prepare(j,prog,C,F(1));prep+=time.perf_counter()-tt;max_desc=max(max_desc,D.full_descriptor_bytes)
   # field_cap expects resident excluding native old & scratch.
   arena.set_external(external)
   cap=field_cap(L,D,old,len(w),inverse=True,conditional=True)
   with D.open(lib,L,cap) as field:
    tt=time.perf_counter();z=field.feed(old,w,inverse=True,conditional=True);assert z['complete'],z['status'];_,stop=field.stop();runtime+=time.perf_counter()-tt;visits+=field.receipt()['ready_visits']
    tt=time.perf_counter();a,b=C.length[j]
    for p,Q in zip(z['inverse'],z['conditional']):
     pl,ph=box(p,L);ql,qh=box(Q,L);audit(pl*ql*F(a+b,b),ph*qh*F(a+b,b))
    audit(stop[0]*F(a+b,a),stop[1]*F(a+b,a));verify+=time.perf_counter()-tt
   del D,z,field;tt=time.perf_counter();arena.set_external(external+old.named+old.scratch);u=arena.commit(w,j);adapt+=time.perf_counter()-tt;assert u["owner_committed"];fields+=1;nb+=len(w)
   if not u["cache_valid"] or not u["continuation_admitted"]:raise RuntimeError(str(u))
except Exception as e:
 reason=type(e).__name__+': '+str(e)
out=dict(scope='actual native TRAIN input only, independent interval parity all byte+STOP events',name=name,fields=fields,bytes=nb,events=events,expected_events=N,complete=events==N and reason is None,reason=reason,descriptor_seconds=prep,native_feed_seconds=runtime,independent_comparison_seconds=verify,adapt_seconds=adapt,diagnostic_float_raw_gain=raw_log,max_descriptor_bytes=max_desc,native_ready_visits=visits,ppm=old.receipt(),arena=arena.receipt())
if out['complete']:
 L.at(0);p=old.wire();r=role_state_wire(M);assert r==Path('phase196_'+name+'_role_state.private.bin').read_bytes();out.update(ppm_state_bytes=len(p),role_state_bytes=len(r),input_initial_bytes=len(cp))
 if name=='structured':
  jc=Path('phase194_local_joint_direct.private.bin').read_bytes();z,receipt=encode(jc,M,old,fields//2,L);S=decode(z,L);assert S.old.wire()==p and role_state_wire(S.role)==r;Path('phase201_structured_trained_joint.private.bin').write_bytes(z);out.update(joint_state=receipt,joint_canonical_restore=True)
 else:
  Path('phase201_natural_ppm_state.private.bin').write_bytes(p)
old.close();out.update(seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase201_'+name+'_native.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
