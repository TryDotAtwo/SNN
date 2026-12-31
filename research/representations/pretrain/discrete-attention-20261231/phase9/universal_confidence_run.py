"""Frozen transfer: cpython /src/cpython/Doc/tutorial raw_parametric_retrieval_frozen.json
or shift raw_latent_scope_frozen.json. CPU reference used OPENBLAS_NUM_THREADS=1.
"""
import sys,math,time,json,base64,pathlib
from universal_confidence_eval import report,raw_profiles
def natural(root,cp):
 from raw_parametric_retrieval_run import train_docs,readpart
 from raw_parametric_retrieval_eval import bgorder
 from record_fold_deploy import unpack
 d=train_docs(root);ev=readpart(root,('inputoutput','fe9ca9ccb9c7e0d546fd907b6bff3463ebe030e1'))
 b,_=unpack(base64.b64decode(cp['bg_b64']));w=bytes.fromhex(cp['wires']['literal']);out={}
 for K,B in [(2,b),(4,bgorder(d,4))]:
  profiles=raw_profiles(ev,B,K,w);out[str(K)]={label:report([(p,None if label=='global' else s) for p,s in profiles]) for label in ('global','active_only_scope')}
 return out
def shift(cp):
 from raw_open_surface_guard_eval import transformed_groups,Program
 from raw_latent_scope_deploy import load
 bg,ops,sc,tick=load(base64.b64decode(cp['cps']['operand/2']));profiles=[];t=time.perf_counter()
 for g in transformed_groups():
  for h,y,k in g:
   native=Program(bg,ops,sc,tick);profiles.append(([math.exp(native.observe(x)['guard']) for x in h+y],None))
 spent=time.perf_counter()-t;return {'global':report(profiles),'profile_wall_s':spent}
if __name__=='__main__':
 a=sys.argv[1:];cp=json.loads(pathlib.Path(a[-1]).read_text())
 if a[0]=='cpython':r=natural(pathlib.Path(a[1]),cp)
 elif a[0]=='shift':r=shift(cp)
 else:raise ValueError('expected cpython or shift')
 print(json.dumps(r))
