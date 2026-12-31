from phase75_root_type_guard import *
from mixed_frame_phase73_score import h,avail
from time import perf_counter
import json,sys

def acquire():
 t=perf_counter();raw=Path('phase75_scan_fit.raw').read_bytes();J=json.load(open('phase75_scan_score_result.json'));assert h(raw)==J['source_sha'];r=max((r for r in J['rows']if r['arm'].startswith('weighted_')),key=lambda r:F(r['paid_exact'][0]));src=WeightedModel.read(Path('phase75_sync_'+r['arm']+'.head').read_bytes());B=Path('phase75_scan_ppm_copy.bin').read_bytes();M=WeightedModel(Model(B,b'\n',src.grammar.rules,tuple(r['gate'])),src.weights);assert h(M.wire())==r['sha'];mem=avail();budget=json.load(open('phase75_sync_acquisition.json'))['budget'];P=Inside(M.grammar.decoded,M.weights,mem,budget);S=Support(P);EA=EG=0;A=[]
 for i,c in captures(raw,ends(raw,b'\n'),1,0,1):
  if i>=len(raw)or not c[0]:continue
  x=c[0];z=P.node(x).total
  if not z:continue
  a,b=S.query(x);EA|=b;j=raw.find(b'\n',i);y=None;k=None;pre=False;v=0
  if j<0:y=raw[i:];k=(len(raw)-i,1);pre=True;v=P.prefix(x,y)
  elif j+1==len(raw):y=raw[i:j];k=(len(raw)-i,1);v=P.count(x,y)
  elif raw[j+1]==10:y=raw[i:j];k=(j+2-i,0);v=P.count(x,y)
  if v:a,b=S.query(x,y,pre);EG|=b
  A.append((i,x,y,pre,z,v,k))
 assert EG&~EA==0;F0=S.decode(EA&~EG);T,F1,types=quotient(F0,len(M.weights));Q=GuardedModel.read(GuardedModel(M,F0).wire());cp=Q.wire();g=Typed(P,Q.forbidden);V=[];mass=F(0);match=dead=0;ratio=F(0);strict=0
 for i,x,y,pre,z,v,k in A:
  z2=sum(g.query(x).values());v2=0 if y is None else sum(g.query(x,y,pre).values());assert v2==v and z2<=z and v2<=z2
  if not z2:dead+=1;continue
  W=Counter()
  if v2:W[k]=F(v2,z2);mass+=F(v2,z2);match+=1;strict+=F(v2,z2)>F(v,z)
  V.append((i,W))
 ns=ns_wire(V);Path('phase75_scan_type_guard.head').write_bytes(cp);Path('phase75_scan_type_guard.nsl').write_bytes(ns);O=dict(scope='source-only joint exact compatible derivation edge support; global default-allowed typed guards, no future equivalence or heldout',source_sha=h(raw),old=r,code_bytes=len(cp),sha=h(cp),ns_sha=h(ns),possible_edge_count=S.edge_count,source_edges=EA.bit_count(),compatible_edges=EG.bit_count(),forbidden_edges=(EA&~EG).bit_count(),guard_rows=len(F0),exact_column_types=types,rule_count=len(M.weights),active=len(V),matched=match,matched_mass=float(mass),removed_empty_launches=dead,strict_native_improvements=strict,numerator_preserved_all=True,denominator_nonincrease_all=True,support_calls=dict(S.calls),typed_calls=dict(g.calls),typed_named_bytes=g.named,seconds=perf_counter()-t);Path('phase75_scan_type_guard_acquisition.json').write_text(json.dumps(O,indent=2));print(O,flush=True)
def score():
 from mixed_frame_phase73_score import BatchPrepared,logR
 t=perf_counter();raw=Path('phase75_scan_fit.raw').read_bytes();O=json.load(open('phase75_scan_type_guard_acquisition.json'));assert h(raw)==O['source_sha'];cp=Path('phase75_scan_type_guard.head').read_bytes();Q=GuardedModel.read(cp);ns=Path('phase75_scan_type_guard.nsl').read_bytes();assert h(cp)==O['sha']and h(ns)==O['ns_sha'];D=json.load(open('phase75_scan_ppm_result.json'));b=D['base'];k=D['best'];mem=avail();budget=json.load(open('phase75_sync_acquisition.json'))['budget'];P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,b['depth'],b['capacity'],k['K'],k['a'],k['b'],mem,budget);u=perf_counter();r=P.score(ns,*Q.gate,len(cp)-len(Q.base),budget);P.close();iv=logR(r['relative_paid']);J=dict(scope='actual source code-paid typed guard score, not independent heldout',old=O['old'],bytes=len(cp),sha=h(cp),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),raw_gain_before_fee=list(map(float,[x+8*(len(cp)-len(Q.base))for x in iv])),accepted=iv[0]>F(O['old']['paid_exact'][1]),prepare_seconds=u-t,seconds=perf_counter()-t);Path('phase75_scan_type_guard_score.json').write_text(json.dumps(J,indent=2));print(J,flush=True)
if __name__=='__main__':(acquire if sys.argv[1]=='acquire'else score)()
