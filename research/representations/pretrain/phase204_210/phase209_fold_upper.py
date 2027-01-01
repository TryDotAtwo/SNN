"""Exact all-feasible-rule-response coarsening of private retained
anonymous incidence structures and known posterior lower masses.
Never reparses raw source; input-only source proposal reconstructed once.
"""
import json,base64,sys,time,resource
from pathlib import Path
from fractions import Fraction as F
from causal_native_package import u
from phase188_rule_packet import prepare
from phase194_joint_local import read_local
from phase165_joint_raw_grammar import blob
from latent_rule_provenance import Compiler,relevant_rules
from latent_static_rule_fee import query_caps
from joint_latent_parse import Limits,Refused
from partial_semantic_posterior_upper import Panel,no_literals_boolean
from typed_relational_iso import IsoClasses
from typed_endomorphism_fold import fold
from separable_relaxation import optimum_rows
t=time.perf_counter();sec=float(sys.argv[1]);rec=int(sys.argv[2]);I=tuple((base64.b64decode(z['source']),base64.b64decode(z['query']))for z in map(json.loads,open('prontoqa_train_inputs.jsonl')));P,D,R,Q,meta=prepare(I,None,sec,rec);R=tuple(relevant_rules(P,R,Q));old=Path('phase194_local_joint_direct.private.bin').read_bytes();_,(_,_,_,_,B)=read_local(old);answers=B.answers;q0=json.load(open('phase204_static_fee.json'));physical=q0['absolute_cap'];L=Limits(sys.maxsize,rec,sec);C=Compiler(P,R,Q,L,physical-len(old));caps=query_caps(C,answers,physical,lambda P:len(b'JSM1'+blob(old)+blob(P.wire())+blob(b'')));C=Compiler(P,R,Q,L,max(caps));assert no_literals_boolean(C)
cache=json.load(open('phase207_iso_panel.private.json'));report0=json.load(open('phase207_iso_partial_upper.json'));bits=report0['bits'];scale=1<<bits;required=report0['required_raw_ticks'];representatives=dict(cache['classes']);group={};done=0;reason=None
def DB(G):
 colors,A=G;D=[set()for s in P.sigs]
 for i,c in enumerate(colors):
    if c[0]!=1:continue
    _,pred,k=c;V=[None]*k
    for j in A[i]:
      typ,p,col=colors[j];assert typ==2 and p==pred;v=tuple(v for v in A[j]if colors[v][0]==0);assert len(v)==1;V[col]=u(v[0])
    assert all(v is not None for v in V);D[pred].add(tuple(V))
 return tuple(frozenset(x)for x in D)
iso=IsoClasses(L);folds=0;tests=0
for cid,i in cache['panel_class_ids']:
 group[i]=('prior-iso',cid)
 if cid not in representatives:continue
 try:
  d,n,k=fold(C,DB(representatives[cid]),L);folds+=n;tests+=k;group[i]=iso.key(C,d);done+=1
 except (Refused,MemoryError,RecursionError)as e:reason=str(e);break
iso.close()
# Drop proof compiler resources before scoring retained exact class masses.
L2=Limits(sys.maxsize,rec,60)
with Panel(answers,bits,L2)as H:
 sentinel=b''
 while sentinel in answers:sentinel+=b'\0'
 for W,p,j,n in cache['frames']:
  D={}
  for i,x in W:
   k=group.get(i,('prior-panel',i));D[k]=D.get(k,F(0))+F(*x)
  y=answers[j-1]if j>0 else sentinel;H.add(D.items(),y,F(*p),n)
 rows,ok=optimum_rows(H);lo,hi,_,_=H.bound(rows);out=dict(scope='exact certified typed retraction and colored iso, partial-posterior all-rate upper',complete_frames=H.N,classes=len(H.C),known_mass_mean=float(H.known/H.N),previous_classes=report0['classes'],folded_classes=done,strict_vertex_folds=folds,fold_tests=tests,proof_reason=reason,raw_upper_bits=hi/scale,required_raw_bits=required/scale,relaxed_lower_bits=lo/scale,hard_excluded=hi<=required,relaxation_cannot_exclude=lo>required,numeric_success=ok,seconds=time.perf_counter()-t,peak_named=L.peak,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
Path('phase209_fold_upper.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
