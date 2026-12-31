
import json,itertools
from math import prod
from phase72_edge_grounding import *
from phase72_grounding_source import GapBank,LexicalBank,GateBank,QuestionSource
from phase72_grounding_transport import PointLaw,neutral_split
from phase72_path_core import eye
class IID:
 def __init__(self,D):self.D=set(D)
 def mass(self,w,k):
  if not set(w)<=self.D:return F(0)
  q=F(1,2*len(self.D))**len(w);return q/2 if k=='stop'else q
B0=IID(b'abc');B1=IID(b'xy');keys=(b'a',b'b',b'ab')
D=tuple(Descriptor(k,k,B0)for k in keys)
L=LexicalBank(tuple(sorted(keys)),((4,4,4),));G=GateBank(((1,3),),{});Q=QuestionSource((GapBank(1,tuple(b'abc'),(1,1,1),(1,1),L,G),),())
X=Grounding((1,),Transport(((1,1),)),(1,3),Q)
K=tuple(eye(2)[i^j]for i,j in itertools.product(range(2),repeat=2));R=((F(3,4),F(1,4)),(F(1,4),F(3,4)))
core=LCEModel(2,(F(1,2),F(1,2)),(F(1,2),F(1,2)),{},K,R);M=Model(X,core);assert Model.read(M.wire()).wire()==M.wire()
E=(PointLaw(b'x'),PointLaw(b'y'))
records=(
 PathRecord((( (b'a',),F(1,2)),((b'b',),F(1,4))),b'x',E,B1),
 PathRecord((((b'b',),F(1)),),b'y',E,B1),
 PathRecord((((b'a',b'b'),F(1,2)),((b'a',b'a'),F(1,4))),b'x',E,B1),
 PathRecord((),b'y',E,B1))
B=PathBank(D,records);A=B.evaluate(M,True,True);cmp=ExactCompare()
# Independent-per-use path reference, including repeated descriptor
# traversals and raw reserve. No gold path/semantic labels.
C=Counter();Z=[]
for r,z0 in zip(records,A.mass):
 z=(1-r.weight)*r.reserve.mass(r.answer,'stop');V=Counter()
 for p,w in r.paths:
  for h in itertools.product(range(2),repeat=len(p)):
   s=h[0]
   for v in h[1:]:s^=v
   q=w*prod(A.descriptors[k].p[v]for k,v in zip(p,h))*sum(R[s][i]*e.mass(r.answer,'stop')for i,e in enumerate(r.emitters))
   z+=q
   for k,v in zip(p,h):V[k,v]+=q
 assert z==z0;Z.append(z)
 for k,n in V.items():C[k]+=n/z
for k,r in A.gradients.items():
 assert tuple(A.descriptors[k].p[v]*x for v,x in enumerate(r))==tuple(C[k,v]for v in range(2))
F0=collect(X,A.descriptors,A.gradients);assert sum(F0.source.prior.values())==sum(C.values())==sum(n for z,n in F0.normalizers.values())
# Neutral lexical transport split, same entire path law and every
# descriptor semantic prior, marked source credit exact vs fresh.
Y,C1=neutral_split(X,0,(1,0),F0.source);N=Model(Y,core);B0a=B.evaluate(N,True)
assert A.mass==B0a.mass and all(B0a.descriptors[k].p==v.p and B0a.descriptors[k].z==v.z for k,v in A.descriptors.items())
C2=collect(Y,B0a.descriptors,B0a.gradients,marked=False)
assert C1.prior==C2.source.prior and C1.cpt==C2.source.cpt and C1.mode==C2.source.mode and C1.op==C2.source.op
for k,a in C1.gap.items():
 b=C2.source.gap[k];assert all(getattr(a,x)==getattr(b,x)for x in ('lex','gate','base','stop'))
V=EdgeCounts(C1,F0.normalizers,F0.descriptors);P=[]
for q in conditional_proposals(Y,V):
 N1=Model(q.ground,core);z=B.evaluate(N1);assert compare_cancel(cmp,terms(z)+q.denominator,0,terms(B0a)+q.numerator,0)>=0
 P.append((q,N1,z))
S,p=conditional_fit(N,V);E1=B.evaluate(S);assert compare_cancel(cmp,terms(E1),len(S.wire()),terms(B0a),len(N.wire()))>=0
S0=split_search(M,F0);assert S0.status.startswith('complete')
# Actual full path CPT candidate polynomial compiler, 3x3 row menu,
# same source/core. Exact conditional raw score vs direct provider.
menus=(((1,0),(0,1),(1,1)),)*Y.T.U
best,Z0,SC,W=symbolic_cpt(B,N,B0a,menus,1000);assert Z0.status=='complete'
Ebest=B.evaluate(best)
for rr in itertools.product(*menus):
 T=Model(Grounding(Y.prior,Transport(rr),Y.modes,Y.source),core);r=B.evaluate(T)
 assert compare_cancel(cmp,terms(Ebest),len(best.wire()),terms(r),len(T.wire()))>=0
# Exact denominator correction when semantic answer invariant:
# lexical source can compress descriptors but no answer gain at all.
core0=LCEModel(2,core.B,core.E0,{},K,((F(1,2),F(1,2)),)*2);M0=Model(X,core0);D0=B.evaluate(M0,True);C0=collect(X,D0.descriptors,D0.gradients)
T0,Qn,Qo=fit(X,C0.source,return_terms=True);D1=B.evaluate(Model(T0,core0));assert D0.mass==D1.mass
old,new=normalizer_terms(T0,C0)
assert compare_cancel(cmp,Qn+old,0,Qo+new,0)<=0
# Persistent edge posterior correction: used indicator vs per-use.
p=(F(1,3),F(2,3));a=(F(3,4),F(1,4));g=F(1,2);b=F(1,3)
z=(1-g)*b+g*sum(x*y for x,y in zip(p,a));used=tuple(g*x*y/z for x,y in zip(p,a))
assert persistent_unused(p,used)==tuple(x*((1-g)*b+g*y)/z for x,y in zip(p,a))
assert sum(persistent_unused(p,tuple(x/2 for x in used),birth_mass=F(1,2)))==F(1,2)
try:persistent_unused(p,(F(2),F(0)));raise AssertionError('multiplicity accepted')
except ValueError:pass
print(json.dumps({'status':'PASS','actual_model_wire':len(M.wire()),'temporary_derived_bank_wire':A.derived_bytes,'raw_records':len(records),'expected_edge_draws':str(sum(C.values())),'neutral_wire':len(N.wire()),'conditional_fit_wire':len(S.wire()),'neutral_split_search':{'checked':S0.checked,'key':S0.proposal.key,'wire':len(S0.best.wire())},'cpt_symbolic':{'nodes':Z0.nodes,'leaves':Z0.leaves,'pruned':Z0.pruned,'circuit_nodes':len(SC.nodes),'best_wire':len(best.wire()),'compile_work':W},'raw_descriptor_naive_Q_sign':compare_cancel(cmp,Qn,0,Qo,0),'corrected_conditional_Q_sign':compare_cancel(cmp,Qn+old,0,Qo+new,0),'semantic_invariant':'exact'}))
