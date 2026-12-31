
import json,itertools
from math import prod
from phase72_edge_grounding import Descriptor,PathRecord,PathBank,Model,LCEModel,ExactCompare,compare_cancel
from phase72_grounding_source import GapBank,LexicalBank,GateBank,QuestionSource,GapEngine
from phase72_grounding_transport import Grounding,Transport,PointLaw
from phase72_path_core import eye
from phase72_edge_refinement import *
class IID:
 def __init__(self,D):self.D=set(D)
 def mass(self,w,k):
  if not set(w)<=self.D:return F(0)
  q=F(1,2*len(self.D))**len(w);return q/2 if k=='stop'else q
X0=IID(b'abc');B1=IID(b'xy');keys=(b'a',b'b',b'ab')
D=tuple(Descriptor(k,k,X0)for k in keys)
L=LexicalBank(tuple(sorted(keys)),((4,4,4),));G=GateBank(((1,3),),{});B=GapBank(1,tuple(b'abc'),(1,1,1),(1,1),L,G);Q=QuestionSource((B,),())
X=Grounding((1,),Transport(((1,1),)),(1,3),Q)
K=tuple(eye(2)[i^j]for i,j in itertools.product(range(2),repeat=2));R=((F(3,4),F(1,4)),(F(1,4),F(3,4)))
core=LCEModel(2,(F(1,2),F(1,2)),(F(1,2),F(1,2)),{},K,R);M=Model(X,core)
# Arbitrary observable finite cue state, no semantic relation label.
t0=tuple(int(c==97)for c in range(256));t1=(1,)*256
O,T=rank1_neutral((t0,t1),(-1,1),X.T.P[0],0,1)
assert contrast_ranks(X.T.P[0],O,T)==(1,1,2)and Observer.read(O.wire()).wire()==O.wire()
Y=RefinedGrounding(X,{0:(O,T)});assert Y.is_neutral()
M1=Model(Y,core);assert Model.read(M1.wire()).wire()==M1.wire()
E=(PointLaw(b'x'),PointLaw(b'y'))
records=(
 PathRecord((((b'a',),F(1,2)),((b'b',),F(1,4))),b'x',E,B1),
 PathRecord((((b'b',),F(1)),),b'y',E,B1),
 PathRecord((((b'a',b'b'),F(1,2)),((b'a',b'a'),F(1,4))),b'x',E,B1),
 PathRecord((),b'y',E,B1))
P=PathBank(D,records);A=P.evaluate(M);F0=P.evaluate(M1,True);assert A.mass==F0.mass and all(A.descriptors[k].p==v.p and A.descriptors[k].z==v.z for k,v in F0.descriptors.items())
C=collect(Y,F0);assert sum(C.observer[0].values())==sum(C.cpt[0].values())
M2,q,p=fit(M1,C);E2=P.evaluate(M2);cmp=ExactCompare()
assert all(A.descriptors[k].z==v.z for k,v in E2.descriptors.items())
assert compare_cancel(cmp,tuple((z,F(1))for z in E2.mass)+p,0,tuple((z,F(1))for z in A.mass)+q,0)>=0
# Exact latent-first terminal normalizer for actual stopped GapBank
# source, and conditioned event generator. Every positive state/type
# row proper; complete raw word mass matches Bayes formula.
m=Meter();H=terminal_gap(B,0,O,m);E0=GapEngine()
for s in range(O.S):
 for t in range(O.T):
  z=B.s*O.P[s][t]+sum(p*H[O.run(w,s)][t]for w,p in events(B,0))
  assert z==H[s][t]
for w in (b'',b'a',b'ab',b'b'):
 P0=E0.mass(B,w,'stop')[0]
 for t in range(O.T):
  if not H[0][t]:continue
  A0=[F(0)]*(len(w)+1);A0[0]=1
  for i in range(len(w)):
   s=O.run(w[:i])
   if not A0[i]:continue
   a,V=conditioned_row(B,0,O,H,s,t)
   for x,p0 in V:
    if w.startswith(x,i):A0[i+len(x)]+=A0[i]*p0
  s=O.run(w);z=F(0)
  if A0[-1]:
   a,_=conditioned_row(B,0,O,H,s,t);z=A0[-1]*a
  assert z==P0*O.P[s][t]/H[0][t]
paid=compare_cancel(cmp,q,len(M2.wire()),p,len(M.wire()))
print(json.dumps({'status':'PASS','rank_certificate':contrast_ranks(X.T.P[0],O,T),'old_wire':len(M.wire()),'refined_wire':len(M1.wire()),'fitted_wire':len(M2.wire()),'paid_Jensen_vs_original':paid,'actual_source_marginal':'unchanged','terminal_type_prior':list(map(str,H[0])),'terminal_work':dict(m.count),'observer_wire':len(O.wire()),'new_cpt_wire':len(T.wire())}))
