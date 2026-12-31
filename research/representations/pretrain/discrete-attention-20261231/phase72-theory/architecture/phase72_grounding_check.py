
import itertools,json
from dm_math_phase69_schema import Grammar
from dm_math_phase69_polynomial import Poly
from dm_math_phase69_model import Model as DModel
from dm_math_phase69_lexical import Leaf
from phase72_grounding_source import *
from phase72_grounding_transport import *
from phase72_grounding_cpt_search import search as cpt_search,Obs,paid_terms,codec_lower,independent_search,design_rank
D=tuple(b'XY');N=NumSource(D,45,46,(1,1),(3,1),(1,2),(3,1),(1,2))
A=tuple(sorted(b'ab?-.c'));L=LexicalBank(tuple(sorted((b'a',b'ab',b'b',b'?'))),((4,4,4,4),))
G=GateBank(((1,3),),{});B=GapBank(1,A,(1,)*len(A),(1,1),L,G);Q=QuestionSource((B,B,B),(N,N))
assert NumSource.read(N.wire()).wire()==N.wire() and GapBank.read(B.wire()).wire()==B.wire() and QuestionSource.read(Q.wire()).wire()==Q.wire()
E=GapEngine();alpha=tuple(sorted(set(A)|set(D)|{45,46}))
for q in (b'',b'a-X'):
 C=QuestionChart(Q,q,E,True,False)
 p=sum((QuestionChart(Q,q+bytes([c]),E,True,False).prefix[0]for c in alpha),F(0))
 assert C.prefix[0]==C.stop[0]+p
# Ambiguous sign ownership handled by sum all complete block splits.
w=b'a-X?Y';C=QuestionChart(Q,w,E,True,True);z=F(0);nonzero=0
for S in itertools.combinations_with_replacement(range(len(w)+1),len(Q.blocks)-1):
 K=(0,)+S+(len(w),);p=F(1)
 for i,g in enumerate(Q.blocks):
  s=w[K[i]:K[i+1]];p*=E.mass(g,s,'stop')[0]if isinstance(g,GapBank)else g.mass(s)
 if p:nonzero+=1;z+=p
assert C.stop[0]==z and nonzero>=2
# Actual source-only Phase69 renderer adapter on invented CP, no raw
# data/checkpoint reads. Opaque ops x or y with distinct answers.
gr=Grammar(D,45,46,0);ops=tuple(sorted((Poly(((1,0,F(1)),)).wire(),Poly(((0,1,F(1)),)).wire())))
dm=DModel(b'',gr,2,(0,1),False,ops,b'\1'+Leaf(0).wire(),(1,3));ad=DMAdapter(dm)
class IID:
 def __init__(self,D):self.D=set(D)
 def mass(self,w,k):
  if not set(w)<=self.D:return F(0)
  q=F(1,2*len(self.D))**len(w);return q/2 if k=='stop'else q
qb=IID(tuple(x for x in range(256)if x!=10));ab=IID((88,89,45,46))
raw=((b'aX?Y',b'X'),(b'bX?Y',b'Y'))
records=tuple(Record(q,a,qb,ad.laws(q,ab))for q,a in raw)
M=Grounding((1,),Transport(((1,1),)),(1,3),Q);assert Grounding.read(M.wire()).wire()==M.wire()
for r in records:
 assert ad.words(r.q)==tuple(dm.render(op.predict(dm.val(gr.question(r.q)[1]),dm.val(gr.question(r.q)[2])))for op in dm.decoded_ops)
 assert len(set(ad.words(r.q)))==2
C0,V=collect(M,records,E,marked=True);assert sum(C0.prior.values())==len(records)and sum(C0.op.values())==len(records)
S,C1=neutral_split(M,0,(1,0),C0);C2,V2=collect(S,records,marked=False)
assert [(x.q,x.joint)for x in V]==[(x.q,x.joint)for x in V2]
assert C1.prior==C2.prior and C1.cpt==C2.cpt and C1.mode==C2.mode and C1.op==C2.op and C1.num==C2.num
assert set(C1.gap)==set(C2.gap)
for k in C1.gap:
 a,b=C1.gap[k],C2.gap[k];assert all(getattr(a,x)==getattr(b,x)for x in ('lex','gate','base','stop'))
Y=fit(S,C1);W=tuple(Y.evidence(r)for r in records);assert paired_compare(W,len(Y.wire()),V2,len(S.wire()))>=0
R=split_search(M,C0);assert R.status.startswith('complete')
# Shared recovery vs independent semantic control: same q source,
# changing C only never changes q marginal; exact conditional score.
T=Y.T;O=[]
for r in records:
 p=Y.posterior(r.q,r.base_q)[1];O.append(Obs(p,tuple(x.mass(r.a,'stop')for x in r.answers)))
menus=tuple(((1,0),(0,1),(1,1),(2,1),(1,2))for _ in range(T.U));Z=cpt_search(T,O,menus,100)
assert Z.status=='complete';cmp=ExactCompare()
for rr in itertools.product(*menus):
 X=Transport(rr);assert Transport.read(X.wire()).wire()==X.wire()
 assert codec_lower(tuple((primitive(r),)for r in rr))<=len(X.wire())
 assert compare_cancel(cmp,paid_terms(Z.best,O),len(Z.best.wire()),paid_terms(X,O),len(X.wire()))>=0
I=independent_search(T,O,menus[0],100);assert I is not None
J=Grounding(Y.prior,I,Y.modes,Y.source);F0=tuple(J.evidence(r)for r in records)
assert all(a.q==b.q for a,b in zip(W,F0))
assert paired_compare(W,len(Y.wire()),F0,len(J.wire()),False)==paired_compare(W,len(Y.wire()),F0,len(J.wire()),True)
# Genuine unseen/unsupported wording: all typed q likelihood zero,
# proper common fallback gives learned prior semantic marginal; no op
# truth claim. Parser unavailable missing mass to ordinary base.
q=b'z';p=Y.posterior(q,qb);assert p[2]==Y.T.marginal(Y.pi)
assert ad.offers(q,p[2])==({},F(1))
probes=[]
for r in records:
 p=Y.posterior(r.q,r.base_q)[1]
 for a in (b'X',b'Y'):probes.append((p,tuple(x.mass(a,'stop')for x in r.answers)))
rank=design_rank(probes,T.U,T.V)
print(json.dumps({'status':'PASS','raw_segmentation_nonzero':nonzero,'source_wire':len(Q.wire()),'old_joint_wire':len(M.wire()),'neutral_split_wire':len(S.wire()),'fitted_split_wire':len(Y.wire()),'neutral_reuse':'exact all counts','lexical_rows_old':L.rows,'lexical_rows_new':Y.source.gaps[0].lex.rows if Y.source else None,'raw_joint_ratio':str(prod(x.joint for x in W)/prod(x.joint for x in V)),'conditional_ratio':str((prod(x.joint/x.q for x in W))/(prod(x.joint/x.q for x in V))),'split_search':{'checked':R.checked,'key':R.key,'wire':len(R.best.wire())},'cpt_search':{'nodes':Z.nodes,'leaves':Z.leaves,'pruned':Z.pruned,'wire':len(Z.best.wire()),'independent_wire':len(I.wire()),'design_rank':rank},'fallback':'prior exact'}))
