"""Constructed-only master→actual WMP/lexical provider ABI integration.
No FIT/heldout source loaded. Actual frozen component code only, not refit.
"""
import sys,time,json,hashlib,collections
from pathlib import Path
from fractions import Fraction as F
from operator_master import Master,Program,make_anchor
from operator_price import Event,evaluate_reward,reward_extremes
from operator_flow import joint_reward_interval
import pretrain_architecture_common_column_20261231 as C
import pretrain_architecture_effect_synthesis_20261231 as S
ROOT=Path('/workspace/scratch/d8164a286e1c');sys.path.insert(0,str(ROOT))
from multiworld_role_deploy import load
from multiworld_role_learner import descriptor
HERE=Path(__file__).parent
def run():
 st=time.perf_counter();raw=(HERE/'decision_wmp.bin').read_bytes();assert hashlib.sha256(raw).hexdigest()=='352624aee9a499ec6fb6e4811619cbe62b770f7b51308dbaeb2923d385a12e93'
 M=load(raw);B=C.markov_source(M.B);native=[j for j,p in enumerate(M.P)if p[0]!='L'][:2];assert len(native)==2
 # Invented input-only fixture, fixed before looking at component outcomes.
 X=(b'count a',b'name\tcount\na\t2\nb\t3\nc\t4\n');Y=(b'count b',b'name\tcount\na\t5\nb\t7\nc\t9\n')
 G={}
 def native_source(ctx,j,noise=True):
  if ctx not in G:G[ctx]=M.world(*ctx)
  S,z=C.finite_source(G[ctx][j]);assert z==1
  return C.mixture_source((S,B),(F(M.noise,256),F(256-M.noise,256)))if noise else S
 a=C.CandidateABI('base',0,lambda ctx:B)
 n0=C.CandidateABI('native0',len(descriptor(M.P[native[0]]))+2,lambda ctx:native_source(ctx,native[0]))
 n1=C.CandidateABI('native1',len(descriptor(M.P[native[1]]))+2,lambda ctx:native_source(ctx,native[1]))
 # Actual frozen native finite law + proper infinite lexical source, fresh
 # shared all-different group; constructed structural provider, no fit.
 def parts(ctx):
  S=native_source(ctx,native[0],False)
  Z=C.L.Source((F(1),),(F(1,2),),(((97,0,F(1,4)),(98,0,F(1,4))),))
  A=C.identity();T=C.Transform(0,(tuple((0,bytes([x]))for x in range(256)),),(b'!',));pred=C.Predicate(0,((1,)*256,(0,)*256),frozenset({1}))
  N=(C.Node(((0,0),),(C.Case(F(0),(C.Edge(1,F(1),(C.Use(1),b':',C.Use(0,1))),)),
                        C.Case(F(0),(C.Edge(1,F(1),(C.Use(0),b'=',C.Use(1),C.Use(0,1))),)))),
     C.Node((),(C.Case(F(1),()),)))
  P=C.Program((0,1),(C.Group((0,1),True),),N,2,1)
  return (S,Z),P,(A,T),(pred,)
 def hybrid(ctx):
  a,b,c,d=parts(ctx);return C.Column(a,b,c,d)
 # Hybrid fee=0 is an explicitly conservative relaxation lower, not wire claim.
 h=C.CandidateABI('hybrid-source',0,hybrid)
 hb=C.CandidateABI('hybrid-bounded',0,hybrid,limits={'enumeration_budget':16})
 plus0=Event('prefix',b'a:');minus0=Event('prefix',b'2');plus1=Event('stop',b'a:5!');minus1=Event('stop',b'5')
 M0=[(0,X,plus0,minus0),(0,X,Event('stop',b'a:2!'),Event('stop',b'2')),(1,Y,plus1,minus1)]
 # Valid artificial anchor law p(target)=half actual base reference, not
 # claiming anchor is an old trained model; this only probes algebra/API.
 E=[]
 for ctx,y in ((X,b'a:2!'),(Y,b'a:5!')):
  p=a.mass(ctx,Event('stop',y));assert p>0;E.append((ctx,y,p/2,p,1))
 A0=make_anchor(E);assert A0 and A0.verify()
 spec=Master(4,[1,1],M0,[A0],private_cap=F(12),base=('base',1))
 wrap=lambda c:Program(c.name,F(c.fee),c.mass)
 d,cols,meta=spec.proposal([wrap(a),wrap(n0)]);assert d.z_valid()
 R,eta=spec.reward(d);by=collections.defaultdict(dict)
 for (ctx,e),p in R.items():by[ctx][e.kind,e.raw]=p
 bounds=reward_extremes(R)[:2];result=[];events=0
 for cand in (n1,h):
  p=F(0);tm=time.perf_counter()
  for ctx,E in by.items():
   v=cand.signed(ctx,E);assert v['status']=='exact';p+=v['reward'];events+=len(E)
  score=p-eta*F(cand.fee)/spec.D-d.nu
  lo,hi=evaluate_reward(R,cand.mass,cand.fee,eta,spec.D,d.nu,bounds)
  q=d.reduced(spec.column(wrap(cand)));assert lo==hi==q==score
  result.append(dict(name=cand.name,exact_reward=str(p),reduced_price=str(score),fee_lower=cand.fee,wall=time.perf_counter()-tm))
 p0=F(0);p1=F(0);B0={}
 for ctx,E in by.items():
  v=hb.signed(ctx,E);assert v['status']in('exact','bounded')
  z=(v['reward'],v['reward'])if v['status']=='exact'else v['reward_interval'];p0+=z[0];p1+=z[1]
 for ctx,e in R:
  v=hb.mass(ctx,e);B0[ctx,e]=(v,v)if not isinstance(v,(tuple,list))else tuple(v)
 J=joint_reward_interval(R,B0,witness=True);assert J is not None
 q=F(result[-1]['exact_reward']);assert p0<=q<=p1 and J['lower']<=q<=J['upper']
 a1=max(p0,J['lower']);b1=min(p1,J['upper']);assert a1<=q<=b1
 # Universal pricing upper before any missing law evaluation, true known
 # dual and context-grouped signed mass; no actual program optimizer claim.
 U,rho=spec.restrict_upper(d,cols,bounds[1],missing_min_fee=0)
 # Exact actual dual signed reward passed unchanged to independently implemented
 # effect-monoid program synthesis. Fixed skeleton/slots, no real data.
 T=S.Template(0,(tuple((0,0 if x==97 else 1 if x==98 else S.COPY)for x in range(256)),),(b'!',),2)
 contexts=[]
 for ctx,E1 in by.items():
  sources,P,ops,pred=parts(ctx);contexts.append(S.Context(sources,P,(ops[0],None),pred,E1))
 st2=time.perf_counter();opt=S.synthesize(T,contexts,eta/spec.D);synthwall=time.perf_counter()-st2
 assert opt['status']=='optimal_declared'and opt['best'] is not None and opt['score']==opt['upper']
 words=opt['best'];fee=len(T.wire(words));assert S.unpack_template(T.wire(words))==(T,words)
 def learned(ctx):
  sources,P,ops,pred=parts(ctx);return C.Column(sources,P,(ops[0],T.materialize(words)),pred)
 cand=C.CandidateABI('synthesized-hybrid',fee,learned);r=spec.price(d,wrap(cand));assert r[0]==r[1]==opt['score']-d.nu
 assert r[1]<=rho
 synthesis=dict(status=opt['status'],best_chunks_hex=[w.hex()for w in words],private_transform_bytes=fee,eta_over_D=str(eta/spec.D),exact_reduced_price=str(r[0]),stats=opt['stats'],wall=synthwall)
 print(json.dumps(dict(scope='constructed integration of actual frozen WMP provider, no corpus/refit/quality',cp_sha=hashlib.sha256(raw).hexdigest(),contexts=2,
  known_columns=2,actual_native_indices=native,master=meta,reward_events=len(R),checked_signed_events=events,private_fee_lower_units='wire bytes; hybrid fee0 conservative lower only',
  columns=result,hybrid_omitted_signed_interval=[str(p0),str(p1)],hybrid_joint_flow_interval=[str(J['lower']),str(J['upper'])],hybrid_intersection=[str(a1),str(b1)],
  universal_max_raw_reward=str(bounds[1]),universal_reduced_upper=str(rho),global_relaxed_objective_upper=str(U),synthesis=synthesis,wall=time.perf_counter()-st),default=str),flush=True)
if __name__=='__main__':run()

