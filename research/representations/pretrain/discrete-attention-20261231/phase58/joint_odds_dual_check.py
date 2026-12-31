from joint_odds_dual import *
import factorized_register_graph as fg
import factorized_register_codec as fc
import residual_raw as rr
from itertools import product
import json,resource

def simple_wire(v):
 t=tuple((r.numerator,r.denominator)for r in v)
 def R(i,e):return fg.NONE if t[i-1]==fg.NEUT else(i,e)
 M=fg.Graph(1,((0,0),(1,1)),(fg.NEUT,)+t,
   (fg.Reg(2,0,0,(fg.Rule(1,(),1),)),),
   (fg.Factor((),R(1,2)),fg.Factor((0,),R(2,2),(((0,-1,(1,)),R(2,3)),))))
 return fc.encode(M)
def simple_replay(w,v,Q):
 # Alternating constructed bits 1,0 reset at state0. The TWO causal rows
 # repeated below, independent portable decoded predictions verify.
 G=fc.decode(w,1);z=fg.init(G)
 for y,q in zip((1,0),Q):
  if fg.prob(G,z,0,0,F(1,2))!=q:return False
  z=fg.step(G,z,y)
 return fg.init(G)==z # cycle back, exact all repeated groups in fixture

def run():
 t=perf_counter();M=normalize_menus(((F(1,2),1,2),)*2);X=tuple(product(*M))
 W={v:simple_wire(v)for v in X};w=W[F(2),F(1,2)]
 # Derive smallest full repeated-pair count for this actual physical wire.
 # No arbitrarily chosen multiplicity threshold; algebra predicts the
 # phenomenon for every larger N, independent of operation spelling.
 N=0;q=F(1);price=1<<(8*len(w))
 while q<=price:N+=1;q*=F(4,3)
 rows=group_rows((Row(F(1,2),0,N,((0,2),(1,2))),Row(F(1,2),N,0,((0,2),(1,3)))),2)
 K=max(map(len,W.values()));ref=();best=();controls=0;singles=0
 for v in X:
  f,Q=paid(rows,v,len(W[v]),0);assert simple_replay(W[v],v,Q)
  if (v[0]==1 or v[1]==1)and v!=(1,1):
   assert exact_cmp(likelihood(rows,Q),())<=0;singles+=1
  if exact_cmp(f,best)>0:best=f;ref=v
  # Every rational tangent at each menu point upper every other point.
  A=make_anchor(rows,Q,2)
  for u in X:
   h,_=paid(rows,u,len(W[u]),0);assert exact_cmp(anchor_eval(A,u,len(W[u]),0),h)>=0;controls+=1
   for P in ((None,None),(u[0],None),(None,u[1]),u):
    assert exact_cmp(anchor_bound(A,M,P,0,0),h)>=0
    assert exact_cmp(row_box(rows,M,P,0,0),h)>=0;controls+=2
 c,s=solve(rows,M,simple_wire,simple_replay,b'',byte_cap=K,node_cap=1+3+9)
 assert s['status']=='optimal offered paid value' and c[1]==ref and exact_cmp(s['exact_form'],best)==0
 assert exact_cmp(best,())>0
 # Complete priced choice grammar for the same finite synergy menu.
 # Relaxation proposes via supporting-gradient direction; actual winner
 # independently replays, while nonzero upper gap stays unresolved.
 D0=(tuple(Arc(1,len(W[v]),tuple(enumerate(v)))for v in X),())
 qrel,srel=relax_price_loop(rows,2,D0,0,(1,),simple_wire,simple_replay,b'',
     byte_cap=K,record_cap=len(X)+1,round_cap=len(X))
 assert qrel[1]==ref and exact_cmp(srel['exact_form'],best)==0
 assert srel['upper_bits'] is not None and exact_cmp(((2,srel['upper_bits']),),best)>=0
 d,ds=solve(rows,M,simple_wire,simple_replay,b'',byte_cap=K,node_cap=0)
 assert ds['status']=='unresolved bound' and exact_cmp(((2,F(ds['upper_tick'],ds['tick_bits'])),),best)>=0
 # Population already exactly matched by baseline; any coupled feature
 # vector is non-improving, no candidate physical encode needed.
 z,zs=solve((Row(F(1,2),17,17,((0,2),(1,-3))),),M,lambda v:(_ for _ in ()).throw(AssertionError('root exclusion')),
           lambda *q:False,b'',byte_cap=K,node_cap=13)
 assert zs['status']=='optimal offered paid value' and zs['encoded_leaves']==0
 # Actual standalone RFA1 head code grammar: fixed map, arbitrary finite
 # per-phase ratios, exact fee cap from physically encodable menu.
 m=rr.make(1);H=((F(1,2),F(1),F(2)),)*4+((F(1),),)*4
 V=tuple(product(*H))
 def code(v):
  h=tuple((r.numerator,r.denominator)for r in v)
  return rr.pack(rr.Model(1,m.transition,(h,)))
 C={v:code(v)for v in V};B=min(map(len,(x for x in C.values()if x)))
 # Scale the constructed counts by the exact cost/linear gradient needed to
 # exercise a non-OFF support winner (not a natural quality result).
 q1=(F(2),)+(F(1),)*7;assert len(C[q1])<=B
 mult=1+8*len(C[q1])//5
 R=group_rows(tuple(Row(F(1+i%2,3),mult*(i+1),mult*(8-i),((i,1),))for i in range(8)),8)
 A=make_anchor(R,tuple(r.p for r in R),8)
 E,a,b=head_code_dag(m,(H,))
 q,st=code_dag_price(A,E,a,b,0,B,record_cap=sum(len(x)+1 for x in E)*(B+1))
 assert st['status']=='complete directed support' and st['lower_tick']>0
 G=()
 for v,w in C.items():
  if len(w)<=B:
   f=anchor_eval(A,v,len(w),0)
   if exact_cmp(f,G)>0:G=f
 assert exact_cmp(((2,F(st['upper_tick'],st['tick_bits'])),),G)>=0
 assert exact_cmp(((2,F(st['lower_tick'],st['tick_bits'])),),anchor_eval(A,q[0],len(code(q[0])),0))<=0
 assert len(code(q[0]))<=q[1]<=B
 q0,st0=code_dag_price(A,E,a,b,0,B,record_cap=1)
 assert st0['status'].startswith('unresolved') and exact_cmp(((2,F(st0['upper_tick'],st0['tick_bits'])),),G)>=0
 return dict(synergy=dict(actual_pair_bytes=len(W[F(2),F(1,2)]),minimum_repetitions=N,one_factor_nonpositive=singles,
           full_wire_choices=len(X),actual_wire_cap=K,solution=s,bounded=ds,relaxation=srel),
   exact_dual_partial_checks=controls,matched_base_root_exclusion=zs,
   actual_RFA_head_grammar=dict(choices=len(V),nodes=len(E),arcs=sum(map(len,E)),cap=B,price=st,cap_refusal=st0),
   seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(),default=str,sort_keys=True))

