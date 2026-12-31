"""Source-only actual packed library mutation batch performance control.
Same exact raw trie, scalar patched and one-axis DD baselines."""
from mutation_delta import *
from time import perf_counter
from random import Random
from itertools import product,combinations
import json,resource

FROZEN=bytes.fromhex("4c4d5031040301040104010001006162636402030001040204010001006162636402030001040304010001006162636402030001040201dc227788c0220d3d")
INLINE=bytes.fromhex("4c4d503104030104010401000100616263640203000104020401000100616263640203000104030401000100616263640203000000b7c81d62116f913b4443df22778807")
def recurrent_wire():
 # Exact compiled mixed high/low radix recurrent source witness from
 # factor-range package. Same q4 arbitrary local table shared across
 # different operand arities1/2/3, actual state accumulates by columns.
 C=[]
 for k in (1,2,3):
  S=Shape(b"abcd",k,4,1,1,(2,)*k);L=Layout(S);P=[0]*len(L.dom);v=0
  for j,(p,t)in enumerate(L.gate):
   P[p[0]]=v;P[p[1]]=j+1
   for a,i in enumerate(t):
    x,y=divmod(a,4);P[i]=(0,1,x%2,1-x%2)[y]
   v=S.initial+j
  for i in L.pin:P[i]=v
  C.append(Circuit(L,P))
 law=Duration((BASE,),(8,),3)
 return pack(tuple(C),(1,1,1),4,(law,)*3)

def menu(w,pairs=True):
 B=TableBank(w,[{}]);E=[{}]
 for k,V in B.tables.items():
  q=B.type[k][0]
  for i,v in enumerate(V):
   for x in range(q):
    if x!=v:E.append({(k,i):x})
 # Explicit fixed interaction control on first and last table fields;
 # not selected by scores. Actual all single-field replacements always.
 if pairs:
  k=next(iter(B.tables));V=B.tables[k];q=B.type[k][0];i=0;j=len(V)-1
  if i<j:
   for a,b in product(range(q),repeat=2):
    if a!=V[i]and b!=V[j]:E.append({(k,i):a,(k,j):b})
 return E

def case(name,w,docs,*,dd_cap=200000,follow=False):
 start=perf_counter();E=menu(w);B=TableBank(w,E);patch_time=perf_counter()-start
 # Complete same common raw B, causal history depends ONLY observed h.
 rows=[[F(1,4)]*len(x)for x in docs];t=perf_counter();G,N=graphs_for(B.C,docs,rows,edge_cap=100000);T,H,TL=trace_graphs(G);W,WL=weighted_graph(H,B);rawprep=perf_counter()-t
 t=perf_counter();prices,PL=B.prices();price_time=perf_counter()-t
 t=perf_counter();P=[BatchProvider(B,j)for j in range(len(T))];M=tuple(x.masks(t)for x,t in zip(P,T));batch_mask_time=perf_counter()-t
 t=perf_counter();V,VL=partition_scores(W,M,B);batch_score_time=perf_counter()-t
 t=perf_counter();D0,OL=delta_scores(W,M,B,use_interaction=False);overlay_time=perf_counter()-t
 t=perf_counter();D1,IL=delta_scores(W,M,B);interaction_time=perf_counter()-t
 assert V==D0==D1
 S,MS,SL=scalar_all(W,T,B);assert V==S and M==MS
 try:
  D,MD,DL=dd_scores(W,T,B,dd_cap);assert V==D and M==MD
 except Refuse:
  DL=dict(refused=True,node_cap=dd_cap)
 t=perf_counter();j,v=priced(V,prices);C=B.expand(j);z=pack(C,B.tickets,B.bits,B.laws);assert len(z)==prices[j];q=raw_direct(G,B.tickets,B.bits,B.laws,tuple(lambda c,o,x=x:direct_match(x,c,o)for x in C));assert q==V[j];winner_time=perf_counter()-t
 # Independent actual all-wire price verification is test cost, not
 # necessary consumer path. Actual candidate code-size cache audited.
 t=perf_counter()
 for i,n in enumerate(prices):assert len(pack(B.expand(i),B.tickets,B.bits,B.laws))==n
 wire_verification=perf_counter()-t
 BL=Counter()
 for p in P:BL.update(p.log)
 births=sum(1 for X in W for R in X.rows for e,c,p,n in R if p>=0 and M[p][n]and not(M[p][n]&1))
 prep=patch_time+rawprep+price_time;full_batch=prep+batch_mask_time+batch_score_time+winner_time;full_scalar=prep+SL["mask_seconds"]+SL["score_seconds"]+winner_time;full_dd=None if DL.get("refused")else prep+DL["mask_seconds"]+DL["score_seconds"]+winner_time
 out=dict(name=name,wire_bytes=len(w),physical_tables=B.log["physical_tables"],expanded_uses=B.log["expanded_uses"],candidates=B.K,raw_bytes=sum(map(len,docs)),new_support_raw_edges=births,patch=B.log,trace=TL,weighted=WL,price=PL,batch=BL,partitions=VL,overlay=OL,interaction=IL,scalar=SL,dd=DL,actual_winner=j,winner_bytes=len(z),winner_strict=v>V[0]/(1<<(8*prices[0])),times=dict(patch_prep=patch_time,raw_trie_weighted_prep=rawprep,price_prep=price_time,batch_mask=batch_mask_time,batch_score=batch_score_time,winner_replay=winner_time,wire_verification=wire_verification,full_batch=full_batch,full_scalar=full_scalar,full_dd=full_dd,overlay_score=overlay_time,interaction_score=interaction_time,full_overlay=prep+batch_mask_time+overlay_time+winner_time,full_interaction=prep+batch_mask_time+interaction_time+winner_time))
 if follow:
  # Table edits preserve declared raw offer geometry/weights. New code
  # may repack dictionary IDs; rebuild candidate patch mapping, not trie.
  t=perf_counter();B0=TableBank(z,[{}]);k=next(iter(B0.tables));v=B0.tables[k][0];E=[{}]+[{(k,0):x}for x in range(B0.type[k][0])if x!=v];Q=TableBank(z,E)
  assert tuple(x.S for x in Q.C)==tuple(x.S for x in B.C) and Q.tickets==B.tickets and Q.bits==B.bits and all(x.comps==y.comps and x.tickets==y.tickets for x,y in zip(Q.laws,B.laws))
  P=[BatchProvider(Q,j,cache_cap=0)for j in range(len(T))];M0=tuple(x.masks(t)for x,t in zip(P,T));V0,L0=partition_scores(W,M0,Q);prices0,_=Q.prices();dt=perf_counter()-t
  S0,MS0,SL0=scalar_all(W,T,Q);assert V0==S0 and M0==MS0
  out["maintenance"]=dict(candidates=Q.K,reused_trie_nodes=TL["trie_nodes"],cache_cap=0,seconds=dt,new_price_classes=len(set(prices0)),verified=True)
 return out
def price_collision():
 # Real old inline comparator table identities separate; mutate physical
 # cells jointly to make all table values equal. Exact code cost can fall.
 B0=TableBank(INLINE,[{}]);E={}
 for k,t in B0.tables.items():
  if t[0]!=0:E[k,0]=0
 B=TableBank(INLINE,[{},E]);p,L=B.prices();assert tuple(len(pack(B.expand(i),B.tickets,B.bits,B.laws))for i in range(B.K))==p
 assert p==(68,63)
 return dict(prices=p,actual_price_classes=L["actual_price_classes"],physical_fields=len(E))

def closure_test():
 # Deliberately structured finite positive path graph with sparse
 # support changes. Exact closure choice compared to every subset of
 # actual distinct signatures, not assumed local additive benefits.
 n=40;K=5;full=(1<<K)-1;rows=[[(i+1,F(1,2),-1,0)]for i in range(n)];M=[]
 def edge(i,j,c,m):
  z=len(M);M.append(m);rows[i].append((j,F(c),0,z))
 # Shared bridge source/query needs and overlapping changed edges.
 edge(1,4,F(1,3),full^(1<<1));edge(7,9,F(1,4),1<<1);edge(2,4,F(1,5),1<<2);edge(8,10,F(1,4),1<<2)
 edge(3,5,F(1,3),full^(1<<3));edge(7,9,F(1,5),1<<3);edge(1,4,F(1,7),1<<4);edge(7,9,F(1,6),1<<4)
 X=Weighted(n,tuple(tuple(v)for v in rows));B=Bank(X,(tuple(M),),full,K)
 sel,need,L=B.plan();A=tuple(i for i,q in enumerate(B.groups)if q.rows)
 def value(S):
  if not S:return 0
  N=defaultdict(set);z=-2*B.E
  for j in S:
   q=B.groups[j];R,p=B.need(q);z+=B.overlay_work(q)-p
   for v,t in R.items():N[v].update(t)
  for v,t in N.items():
   c=max(t);z-=2*sum(1 for i in range(v,c)for j in B.base[i]if j<=c)
  return z
 best=max(value(S)for n in range(len(A)+1)for S in combinations(A,n))
 assert value(sel)==best==L["arithmetic_saved"] and best>0
 z,log=B.all();w,L0=B.all(use_interaction=False);assert z==w
 # Actual shared bridge admission cap refuses to use infeasible planned
 # structure and preserves exact direct fallback, if selected queries.
 if L["bridge_cells"]:
  y,Q=B.all(bridge_cell_cap=0);assert y==w and Q["bridge_cap_refused"]
 return dict(checked_subsets=1<<len(A),selected=len(sel),named_arithmetic_saved=best,ledger=L)
def run():
 start=perf_counter();W=recurrent_wire();raw=(b"abcdabac"*6);sh=list(raw);Random(20261231).shuffle(sh)
 # One old source-only exact fixture and two new manufactured runtime
 # controls. No raw natural body or fit heldout. Same shuffled counts.
 A=case("frozen",FROZEN,[b"ab"]*4+[b"aac"]*3+[b"aaad"]*2)
 B=case("recurrent_repeated",W,[raw],follow=True)
 C=case("recurrent_shuffled",W,[bytes(sh)])
 return dict(cases=(A,B,C),collision=price_collision(),closure=closure_test(),seconds=perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":print(json.dumps(run(),sort_keys=True))
