"""Recursive synchronous context substitution over latent literal pairs.
Each new variable child strictly shorter. Actual code-saving iterations
stop on no improving offered grammar or source resource budget. Arbitrary
pair alternatives retained; no hand-known operation, word segmentation.
"""
from phase76_antiunify import *

def proposals(L,G,deadline):
 K=tuple(sorted(L));S={};lat={};A=Counter();complete=True
 for i,j in combinations(range(len(K)),2):
  if perf_counter()>=deadline:complete=False;break
  x,y=K[i];z,w=K[j];A['pairs_started']+=1
  if x==z or y==w:continue
  X=tuple(v for v in affixes(x,z)if v[0]or v[1]);Y=tuple(affixes(y,w))
  for (a,b,u,v),(c,d,s,t) in product(X,Y):
   R=Rule(unary(a,b),unary(c,d));r=R.wire();assert inverse_unary(x,y,R)==(u,s)and inverse_unary(z,w,R)==(v,t)
   Q=S.setdefault(r,{})
   for k,q,h in ((i,u,s),(j,v,t)):
    ch=(q,h)
    if k in Q:assert Q[k]==ch
    else:Q[k]=ch
    if ch not in L:lat[ch]=fee(literal_rule(*ch))
   A['witness_pairs']+=1
 return K,S,lat,dict(A,complete=complete,proposed_rules=len(S),latent_candidate_pairs=len(lat))

def iteration(L,G,K,S,lat):
 f=[fee(literal_rule(*q))for q in K];U=set(range(len(K)));R=set();new=set();Q=[];price={}
 for w,V in S.items():
  add=set(V.values())-L;v=(0 if w in G else fee(w))+sum(lat[x]for x in add);price[w]=v;g=sum(f[i]for i in V)-v
  if g>0:Q.append((-g,w))
 heapify(Q);n=0
 while Q:
  g0,w=heappop(Q);A=U.intersection(S[w]);g=sum(f[i]for i in A)-price[w];n+=1
  if g<=0:continue
  if g0!=-g:heappush(Q,(-g,w));continue
  R.add(w);U.difference_update(A)
  for i in A:
   c=S[w][i]
   if c not in L:new.add(c)
 # All covered old literals have a selected derivation with strictly shorter
 # child from old leaves or new leaves. Removed covered child has own such
 # derivation, so exact source/latent positive support survives inductively.
 L2={K[i]for i in U}|new;G2=G|R
 old=sum(f)+sum(map(fee,G));v=sum(fee(literal_rule(*q))for q in L2)+sum(map(fee,G2));return L2,G2,dict(new_macros=len(R-G),reused_macros=len(R&G),leaves_retained=len(U),new_latent=len(new),leaves=len(L2),macros=len(G2),old_rule_bytes=old,new_rule_bytes=v,byte_save=old-v,heap_checks=n)

def main():
 t=perf_counter();raw=Path('phase76_geo_fit.raw').read_bytes();assert h(raw)==json.load(open('phase76_geo_fit.raw.meta.json'))['raw_sha'];D,n=pairs(raw);L=set(D.items());G=set();J=json.load(open('phase75_sync_acquisition.json'));budget=J['budget'];end=t+budget;V=[];n0=0
 while perf_counter()<end:
  u=perf_counter();K,S,A,m=proposals(L,G,end);L2,G2,r=iteration(L,G,K,S,A);r.update(m,seconds=perf_counter()-u);V.append(r);print('iteration',n0,r,flush=True)
  if r['byte_save']<=0:break
  L,G=L2,G2;n0+=1;rules=tuple(sorted(G|{literal_rule(*q)for q in L}));Path('phase76_geo_recursive_rules.json').write_text(json.dumps([z.hex()for z in rules]))
  if not m['complete']:break
 if not Path('phase76_geo_recursive_rules.json').exists():Path('phase76_geo_recursive_rules.json').write_text(json.dumps([literal_rule(*q).hex()for q in sorted(L)]))
 J=dict(scope='recursive maximum-shared-affix source proposals, actual rule-byte strict decreases, no global optimum/test; source derivability not consensus',source_sha=h(raw),records=n,accepted_iterations=n0,final_leaves=len(L),final_macros=len(G),final_rule_bytes=sum(fee(literal_rule(*q))for q in L)+sum(map(fee,G)),steps=V,budget=budget,seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase76_geo_recursive_acquisition.json').write_text(json.dumps(J,indent=2));print('complete',J['final_rule_bytes'],J['seconds'],flush=True)
if __name__=='__main__':main()
