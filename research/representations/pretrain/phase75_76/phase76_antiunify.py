"""Generic source-only paired byte-context anti-unification, no domain
symbols or supplied alignments. Exact maximum shared-affix proposal menu
(not all shorter affixes), unambiguous two-context residuals, actual fees.
"""
from phase75_sync_grammar_fit import *
from itertools import combinations,product

def affixes(a,b):
 n=min(len(a),len(b));p=0;s=0
 while p<n and a[p]==b[p]:p+=1
 while s<n and a[-1-s]==b[-1-s]:s+=1
 # Both latent fields nonempty. Offer every maximum total shared-affix
 # split under overlap, preserving arbitrary byte strings.
 total=min(p+s,n-1)
 for i in range(max(0,total-s),min(p,total)+1):
  j=total-i;v=a[i:len(a)-j if j else len(a)];w=b[i:len(b)-j if j else len(b)]
  assert v and w;yield (a[:i],a[-j:]if j else b'',v,w)
def unary(a,b):return tuple(x for x in (a,0,b)if x!=b'')

def candidates(D,deadline):
 K=tuple(sorted(D));S={};lat={};A=Counter();complete=True
 for i,j in combinations(range(len(K)),2):
  if perf_counter()>=deadline:complete=False;break
  x,z=K[i],K[j];y,w=D[x],D[z];A['pairs_started']+=1
  if y==w:continue
  X=tuple(v for v in affixes(x,z)if v[0]or v[1]);Y=tuple(affixes(y,w))
  for (a,b,u,v),(c,d,s,t) in product(X,Y):
   R=Rule(unary(a,b),unary(c,d));r=R.wire();assert inverse_unary(x,y,R)==(u,s)and inverse_unary(z,w,R)==(v,t)
   for k,q,h in ((i,u,s),(j,v,t)):
    need=()if D.get(q)==h else ((q,h),);Q=S.setdefault(r,{})
    if need:lat[need[0]]=fee(literal_rule(*need[0]))
    if k in Q:assert Q[k]==need
    else:Q[k]=need
   A['witness_pairs']+=1
 return K,S,lat,dict(A,complete=complete,proposed_rules=len(S),latent_candidate_pairs=len(lat))

def choose(K,S,lat,D):
 f=[fee(literal_rule(q,D[q]))for q in K];U=set(range(len(K)));R=[];L=set();Q=[];price={}
 for w,V in S.items():
  L0=set().union(*map(set,V.values()));v=fee(w)+sum(lat[x]for x in L0);price[w]=v;g=sum(f[i]for i in V)-v
  if g>0:Q.append((-g,w))
 heapify(Q);n=0
 while Q:
  g0,w=heappop(Q);A=U.intersection(S[w]);g=sum(f[i]for i in A)-price[w];n+=1
  if g<=0:continue
  if g0!=-g:heappush(Q,(-g,w));continue
  R.append(w);U.difference_update(A)
  for i in A:L.update(S[w][i])
 rules=tuple(sorted(set(R)|{literal_rule(K[i],D[K[i]])for i in U}|{literal_rule(q,y)for q,y in L}));return rules,tuple(R),L,dict(macros=len(R),literal_observed=len(U),latent_literals=len(L),covered=len(K)-len(U),rule_bytes=sum(map(fee,rules)),heap_checks=n)

def main():
 start=perf_counter();raw=Path('phase76_geo_fit.raw').read_bytes();assert h(raw)==json.load(open('phase76_geo_fit.raw.meta.json'))['raw_sha'];D,n=pairs(raw);budget=json.load(open('phase75_sync_acquisition.json'))['budget'];end=start+budget;K,S,L,m=candidates(D,end);R,A,Lat,r=choose(K,S,L,D);print('anti',m,r,flush=True);C=defaultdict(set)
 for x,y in Lat:C[x].add(y)
 inferred,I=infer(D,A,end)
 for x,y in inferred.items():C[x].add(y)
 # Shared latent words are carried as additional observed hypotheses only
 # if all acquired alternatives in this source pass agree and no direct
 # observation would be replaced. Anti model itself retains conflicts.
 H={x:next(iter(v))for x,v in C.items()if len(v)==1 and x not in D};print('inverse',I,'unique latent',len(H),flush=True)
 D2={**D,**H};K0,S0,L0,p0=proposal(D,D,end);R0,m0,A0=select(K0,S0,L0,D,D);K2,S2,L2,p2=proposal(D2,D,end);R2,m2,A2=select(K2,S2,L2,D2,D);print('known',p0,m0,'combined',p2,m2,flush=True)
 for k,Q in [('known',R0),('anti',R),('expanded',R2),('literal',tuple(sorted(literal_rule(q,y)for q,y in D.items())))]:Path('phase76_geo_'+k+'_rules.json').write_text(json.dumps([z.hex()for z in Q]))
 J=dict(scope='source-only maximum-common-affix paired anti-unification and known child factoring, finite proposals no test, code cover heuristic',source_sha=h(raw),records=n,distinct=len(D),anti_candidates=m,anti_selected=r,inverse=I,unique_latent=len(H),ambiguous_latent=sum(len(v)>1 for v in C.values()),known_proposals=p0,known_selected=m0,expanded_proposals=p2,expanded_selected=m2,budget=budget,seconds=perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase76_geo_acquisition.json').write_text(json.dumps(J,indent=2));print('complete',J,flush=True)
if __name__=='__main__':main()
