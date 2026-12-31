"""Observed local byte translation candidates from exact paired-document
support equivalence, not presumed semantic alignments. Source-only.
Adaptive interval decomposition from actual candidate count/price.
"""
from phase76_doc_support import DocSAM
from phase75_sync_grammar_fit import *
from itertools import product

def atom_candidates(D):
 K=tuple(sorted(D));X,xm=DocSAM(K).groups();Y,ym=DocSAM(tuple(D[u]for u in K)).groups();shared=set(X)&set(Y);A={};m=Counter()
 for b in sorted(shared):
  n=b.bit_count();best=None
  for u,v in product(X[b],Y[b]):
   r=literal_rule(u,v);g=n*(len(lit(u))+len(lit(v))-2*len(vwire(0)))-fee(r);m['pairs']+=1
   if g<=0:continue
   m['positive_proposals']+=1;z=(g,len(u)+len(v),u,v)
   if best is None or z>best:best=z
  if best is None:continue
  _,_,u,v=best
  if u in D and D[u]!=v:continue
  A[u]=v;m['selected_groups']+=1
 return A,dict(m,shared_groups=len(shared),distinct_atoms=len(A),input=xm,output=ym)

def matches(x,y,D):
 M=[]
 for i in range(len(x)):
  for j in range(i+1,len(x)+1):
   q=x[i:j]
   if q!=x and q in D and D[q]in y:M.append((i,j,q))
 return M

def count_sets(x,M):
 by=defaultdict(list)
 for i,j,q in M:by[i].append(j)
 C=[0]*(len(x)+1);C[-1]=1
 for i in range(len(x)-1,-1,-1):C[i]=C[i+1]+sum(C[j]for j in by[i])
 return C[0]-1

def best_set(x,M,D):
 # Interval scheduling gives a finite source code-benefit proposal, not an
 # exact paired grammar optimum (output uses may overlap).
 by=defaultdict(list)
 for i,j,q in M:by[i].append((j,q))
 DP=[(0,())]*(len(x)+1)
 for i in range(len(x)-1,-1,-1):
  r=DP[i+1]
  for j,q in by[i]:
   a=DP[j];s=max(0,len(lit(q))+len(lit(D[q]))-2*len(vwire(0)));v=(s+a[0],((i,j,q),)+a[1]);r=max(r,v)
  DP[i]=r
 return DP[0][1]

def adaptive_proposal(D,source,deadline,t_measure):
 K=tuple(sorted(source));L={x:fee(literal_rule(x,y))for x,y in D.items()if x not in source};M=[matches(x,source[x],D)for x in K];N=sum(count_sets(x,m)for x,m in zip(K,M));cap=max(0,int((deadline-perf_counter())/t_measure));full=N<=cap;S={};C=Counter();C['all_possible_decompositions']=N
 for idx,(x,m)in enumerate(zip(K,M)):
  if perf_counter()>=deadline:break
  if full:A,_=decompositions(x,source[x],D)
  else:A=[(z,)for z in m];q=best_set(x,m,D);A+=[q]if q and len(q)>1 else []
  for seg in A:
   r=rule_for(x,source[x],seg,D);C['offered_decompositions']+=1
   if r is None:continue
   w,v=r;need=tuple(sorted(set(q for q in v if q in L)));Q=S.setdefault(w,{})
   if idx not in Q or (sum(L[q]for q in need),need)<(sum(L[q]for q in Q[idx]),Q[idx]):Q[idx]=need
  C['rows']+=1
 return K,S,L,dict(C,full_menu=full,complete_rows=C['rows']==len(K),measured_candidate_cap=cap,proposed_rules=len(S))

def main():
 t=perf_counter();raw=Path('phase76_geo_fit.raw').read_bytes();assert h(raw)==json.load(open('phase76_geo_fit.raw.meta.json'))['raw_sha'];source,n=pairs(raw);J=json.load(open('phase75_sync_acquisition.json'));budget=J['budget'];end=t+budget;A,m=atom_candidates(source);print('atoms',m,flush=True);D={**A,**source};# actual earlier total source acquisition seconds per actual decomposition conservative.
 rate=J['seconds']/(J['initial_proposals']['decompositions']+J['expanded_proposals']['decompositions']);K,S,L,p=adaptive_proposal(D,source,end,rate);R,r,macros=select(K,S,L,D,source);print('composition',p,r,flush=True);Path('phase76_geo_support_rules.json').write_text(json.dumps([v.hex()for v in R]));O=dict(scope='local translation support equivalence proposal, one source code-benefit max per shared group; not true alignments, actual code cover, no test',source_sha=h(raw),records=n,atoms=m,decomposition=p,selected=r,seconds=perf_counter()-t,budget=budget,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase76_geo_support_acquisition.json').write_text(json.dumps(O,indent=2));print('complete',O['seconds'],flush=True)
if __name__=='__main__':main()
