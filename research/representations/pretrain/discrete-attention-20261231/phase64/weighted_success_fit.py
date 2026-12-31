"""Generic data-derived support proposals for the dual WSC chart.
All raw inferred targets are a proposal objective; true whole raw
renewal likelihood separately accepts/rejects actual portable head."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter
from weighted_success_composition import WSC,WSCChart
from raw_graph_role_fit import rscore
from big_factor_log_intervals import bounded
from raw_record_schema import field
from weighted_composition_chart import WeightedRules
def candidates(W,D):
 M=W.model;C=len(M.symbols);R=defaultdict(lambda:[F(0)]*C)
 for d,n in D.items():
  if len(d[0][0])!=2:continue
  z=sum(k for w,k in d)
  for w,k in d:
   for c,x in enumerate(n):R[w][c]+=F(k*x,z)
 P=set(M.rows)|set(W.exponents)|{p for p in R if min(p)>=0 and max(p)<C}
 full=tuple(range(C));E={}
 for p in sorted(P):
   v=M.law(*p);q=tuple(c for c,x in enumerate(R.get(p,[]))if x>0);y=max(range(C),key=lambda c:(v[c],-c));A={(),full,(y,)}
   if q:A.add(q);A.add((max(q,key=lambda c:(R[p][c],-c)),))
   E[p]=tuple(sorted(A))
 return E
def fit(W,D,A,N,seconds):
 t=perf_counter();end=t+seconds
 P0=WeightedRules(W).laws(D,end);L0=rscore(D,P0,W.model,A,N);base=len(field(W.wire()));E=candidates(W,D)
 best=None;rows=[];checks=0
 def evaluate(X,k):
  nonlocal best,checks
  if perf_counter()>=end:return None
  X=WSC.read(X.wire());V=WSCChart(X).laws(D,end)
  if V is None:return None
  P={d:q for d,(q,s,S)in V.items()};L=rscore(D,P,W.model,A,N);g=L0.copy();g.subtract(L);g[2]-=8*(len(field(X.wire()))-base);l,u,_=bounded(g.items(),F(1,4));checks+=1
  row=dict(kind=k,bytes=len(X.wire()),mask_pairs=len(X.masks),default=X.default,paid_vs_WCA=[str(l),str(u)],paid_display=[float(l),float(u)],mean_success=float(sum(s*sum(D[d])for d,(q,s,z)in V.items())/sum(sum(c)for c in D.values())))
  rows.append(row)
  if best is None or l>best[0][1]:best=((l,u),X,row)
  return row
 C=len(W.model.symbols);full=tuple(range(C))
 # Joint birth and erasure of learned support, both default routes.
 for default in (0,1):
  base0=full if default else ()
  for kind in ('all stored pair outcomes','argmax stored outcome','observed direct support'):
   R={}
   for p,V in E.items():
    if kind=='all stored pair outcomes':q=full
    elif kind=='argmax stored outcome':q=(max(range(C),key=lambda c:(W.model.law(*p)[c],-c)),)
    else:q=max((z for z in V if z and z!=full),key=len,default=full)
    if q!=base0:R[p]=q
   evaluate(WSC(W,default,R),kind)
 # Exact local replay of data-derived support options, no global search.
 if best:
  X=best[1]
  for p,V in E.items():
   if perf_counter()>=end:break
   for q in V:
    if perf_counter()>=end:break
    X=best[1];d=full if X.default else ();R=dict(X.masks)
    if q==d:R.pop(p,None)
    else:R[p]=q
    if R==X.masks:continue
    evaluate(WSC(W,X.default,R),'local whole support replay')
 return (None if best is None else best[1]),dict(scope='finite data-derived support proposal menu, exact conditional surrogate only; actual raw renewal comparison separate',checks=checks,rows=rows,best=None if best is None else best[2],seconds=perf_counter()-t,complete=perf_counter()<end)
if __name__=='__main__':
 from binary_composition_learning import Model,normalize
 from weighted_composition_chart import Weighted
 M=Model((b'a',b'b'),normalize((1,1)),{(0,1):(0,3,(1,7))});W=Weighted(M,{(0,1):1});D={(((0,1),1),):(1,50),(((0,0,1),1),):(1,90)}
 X,q=fit(W,D,[b'a',b'b'],142,1);assert X is not None;print('PASS source-only offered mask fit',q['checks'])
