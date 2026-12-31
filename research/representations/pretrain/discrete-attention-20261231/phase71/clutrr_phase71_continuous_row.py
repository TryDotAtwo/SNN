"""Source-only joint sparse odds row birth at neutral projection.
Concave relaxation in categorical edge law, exact tangent upper and actual
portable low-bit row fee. Numerical solver only proposes, not proof.
"""
from clutrr_phase71_sparse_edges import *
from raw_semantic_prompt_affine_assay import logb
from scipy.optimize import minimize
from math import log2

def summarize(Q,inv,nE):
 by=[[]for _ in range(nE)]
 for i,(v,y,n)in enumerate(Q):
  for e,w in v:by[e].append((i,w))
 for f in sorted(inv,key=lambda a:(-len(inv[a]),len(a),a)):
  u=defaultdict(F)
  for e in inv[f]:
   for i,w in by[e]:u[i]+=w
  H=Counter()
  for i,w in u.items():
   assert 0<w<=1;_,y,n=Q[i];H[y,w]+=n
  yield f,H

def product_ratio(H,p,q,upper=False):
 r=F(1)
 for (y,e),n in H.items():
  v=(1-e)+e*(F(1)if upper else q[y])/p[y];r*=v**n
 return r

def relax(H,p):
 C=len(p);A=list(H);Y=np.asarray([y for y,e in A]);E=np.asarray([float(e)for y,e in A]);N=np.asarray([H[k]for k in A],dtype=np.float64);base=np.asarray([float(p[y])for y,e in A])*(1-E)
 def fg(q):
  z=base+E*q[Y]
  if (z<=0).any():return (np.inf,np.zeros(C))
  v=-float(np.dot(N,np.log(z)));g=-np.bincount(Y,N*E/z,minlength=C);return v,g
 p0=np.asarray([float(v)for v in p]);res=minimize(fg,p0,jac=True,method='SLSQP',bounds=[(0.,1.)]*C,constraints=[{'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones(C)}]);q=tuple(F(float(max(0,min(1,x))))for x in res.x);s=sum(q);q=tuple(x/s for x in q)if s else p
 if any((1-e)*p[y]+e*q[y]<=0 for y,e in H):q=p
 # Exact global concave upper f(q*)≤f(q)+max_y grad−q·grad.
 g=[F(0)]*C
 for (y,e),n in H.items():g[y]+=n*e/((1-e)*p[y]+e*q[y])
 t=max(g)-sum(a*b for a,b in zip(q,g));assert t>=0
 R=product_ratio(H,p,q);lo,hi=logb(R);U=hi+2*t # ln(2)>1/2, hence /ln2<2
 return q,U,lo,t,bool(res.success)

def quantize(M,f,q,N):
 p=law(M.P);e=tuple(round(log2(float(max(v,a/F(N+1))/a)))for v,a in zip(q,p));opts=[]
 for k in set(e)|{0}:
  w={i:v-k for i,v in enumerate(e)if v!=k}
  if not w:continue
  X=SparseEdge(M.base,M.schema,M.A,M.P,M.mode,{f:w},M.gate);opts.append((len(X.wire()),X.wire(),X))
 return min(opts,key=lambda z:z[:2])[-1]if opts else None

def run(M,V,inv,Q,end):
 t=perf_counter();p=law(M.P);B=len(M.wire());scanned=seen=pre=rel=cert=unresolved=numerical=0;best=None;max_upper=None;max_candidate=None;N=sum(n for v,y,n in Q)
 for f,H in summarize(Q,inv,len(V)):
  if perf_counter()>=end:break
  scanned+=1
  if not H:continue
  seen+=1;fee=min(M.fee(f,i,s)for i in range(len(p))for s in(-1,1));R=product_ratio(H,p,p,True)
  if R<=F(2)**(8*fee):pre+=1;continue
  q,U,lo,err,ok=relax(H,p);rel+=1;numerical+=ok;U-=8*fee;max_upper=U if max_upper is None else max(U,max_upper)
  if U<=0:cert+=1;continue
  unresolved+=1;X=quantize(M,f,q,N)
  if X is None:continue
  actual_fee=len(X.wire())-B;v=product_ratio(H,p,X.distribution(frozenset([f])))*F(2)**(-8*actual_fee)
  a,b=logb(v);max_candidate=b if max_candidate is None else max(max_candidate,b)
  if v>1 and (best is None or v>best[0]):best=(v,X,len(H),U,a,b)
 J=dict(status='complete feature list'if scanned==len(inv)else'bounded feature scan',scanned=scanned,seen=seen,available=len(inv),pre_oracle_excluded=pre,relaxed=rel,concave_cert_excluded=cert,unresolved_positive_upper=unresolved,numerical_success=numerical,seconds=perf_counter()-t,max_relaxed_paid_upper=float(max_upper)if max_upper is not None else None,best_quantized_upper=float(max_candidate)if max_candidate is not None else None)
 if best:
  v,X,h,U,a,b=best;J.update(best_paid=[float(a),float(b)],best_bytes=len(X.wire()),best_log_exact=[str(a),str(b)],best_ratio_bits=[v.numerator.bit_length(),v.denominator.bit_length()],best_feature_hist=h);return X,J
 return None,J
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase68_fit.raw').read_bytes();R=list(records(raw));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({y+b'\n\n'for i,w,q,y in R}));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();V,inv,Q,P=build_data(S,R,A);routes=tuple(route(Q,i)for i in range(3));end=t+83.846;J=[];best=None
 for i in range(3):
  if perf_counter()>=end:break
  M=SparseEdge(B,S,A,P,i,{},(1,1));X,r=run(M,V,inv,routes[i],end);r['mode']=i;J.append(r);print(r,flush=True)
  if X is not None and (best is None or F(r['best_log_exact'][0])>best[0]):best=(F(r['best_log_exact'][0]),X)
 O=dict(scope='source neutral projection joint categorical odds relaxation; exact concave bound; no test',modes=J,seconds=perf_counter()-t)
 if best:
  X=best[1];z=X.wire();assert SparseEdge.read(z).wire()==z;Path('clutrr_phase71_continuous_selected.head').write_bytes(z);ns,n=rawtable(raw,X);Path('clutrr_phase71_continuous_selected.nsl').write_bytes(ns);O.update(bytes=len(z),matched=n,mode=X.mode,weights=sum(map(len,X.rows.values())))
 Path('clutrr_phase71_continuous_result.json').write_text(json.dumps(O,indent=2));print('complete',O['seconds'],flush=True)
