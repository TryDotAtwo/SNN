"""Low-bit exact all-use lexical odds edits on edge projection law.
Sparse source-incidence screening, safe unit-edit bound, exact acceptance.
Projection is an offered proxy, not a learned relation algebra.
"""
from clutrr_phase71_projection import route
from clutrr_phase71_joint_birth import build_data
from clutrr_phase71_edge import *
from dm_math_phase69_polynomial import zig,zag
import numpy as np

def wr(w):return put(len(w))+b''.join(put(i)+put(zig(v))for i,v in sorted(w.items()))
def rr(z,p):
 n,p=get(z,p);D={}
 for _ in range(n):i,p=get(z,p);v,p=get(z,p);assert i not in D and v;D[i]=zag(v)
 return D,p
@dataclass
class SparseEdge:
 base:bytes
 schema:Schema
 A:tuple
 P:tuple
 mode:int
 rows:dict
 gate:tuple
 def wire(self):
  z=bytearray(b'ESR1'+field(self.base)+field(self.schema.wire())+field(bankwire(self.A))+field(leafwire(self.P))+bytes([self.mode])+put(len(self.rows)))
  for f,r in sorted(self.rows.items()):assert r and all(0<=i<len(self.A)and v for i,v in r.items());z+=field(f)+wr(r)
  return bytes(z)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'ESR1';B,p=readfield(z,4);w,p=readfield(z,p);S=Schema.read(w);w,p=readfield(z,p);A=bankread(w);w,p=readfield(z,p);P,k=rowread(w,0,len(A));assert k==len(w);m=z[p];p+=1;n,p=get(z,p);R={}
  for _ in range(n):f,p=readfield(z,p);r,p=rr(z,p);assert f not in R and r;R[f]=r
  a,p=get(z,p);b,p=get(z,p);M=cls(B,S,A,P,m,R,(a,b));assert p==len(z)and M.wire()==z;return M
 def distribution(self,f):
  e=[0]*len(self.P)
  for k,w in self.rows.items():
   if k in f:
    for i,v in w.items():e[i]+=v
  lo=min(e);r=[(2*c+1) << (v-lo) for c,v in zip(self.P,e)];s=sum(r);return tuple(F(x,s)for x in r)
 def output(self,paths):
  if not paths:return law(self.P)
  C=len(self.A);u=[F(0)]*C
  for p in paths:
   if self.mode==0:p=p[:1]
   elif self.mode==1:p=p[-1:]
   vv=tuple(sum(x)/len(p)for x in zip(*(self.distribution(ef(e))for e in p)))if p else law(self.P)
   for i,v in enumerate(vv):u[i]+=v/len(paths)
  assert sum(u)==1;return tuple(u)
 def laws(self,Q):return [self.output(self.schema.parse(w,q)[0])for w,q in Q]
 def edit(self,f,c,s):
  D={k:dict(v)for k,v in self.rows.items()};d=D.setdefault(f,{});d[c]=d.get(c,0)+s
  if not d[c]:del d[c]
  if not d:del D[f]
  return SparseEdge(self.base,self.schema,self.A,self.P,self.mode,D,self.gate)
 def fee(self,f,c,s):
  old=self.rows.get(f,{});new=dict(old);new[c]=new.get(c,0)+s
  if not new[c]:del new[c]
  n=len(self.rows);m=n+int(bool(new))-int(bool(old));return len(put(m))-len(put(n))+(len(field(f))+len(wr(new))if new else 0)-(len(field(f))+len(wr(old))if old else 0)

def prepare(Q,nE):
 rec=[];edge=[];weight=[];by=[[]for _ in range(nE)]
 for i,(v,y,n)in enumerate(Q):
  for e,w in v:k=len(rec);rec.append(i);edge.append(e);weight.append(float(w));by[e].append(k)
 return np.asarray(rec,dtype=np.int64),np.asarray(edge,dtype=np.int64),np.asarray(weight),by

def probs(M,V,Q):
 D=[M.distribution(f)for f in V];p=law(M.P);P=[sum(w*D[e][y]for e,w in v)if v else p[y]for v,y,n in Q];return D,P

def best_edit(M,V,inv,Q,prep,end):
 t=perf_counter();C=len(M.A);D,P=probs(M,V,Q);D0=np.asarray([[float(x)for x in d]for d in D]);P0=np.asarray(list(map(float,P)));rec,edge,weight,by=prep;Y=np.asarray([y for v,y,n in Q],dtype=np.int64);N=np.asarray([n for v,y,n in Q],dtype=np.int64);y=Y[rec];b=D0[edge,y];Q0=D0[edge];same=np.arange(C)[None,:]==y[:,None];plus=((1+same)/(1+Q0)-1)*b[:,None]*weight[:,None];minus=((1-.5*same)/(1-.5*Q0)-1)*b[:,None]*weight[:,None];delta=np.concatenate((plus,minus),axis=1);offs=0;pruned=0;scored=0;best=None;cursor=0
 # Safe upper: unit odds edit has likelihood ratio ≤2 on every affected
 # record, hence gain≤number of affected source records. New code fee lower
 # computed from actual minimum physical sparse row. Existing rows evaluated.
 keys=sorted(inv,key=lambda f:(-len(inv[f]),len(f),f))
 for f in keys:
  if perf_counter()>=end:break
  cursor+=1;i=np.asarray([j for e in inv[f]for j in by[e]],dtype=np.int64)
  if not len(i):continue
  r,back=np.unique(rec[i],return_inverse=True);n=int(N[r].sum());fees=np.asarray([M.fee(f,k,sgn)for sgn in (1,-1)for k in range(C)],dtype=np.int64);offs+=2*C
  if f not in M.rows and n<=8*int(fees.min()):pruned+=2*C;continue
  z=np.zeros((len(r),2*C));np.add.at(z,back,delta[i]);a=P0[r,None]+z
  if (a<=0).any():raise ValueError('float screening cancellation; exact fallback required')
  g=(N[r,None]*np.log2(a/P0[r,None])).sum(axis=0)-8*fees;j=int(np.argmax(g));scored+=2*C
  if g[j]>0 and (best is None or g[j]>best[0]):best=(float(g[j]),f,j%C,1 if j<C else-1,int(fees[j]))
 if best is None:return None,dict(status='no positive offered proxy',features=cursor,offers=offs,safe_pruned=pruned,float_ranked=scored,seconds=perf_counter()-t)
 g,f,c,s,fee=best;M1=M.edit(f,c,s);assert len(M1.wire())-len(M.wire())==fee;_,P1=probs(M1,V,Q);H=Counter();v=F(2)**(-8*fee)
 for a,b,(_,_,n)in zip(P,P1,Q):H[b/a]+=n
 for q,n in H.items():v*=q**n
 if v<=1:return None,dict(status='floating offer not exact positive',features=cursor,offers=offs,safe_pruned=pruned,float_ranked=scored,seconds=perf_counter()-t)
 return M1,dict(status='exact accepted unit edit',features=cursor,offers=offs,safe_pruned=pruned,float_ranked=scored,seconds=perf_counter()-t,paid_proxy=g,bytes=len(M1.wire()),active_features=len(M1.rows),active_weights=sum(map(len,M1.rows.values())),ratio_bits=[v.numerator.bit_length(),v.denominator.bit_length()])
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase68_fit.raw').read_bytes();R=list(records(raw));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({y+b'\n\n'for i,w,q,y in R}));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();V,inv,Q,P=build_data(S,R,A);routes=tuple(route(Q,i)for i in range(3));prep=tuple(prepare(r,len(V))for r in routes);end=t+83.846;first=[];best=None
 for mode in range(3):
  M=SparseEdge(B,S,A,P,mode,{},(1,1));N,j=best_edit(M,V,inv,routes[mode],prep[mode],end);j['mode']=mode;first.append(j);print('first',j,flush=True)
  if N is not None and (best is None or j['paid_proxy']>best[0]):best=(j['paid_proxy'],N)
 updates=[];J=dict(scope='source-only exact all-use sparse low-bit lexical odds replacements, projection candidate routing, no test',first=first,updates=updates)
 if best:
  M=best[1]
  while perf_counter()<end:
   N,j=best_edit(M,V,inv,routes[M.mode],prep[M.mode],end);updates.append(j);print('update',j,flush=True)
   if N is None:break
   M=N
  z=M.wire();assert SparseEdge.read(z).wire()==z;Path('clutrr_phase71_sparse_selected.head').write_bytes(z);ns,n=rawtable(raw,M);Path('clutrr_phase71_sparse_selected.nsl').write_bytes(ns);J.update(bytes=len(z),matched=n,mode=M.mode,active_features=len(M.rows),active_weights=sum(map(len,M.rows.values())))
 J['seconds']=perf_counter()-t;Path('clutrr_phase71_sparse_result.json').write_text(json.dumps(J,indent=2));print('complete',J.get('bytes'),J['seconds'],flush=True)
