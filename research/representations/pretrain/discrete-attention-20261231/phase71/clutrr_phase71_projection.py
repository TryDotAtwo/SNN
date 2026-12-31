"""Neutral projection initialization, all-use weak lexical edge grounding.
The chosen projection is a proxy routing law, NOT claimed relation algebra.
Every accepted shared split changes all its edge uses; exact product check.
"""
from clutrr_phase71_joint_birth import build_data
from clutrr_phase71_edge import *
from functools import lru_cache
from dataclasses import replace as dc_replace

def tw(T,P):
 if not T[0]:return b'\x00' if T[1]==P else b'\x01'+leafwire(T[1])
 return b'\x02'+field(T[1])+tw(T[2],P)+tw(T[3],P)
def tr(z,p,P,C):
 k=z[p];p+=1
 if k==0:return (0,P),p
 if k==1:a,p=rowread(z,p,C);return(0,a),p
 assert k==2;f,p=readfield(z,p);a,p=tr(z,p,P,C);b,p=tr(z,p,P,C);return(1,f,a,b),p
@dataclass
class Projection:
 base:bytes
 schema:Schema
 A:tuple
 prior:tuple
 mode:int # 0 first, 1 last, 2 all edge uses per path
 T:tuple
 gate:tuple
 def wire(self):
  assert self.mode in (0,1,2);return b'EPR1'+field(self.base)+field(self.schema.wire())+field(bankwire(self.A))+field(leafwire(self.prior))+bytes([self.mode])+field(tw(self.T,self.prior))+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'EPR1';B,p=readfield(z,4);w,p=readfield(z,p);S=Schema.read(w);w,p=readfield(z,p);A=bankread(w);w,p=readfield(z,p);P,k=rowread(w,0,len(A));assert k==len(w);m=z[p];w,p=readfield(z,p+1);T,k=tr(w,0,P,len(A));assert k==len(w);a,p=get(z,p);b,p=get(z,p);X=cls(B,S,A,P,m,T,(a,b));assert p==len(z)and X.wire()==z;return X
 def output(self,paths):
  if not paths:return law(self.prior)
  C=len(self.A);u=[F(0)]*C
  for p in paths:
   if self.mode==0:p=p[:1]
   elif self.mode==1:p=p[-1:]
   if not p:vv=law(self.prior)
   else:vv=tuple(sum(x)/len(p)for x in zip(*(treelaw(self.T,e)for e in p)))
   for i,v in enumerate(vv):u[i]+=v/len(paths)
  assert sum(u)==1;return tuple(u)
 def laws(self,Q):return [self.output(self.schema.parse(w,q)[0])for w,q in Q]
def route(Q,mode):
 D=Counter()
 for paths,y in Q:
  w=defaultdict(F)
  for p in paths:
   if mode==0:p=p[:1]
   elif mode==1:p=p[-1:]
   if p:
    for e in p:w[e]+=F(1,len(paths)*len(p))
  if w:assert sum(w.values())==1
  D[tuple(sorted(w.items())),y]+=1
 return tuple((v,y,n)for (v,y),n in D.items())
def address(T,f):
 a=()
 while T[0]:k=int(T[1]in f);a+=(k,);T=T[2+k]
 return a,T[1]
def cp_prob(M,V,Q):
 L=[law(address(M.T,f)[1])for f in V];pr=law(M.prior);return [sum(w*L[i][y]for i,w in v)if v else pr[y]for v,y,n in Q]
def one_offer(M,V,Q,end):
 t=perf_counter();C=len(M.A);A=[address(M.T,f)for f in V];L=[law(x[1])for x in A];P=cp_prob(M,V,Q);R=[defaultdict(F)for _ in V];groups=defaultdict(list);offers=0;best=None;B=len(M.wire());leafrows={}
 for i,(p,c)in enumerate(A):groups[p].append(i);leafrows[p]=c
 for (v,y,n),p in zip(Q,P):
  if v:
   for i,w in v:R[i][y]+=n*w*L[i][y]/p
 for path,I in groups.items():
  if perf_counter()>=end:break
  old=leafrows[path];q0=law(old);U=[F(0)]*C;J=defaultdict(lambda:[F(0)]*C)
  for i in I:
   x=R[i]
   for y,v in x.items():U[y]+=v
   for f in V[i]:
    z=J[f]
    for y,v in x.items():z[y]+=v
  # Neutral shared split exists before any refit; candidate integer tickets
  # nearest posterior expected counts from actual marked likelihood.
  for f,b in J.items():
   if perf_counter()>=end:break
   a=[u-v for u,v in zip(U,b)];
   if sum(a)==0 or sum(b)==0:continue
   ca=tuple(round_nonnegative(x)for x in a);cb=tuple(round_nonnegative(x)for x in b);pa,pb=law(ca),law(cb);node=(1,f,(0,ca),(0,cb));T=replace(M.T,path,node);N=dc_replace(M,T=T);fee=len(N.wire())-B;g=sum(float(x)*log2(float(y/z))for x,y,z in zip(a,pa,q0)if x)+sum(float(x)*log2(float(y/z))for x,y,z in zip(b,pb,q0)if x)-8*fee;offers+=1
   if g>0 and (best is None or g>best[0]):best=(g,N,fee)
 if best is None:return None,dict(offers=offers,seconds=perf_counter()-t,status='no positive posterior Jensen proposal')
 g,N,fee=best;P1=cp_prob(N,V,Q);H=Counter();ratio=F(2)**(-8*fee)
 for a,b,(_,_,n)in zip(P,P1,Q):H[b/a]+=n
 for x,n in H.items():ratio*=x**n
 if ratio<=1:return None,dict(offers=offers,seconds=perf_counter()-t,status='float Jensen proposal failed exact all-use paid ratio')
 gain=sum(n*log2(float(b/a))for a,b,(_,_,n)in zip(P,P1,Q))-8*fee
 return N,dict(offers=offers,seconds=perf_counter()-t,status='exact positive shared split',Jensen_proxy=g,actual_paid_proxy=gain,bytes=len(N.wire()),ratio_numerator_bits=ratio.numerator.bit_length(),ratio_denominator_bits=ratio.denominator.bit_length())
if __name__=='__main__':
 t=perf_counter();raw=Path('clutrr_phase68_fit.raw').read_bytes();R=list(records(raw));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({y+b'\n\n'for i,w,q,y in R}));B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();V,inv,Q,P=build_data(S,R,A);routes=tuple(route(Q,i)for i in range(3));end=t+83.846;first=[];best=None
 for mode in range(3):
  M=Projection(B,S,A,P,mode,(0,P),(1,1));N,j=one_offer(M,V,routes[mode],end);j['mode']=mode;first.append(j);print('first',j,flush=True)
  if N is not None and (best is None or j['actual_paid_proxy']>best[0]):best=(j['actual_paid_proxy'],N)
 updates=[];J=dict(scope='source-only neutral projection routing, marked all-use lexical splits, no relation algebra or test',first=first,updates=updates)
 if best is not None:
  M=best[1]
  while perf_counter()<end:
   N,j=one_offer(M,V,routes[M.mode],end);updates.append(j);print('update',j,flush=True)
   if N is None:break
   M=N
  z=M.wire();assert Projection.read(z).wire()==z;Path('clutrr_phase71_projection_selected.head').write_bytes(z);ns,n=rawtable(raw,M);Path('clutrr_phase71_projection_selected.nsl').write_bytes(ns);J.update(bytes=len(z),matched=n,mode=M.mode)
 J['seconds']=perf_counter()-t;Path('clutrr_phase71_projection_result.json').write_text(json.dumps(J,indent=2));print('complete',J.get('bytes'),J['seconds'],flush=True)
