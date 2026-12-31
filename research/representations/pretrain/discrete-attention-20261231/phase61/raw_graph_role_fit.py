"""Learned raw repeated-record schema -> nominal graph roles -> compositional
answer model. No official graph parser or supplied slots. Literal affixes
learned by exact pooled source dictionary code, all raw role permutations
offered. Proper raw reserve and OFF fallback, full physical code.
"""
from raw_record_schema import Schema,common,field,readfield,stream_header,multinomial
from raw_lexical_odds import put,get,read_frames
from graphlog_assay import path_stats,Lookup,Bag,bag_read,features,flat
from binary_composition_learning import Model,decode,normalize,predict as graph_predict
from grouped_composition_learner import exact_laws,inside_outside,propose_rows,certified_sign
from raw_graph_controls import RawLookup,RawBag,desc_key,feat_key
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import permutations,combinations
from pathlib import Path
from time import perf_counter
from math import gcd
import json,sys,resource,hashlib

# Position classes are generic repeated-record boundary structure, not
# known serializer syntax. Literal affine wrappers are learned.
def pos(i,n):return 0 if n==1 else 1 if i==0 else 3 if i==n-1 else 2
def strip(x,h,t):
 if len(x)<len(h)+len(t)or not x.startswith(h)or not x.endswith(t):return None
 return x[len(h):len(x)-len(t)if t else len(x)]
def cut_options(C):
 if not C:return [(b'',b'')]
 h,t=common(list(C));return sorted(set((h[:i],t[len(t)-j:]if j else b'')for i in range(len(h)+1)for j in range(len(t)+1)),key=lambda x:(len(field(x[0]))+len(field(x[1])),x))
def pool_price(C,A):
 M=multinomial(C.values());return len(stream_header(C))+((M-1).bit_length()+7)//8+sum(len(field(h))+len(field(t))for h,t in A.values())
def align(groups,deadline):
 # Exact pooled categorical input code: literal wrappers charged, counts/
 # rank code would reconstruct all original per-group strings given order.
 A={k:(b'',b'')for k in groups};P=Counter()
 for C in groups.values():P.update(C)
 cur=pool_price(P,A);base=cur;checks=0;changes=0
 while perf_counter()<deadline:
  changed=False
  for k,C in groups.items():
   if perf_counter()>=deadline:break
   h,t=A[k];old=Counter()
   for x,n in C.items():old[strip(x,h,t)]+=n
   remain=P.copy();remain.subtract(old);remain+=Counter()
   Z=[]
   for a,b in cut_options(C):
    if perf_counter()>=deadline:break
    Q=remain.copy()
    for x,n in C.items():Q[strip(x,a,b)]+=n
    D=dict(A);D[k]=(a,b);v=pool_price(Q,D);checks+=1
    if v<cur:Z.append((v,a,b,Q,D))
   if Z:
    z=min(Z,key=lambda z:z[:3]);cur,P,A=z[0],z[3],z[4];changes+=1;changed=True
  if not changed:break
 return A,dict(base=base,bytes=cur,checks=checks,accepted=changes)
def raw_base(y):return F(1,1<<(9*len(y)+1))
def offwire(Y):
 C=Counter(Y);w=b'OFF1'+put(len(C))+b''.join(field(y)+put(n)for y,n in sorted(C.items()));return w,C
def offprob(C,y,N):return (C.get(y,0)+raw_base(y))/(N+1)
def rawlaw(q,y,N):return (N*q+raw_base(y))/(N+1)
def score(P):
 R=Counter()
 for p in P:
  assert p>0;R[p.denominator]+=1;R[p.numerator]-=1
 return bounded(R.items(),F(1,4))[:2]
def entropy(D):
 R=Counter()
 for C in D.values():
  n=sum(C.values());R[n]+=n
  for v in C.values():R[v]-=v
 return bounded(R.items(),F(1,4))[:2]
class Role:
 def __init__(self,S,Q,u,v,r,a,b,A):
  self.S=S;self.Q=Q;self.u=u;self.v=v;self.r=r;self.a=a;self.b=b;self.A=A
 def pack(self):
  z=b'RGP1'+field(self.S.pack())+field(self.Q.pack())+b''.join(put(j)for j in (self.u,self.v,self.r,self.a,self.b))+put(len(self.A))
  for (k,i,p),(h,t) in sorted(self.A.items()):z+=bytes([k])+put(i)+put(p)+field(h)+field(t)
  return z
 @classmethod
 def read(cls,z):
  assert z[:4]==b'RGP1';p=4;w,p=readfield(z,p);S=Schema.read(w);w,p=readfield(z,p);Q=Schema.read(w);v=[]
  for _ in range(5):j,p=get(z,p);v.append(j)
  u,y,r,a,b=v;assert len({u,y,r})==3 and max(u,y,r)<S.m and a!=b and max(a,b)<Q.m
  n,p=get(z,p);A={}
  for _ in range(n):
   k=z[p];p+=1;i,p=get(z,p);j,p=get(z,p);h,p=readfield(z,p);t,p=readfield(z,p);key=(k,i,j);assert key not in A;A[key]=(h,t)
  M=cls(S,Q,*v,A);assert p==len(z)and M.pack()==z;return M
 def get(self,k,i,p,x):
  h,t=self.A.get((k,i,p),(b'',b''));return strip(x,h,t)
 def label(self,y):return self.get(2,0,0,y)
 def parse(self,s,q):
  if s is None or q is None or len(q)!=1 or not all(isinstance(x,tuple)for x in s+q):return None
  E=[]
  for j,x in enumerate(s):
   p=pos(j,len(s));e=(self.get(0,self.u,p,x[self.u]),self.get(0,self.v,p,x[self.v]),self.get(0,self.r,p,x[self.r]))
   if None in e:return None
   E.append(e)
  u=self.get(1,self.a,0,q[0][self.a]);v=self.get(1,self.b,0,q[0][self.b])
  if u is None or v is None:return None
  return E,u,v
def describe(R,I,Y,deadline):
 E=[];S=set();Z=[];cap=max(1,int(next(x.split()[1]for x in open("/proc/meminfo")if x.startswith("MemAvailable:")))*1024//2//len(I))
 for s,q in I:
  if perf_counter()>=deadline:return None
  z=R.parse(s,q);E.append(z)
  if z:S.update(l for u,v,l in z[0])
 for y in Y:
  z=R.label(y)
  if z is None:return None
  Z.append(z);S.add(z)
 S=tuple(sorted(S));sid={s:i for i,s in enumerate(S)};G=defaultdict(lambda:[0]*len(S));H=defaultdict(Counter);out=[];depth=Counter()
 for z,y,rawy in zip(E,Z,Y):
  if perf_counter()>=deadline:return None
  if z is None:out.append((None,None,None,None,sid[y]));H[None][rawy]+=1;depth['fallback']+=1;continue
  g,s,t=z;g=tuple((u,v,sid[l])for u,v,l in g)
  L,_,one,pair,d=path_stats(g,s,t,cap)
  depth['descriptor_cap' if L not in (None,0) and d is None else str(L)]+=1;out.append((d,features(g,L,pair),one,pair,sid[y]));H[d][rawy]+=1
  if d is not None:G[d][sid[y]]+=1
 return S,G,H,out,depth
def head_predictions(M,D,out,Y,C,N,kind,deadline=float('inf'),laws=None):
 if kind=='compose':
  Q=laws
  if Q is None:Q,s=exact_laws(M,D,deadline)
  if Q is None:return None
 else:Q=None
 P=[]
 for z,y in zip(out,Y):
  if perf_counter()>=deadline:return None
  if kind=='compose':p=offprob(C,y,N)if z[0] is None else rawlaw(Q[z[0]][z[-1]],y,N)
  elif kind=='lookup':p=offprob(C,y,N)if z[0] is None else rawlaw(M.predict(z[0])[z[-1]],y,N)
  elif kind=='bag':p=offprob(C,y,N)if z[1] is None else rawlaw(M.predict(z[1])[z[-1]],y,N)
  else:raise ValueError(kind)
  P.append(p)
 return P
def rscore(D,Q,M,Yraw,N):
 R=Counter()
 for d,c in D.items():
  for j,n in enumerate(c):
   if n:
    p=rawlaw(Q[d][j],Yraw[j],N);R[p.denominator]+=n;R[p.numerator]-=n
 return R
def fit_reserved(M,D,raw_atoms,N,deadline):
 P,base=exact_laws(M,D,deadline);A=[];checked=0
 if P is None:return M,None,dict(status='unresolved initial')
 R0=rscore(D,P,M,raw_atoms,N);initial=bounded(R0.items(),F(1,4))[:2];initial_bytes=len(M.wire());Dop={d:c for d,c in D.items()if len(d[0][0])>=2}
 while Dop and perf_counter()<deadline:
  E,S=inside_outside(M,Dop,deadline)
  if E is None:break
  cand,complete=propose_rows(M,E,8,deadline)
  if not cand:break
  menu=[cand]+[[z]for z in cand]if len(cand)>1 else[cand];win=False
  for a in menu:
   if perf_counter()>=deadline:break
   rows=dict(M.rows)
   for _,p,z in a:
    if z is None:rows.pop(p,None)
    else:rows[p]=z
   X=decode(Model(M.symbols,M.base,rows).wire());Q,s=exact_laws(X,D,deadline)
   if Q is None:break
   R=rscore(D,Q,X,raw_atoms,N);g=R0.copy();g.subtract(R);g[2]-=8*(len(field(X.wire()))-len(field(M.wire())));checked+=1
   l,u,_=bounded(g.items(),F(1,4))
   if l>0:
    A.append(dict(updated=len(a),paid_gain=list(map(float,(l,u))),bytes=len(X.wire())));M=X;P=Q;R0=R;win=True;break
  if not win:break
 return M,P,dict(status='finite offered reserved exact fit',accepted=A,checked=checked,rowless_valid_NLL=[str(x)for x in initial],rowless_head_bytes=initial_bytes)
def build_controls(S,Z,Y):
 A=tuple(sorted(set(Y)));idx={y:i for i,y in enumerate(A)};counts=[0]*len(A);L={};B=[Counter()for _ in A];keys1=[];keys2=[]
 for z,y in zip(Z,Y):
  j=idx[y];counts[j]+=1;d,f=z[:2]
  k=desc_key(d,S)if d is not None else None;keys1.append(k)
  if k is not None:L.setdefault(k,[0]*len(A))[j]+=1
  q=feat_key(f,S)if f is not None else None;keys2.append(q)
  if q is not None:B[j].update(q)
 return RawLookup(A,counts,L),RawBag(A,counts,B),keys1,keys2

def control_predictions(M,K,Y,C,N,deadline):
 I={y:j for j,y in enumerate(M.Y)};Q={};P=[]
 for k,y in zip(K,Y):
  if perf_counter()>=deadline:return None
  if k is None:P.append(offprob(C,y,N));continue
  key=tuple(sorted(k.items()))if isinstance(k,Counter)else k
  if key not in Q:Q[key]=M.predict(k)
  P.append(rawlaw(Q[key][I[y]],y,N))
 return P
def main(inp,ans,source,query,out,seconds):
 t=perf_counter();end=t+float(seconds);assert hashlib.sha256(Path(inp).read_bytes()).hexdigest()=="e3165fab61cb349f0d5371d557a8282dc12f959b27e208a34c17eb01179bcf61" and hashlib.sha256(Path(ans).read_bytes()).hexdigest()=="0d544db620e36cb5783c6c320ae5347b9265e56f474accea160c59d172392281";I,Y=read_frames(inp,ans);N=len(I);assert hashlib.sha256(Path(source).read_bytes()).hexdigest()=='a8a717f7f2d006fe09671b474a1663618ea5255c221f8a3125cde0fdf76fe384' and hashlib.sha256(Path(query).read_bytes()).hexdigest()=='22b824c13246f5c2d48cc01c67faba270c82f31e1cdbb27a139ec45dfdb69886';S0=Schema.read(Path(source).read_bytes());Q0=Schema.read(Path(query).read_bytes());P=[(S0.split(r['source']),Q0.split(r['query']))for r in I];O,C=offwire(Y);base=score([offprob(C,y,N)for y in Y]);basePaid=(base[0]+8*len(O),base[1]+8*len(O));groups=defaultdict(Counter)
 for s,q in P:
  if s is not None and all(isinstance(x,tuple)for x in s):
   for j,row in enumerate(s):
    for i,x in enumerate(row):groups[0,i,pos(j,len(s))][x]+=1
  if q is not None and len(q)==1 and isinstance(q[0],tuple):
   for i,x in enumerate(q[0]):groups[1,i,0][x]+=1
 groups[2,0,0].update(Y)
 # Role assignment all permutations after source-only parser freeze.
 # Compute one pooled lexical alignment per unordered source/query column
 # group (orientation does not alter alignment). Actual labels only for
 # relation/answer atom spelling alignment and subsequent end loss.
 roles=[];Alog=[]
 for us in combinations(range(S0.m),2):
  for rr in range(S0.m):
   if rr in us:continue
   for qq in combinations(range(Q0.m),2):
    if perf_counter()>=end:break
    G={k:c for k,c in groups.items()if(k[0]==0 and k[1]in us)or(k[0]==1 and k[1]in qq)}
    V,L=align(G,end);H,J=align({k:c for k,c in groups.items()if(k[0]==0 and k[1]==rr)or k[0]==2},end);F0={**V,**H};Alog.append(dict(fields=[list(us),rr,list(qq)],node_align=L,relation_align=J))
    for u,v in (us,us[::-1]):
     for a,b in (qq,qq[::-1]):
      if perf_counter()>=end:break
      R=Role(S0,Q0,u,v,rr,a,b,F0);T=describe(R,P,Y,end)
      if T is None:continue
      S,D,H,Z,dep=T;l,h=entropy(H);wire=R.pack();lb=l+8*(len(wire)+len(O))
      r=dict(role=[u,v,rr,a,b],parser_role_bytes=len(wire),oracle_NLL_lower=float(l),oracle_paid_lower=float(lb),depth=dict(dep),descriptors=len(D),symbols=len(S),excluded=lb>=basePaid[1]);roles.append((lb,R,T,r));print(json.dumps({'stage':'role','result':r}),flush=True)
 roles.sort(key=lambda x:x[0]);Rlog=[];winner=None;strong=basePaid;AR=[];all_roles=len(roles)==S0.m*(S0.m-1)*(S0.m-2)*Q0.m*(Q0.m-1);all_controls=all_roles;Gbest={}
 for lb,R,T,meta in roles:
  if perf_counter()>=end:all_controls=False;break
  S,D,H,Z,dep=T
  counts=[0]*len(S)
  for d,f,o,p,y in Z:counts[y]+=1
  L,B,Lk,Bk=build_controls(S,Z,Y);controls=[]
  for name,M,keys in [('lookup',L,Lk),('bag',B,Bk)]:
   P0=control_predictions(M,keys,Y,C,N,end)
   if P0 is None:all_controls=False;break
   x,y=score(P0);cp=b'RGC1'+field(R.pack())+field(O)+field(M.wire());fee=len(cp)
   controls.append(dict(name=name,bytes=fee,NLL=[float(x),float(y)],paid=[float(x+8*fee),float(y+8*fee)]))
   if x+8*fee<strong[0]:strong=(x+8*fee,y+8*fee)
   g=(x+8*fee,y+8*fee)
   if name not in Gbest or g[1]<Gbest[name][0][0]:Gbest[name]=(g,cp)
  print(json.dumps({'stage':'controls','role':meta['role'],'controls':controls}),flush=True)
  if len(controls)<2:break
  if not meta['excluded']and D and len(S)>=2:AR.append((lb,R,T,meta,counts,L,B,controls))
 # All role controls completed before candidate qualification; unvisited
 # role assignments remain explicit incomplete frontier.
 for lb,R,T,meta,counts,L,B,controls in AR:
  if perf_counter()>=end:break
  S,D,H,Z,dep=T;M=Model(S,normalize([2*n+1 for n in counts]),{});oh,ot=R.A.get((2,0,0),(b'',b''));raw_atoms=[oh+s+ot for s in S]
  M,Pfit,res=fit_reserved(M,D,raw_atoms,N,end)
  if Pfit is None:break
  # Reuse already exact final laws, not unnecessary chart replay.
  P0=[offprob(C,y,N)if z[0] is None else rawlaw(Pfit[z[0]][z[-1]],y,N)for z,y in zip(Z,Y)]
  x,y=score(P0);cp=b'RGC1'+field(R.pack())+field(O)+field(M.wire());fee=len(cp);g=(x+8*fee,y+8*fee)
  # Same physical head without repeated path composition.
  Pf=[]
  for z,y0 in zip(Z,Y):
   if z[0] is None:Pf.append(offprob(C,y0,N));continue
   d,f,o,p,j=z;depth=len(d[0][0]);q=flat(M,depth,o,p);Pf.append(rawlaw(q[j],y0,N))
  l,h=score(Pf);flatpaid=(l+8*fee,h+8*fee)
  fb=[offprob(C,y0,N)for z,y0 in zip(Z,Y) if z[0] is None];f0=score(fb);i0=[F(q)for q in res['rowless_valid_NLL']];fhead=res['rowless_head_bytes'];rowlessfee=len(b'RGC1'+field(R.pack())+field(O))+len(put(fhead))+fhead;rowless=(f0[0]+i0[0]+8*rowlessfee,f0[1]+i0[1]+8*rowlessfee);record=dict(role=meta,controls=controls,compose=dict(bytes=fee,NLL=[float(x),float(y)],paid=list(map(float,g)),rows=len(M.rows),fit=res),same_code_flat_paid=list(map(float,flatpaid)),rowless_paid=list(map(float,rowless)));Rlog.append(record);print(json.dumps({'stage':'compose','result':record}),flush=True)
  if all_controls and not dep.get('descriptor_cap',0) and M.rows and g[1]<min(strong[0],basePaid[0],flatpaid[0],rowless[0]) and (winner is None or g[1]<winner[0][0]):winner=(g,cp,R,M,L,B)
  if winner:break # one qualifying complete model, further op search unresolved
 result=dict(scope='same retained TRAIN raw labels only after source-only schema; full raw reserve and fallback',rows=N,OFF_bytes=len(O),OFF_paid=list(map(float,basePaid)),roles=[r[3]for r in roles],alignment=Alog,completed=Rlog,all_role_assignments_complete=all_roles,all_role_controls_complete=all_controls,accepted=winner is not None,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if winner:
  g,cp,R,M,L,B=winner;assert Role.read(R.pack()).pack()==R.pack();Path(out+'_composition.bin').write_bytes(cp)
  for n,(iv,w) in Gbest.items():Path(out+'_'+n+'.bin').write_bytes(w)
  Path(out+'_OFF.bin').write_bytes(O);result['composition_sha']=hashlib.sha256(cp).hexdigest();result['paid_gain']=[float(basePaid[0]-g[1]),float(basePaid[1]-g[0])]
 Path(out+'.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items()if k not in ('roles','alignment','completed')}),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
