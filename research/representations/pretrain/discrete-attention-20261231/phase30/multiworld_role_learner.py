"""Native input-span role selection + same latent program across worlds.
Inputs are neutral evaluator-authored raw q/table/answer groups; no SQL.
"""
import base64,json,time,math,struct,hashlib,re,sys
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
import numpy as np
from native_span_roles import spans,role_sets,terms,exact_output,exact_pointer
from wtq_grouped_attention import Base,LOG2,fitmix,trans,obj,lexical,prior
from wtq_grouped_deploy import RawBase

def read(path):
 z=json.loads(Path(path).read_text());z=z['groups']if isinstance(z,dict)else z;D=[]
 for x in z:
  q=base64.b64decode(x['question']);W=[(base64.b64decode(w['table']),base64.b64decode(w['answer']))for w in x['worlds']];assert W;D.append((x['group'],q,W))
 return D

def logsum(g,x,n):
 if not len(x):return np.full(n,-np.inf)
 m=np.full(n,-np.inf);np.maximum.at(m,g,x);v=np.zeros_like(x);ok=np.isfinite(m[g]);np.subtract(x,m[g],out=v,where=ok);np.exp(v,out=v,where=ok);v[~ok]=0.;s=np.bincount(g,weights=v,minlength=n)
 with np.errstate(divide='ignore',invalid='ignore'):return np.where(s>0,m+np.log(s),-np.inf)

class Batch:
 def __init__(self,D,B):
  self.D=D;F=[];sp_doc=[];S=[[]for _ in range(4)];G=[[]for _ in range(4)];Dsz=[[]for _ in range(4)];first=[[]for _ in range(4)];last=[[]for _ in range(4)];cards=[[]for _ in range(4)];cardmap=[{}for _ in range(4)];ctarget=[[]for _ in range(4)];aliasW=[];aliasR=[];aliasC=[];r0=c0=0;self.worlds=[];self.gidx=[];self.qg=[];self.wq=[];self.goff=[0];self.lB=[];self.cardpairs={};self.target=[]
  for k,(gid,q,worlds)in enumerate(D):
   self.qg.append(set(terms(q)))
   for raw,y in worlds:
    t=len(self.worlds);T=[r.split(b'\t')for r in raw.splitlines()];R=len(T);C=len(T[0]);assert R and C and all(len(r)==C for r in T);V=[a for r in T for a in r];rr=[i//C for i in range(R*C)];cc=[i%C for i in range(R*C)];h=[i<C for i in range(R*C)];z=spans(q,V,rr,cc,h);X=role_sets(z,rr,cc,h);self.worlds.append((q,V,R,C,h,y,gid));self.gidx.append(k);self.wq.append(self.qg[-1]);self.lB.append(B.log(y));self.target.append(y)
    a=len(F);F.extend(s.features for s in z);sp_doc.extend([t]*len(z));n=None
    try:n=int(y);n=n if n>=0 and str(n).encode()==y else None
    except ValueError:pass
    for j,sets in enumerate(X):
     for role,g in enumerate(sets):
      base=r0 if role<2 else c0;S[role].extend([a+j]*len(g));G[role].extend(base+i for i in g);Dsz[role].extend([len(g)]*len(g));first[role].append(base+min(g));last[role].append(base+max(g));d=cardmap[role];cards[role].append(d.setdefault((t,len(g)),len(d)))
    for role in range(4):ctarget[role].append(cardmap[role].get((t,n),-1))
    for i,v in enumerate(V):
     if v==y:aliasW.append(t);aliasR.append(r0+rr[i]);aliasC.append(c0+cc[i])
    r0+=R;c0+=C
   self.goff.append(len(self.worlds))
  self.F=np.array(F,np.int32);self.sp_doc=np.array(sp_doc,np.int32);self.gidx=np.array(self.gidx,np.int32);self.goff=np.array(self.goff,np.int32);self.W=len(self.worlds);self.N=len(D);self.lB=np.array(self.lB);self.S=[np.array(x,np.int32)for x in S];self.G=[np.array(x,np.int32)for x in G];self.logsz=[np.log(np.array(x,np.float64))for x in Dsz];self.first=[np.array(x,np.int32)for x in first];self.last=[np.array(x,np.int32)for x in last];self.cards=[np.array(x,np.int32)for x in cards];self.cardmap=cardmap;self.ctarget=[np.array(x,np.int32)for x in ctarget];self.aliasW=np.array(aliasW,np.int32);self.aliasR=np.array(aliasR,np.int32);self.aliasC=np.array(aliasC,np.int32);self.nr=r0;self.nc=c0
  pairs={}
  for r in range(2):
   for c in range(2,4):
    A=defaultdict(list);Z=[];W=[];V=[]
    for (w,n),i in cardmap[c].items():A[w].append((n,i))
    for (w,n),i in cardmap[r].items():
     for m,j in A[w]:
      if str(n*m).encode()==self.target[w]:Z.append(w);W.append(i);V.append(j)
    pairs[(r,c)]=(np.array(Z,np.int32),np.array(W,np.int32),np.array(V,np.int32))
  self.pairs=pairs;self.lexg=self.lex(self.qg);self.lexw=self.lex(self.wq)
 def lex(self,Q):
  z=defaultdict(list)
  for i,t in enumerate(Q):
   for w in t:z[w].append(i)
  return {w:np.array(x,np.int32)for w,x in z.items()}
 def role(self,r,theta):
  x=(self.F@theta).astype(np.float64)*LOG2;z=logsum(self.sp_doc,x,self.W);p=x-z[self.sp_doc];n=self.nr if r<2 else self.nc;return dict(normal=logsum(self.G[r],p[self.S[r]]-self.logsz[r],n),first=logsum(self.first[r],p,n),last=logsum(self.last[r],p,n),card=logsum(self.cards[r],p,len(self.cardmap[r])))
 def prob(self,p,a):
  if p[0]=='L':return np.array([0. if v==p[1]else -np.inf for v in self.target])
  r,c,e=p
  if e in (1,2):
   j=r if e==1 else c;I=self.ctarget[j];v=np.full(self.W,-np.inf);ok=I>=0;v[ok]=a[j]['card'][I[ok]];return v
  if e==3:
   w,i,j=self.pairs[r,c];return logsum(w,a[r]['card'][i]+a[c]['card'][j],self.W)
  R=a[r]['first' if e==4 else 'last'if e==5 else 'normal'];C=a[c]['first'if e==6 else 'last'if e==7 else 'normal'];return logsum(self.aliasW,R[self.aliasR]+C[self.aliasC],self.W)
 def collapse(self,log,tied):return np.add.reduceat(log,self.goff[:-1]) if tied else log

def programs(B):
 P=[]
 for r in range(2):P.append((r,2,1))
 for c in range(2,4):P.append((0,c,2))
 for r in range(2):
  for c in range(2,4):
   for e in (0,3,4,5,6,7):P.append((r,c,e))
 return P+[('L',x)for x in sorted(set(B.target))]
def descriptor(p):return b'\x01'+struct.pack('<H',len(p[1]))+p[1]if p[0]=='L'else bytes([0,*p])
def wire(theta,k,P,noise,F):
 z=[int(v)+7 for h in theta for v in h];b=bytearray(b'WMP1')+bytes([noise])+bytes(z[i]|(z[i+1]<<4)for i in range(0,len(z),2));b+=struct.pack('<HH',len(P),int(k[0]));
 for p,w in zip(P,k[1:]):b+=descriptor(p)+struct.pack('<H',int(w))
 b+=struct.pack('<I',len(F))
 for s,j,x in F:
  a=s.encode();b+=struct.pack('<H',len(a))+a+struct.pack('<HB',j,int(x>0))
 return bytes(b)

def rows(B,role,P,noise,tied):
 cols=[B.collapse(B.lB,tied)]
 for p in P:
  z=B.prob(p,role)
  if noise==0:z=B.lB
  elif noise<256:z=np.logaddexp(z+math.log(noise/256),B.lB+math.log1p(-noise/256))
  cols.append(B.collapse(z,tied))
 return np.column_stack(cols)
def stable(L):
 z=L.max(axis=1);return np.exp(L-z[:,None]),z

def fit_active(B,A,theta,k,P,Cand,noise,tied,deadline):
 L=rows(B,A,P,noise,tied);M,z=stable(L);k,ll=fitmix(M,z,k,deadline);trail=[];cache={}
 def prune(P,k,L):
  keep=[j for j,v in enumerate(k)if v or j==0];return [P[j-1]for j in keep[1:]],k[keep],L[:,keep]
 P,k,L=prune(P,k,L)
 while time.perf_counter()<deadline and len(P)<255:
  W=len(wire(theta,k,P,noise,[]));best=None
  for p in Cand:
   if p in P:continue
   if time.perf_counter()>=deadline:break
   if p not in cache:cache[p]=rows(B,A,[p],noise,tied)[:,-1]
   l=cache[p];N,x=stable(np.column_stack([L,l]));q=np.r_[k,0];d=(len(wire(theta,q,P+[p],noise,[]))-W)*8*LOG2
   for i,v in enumerate(k):
    if not v:continue
    m,s=trans(N,x,q,i,len(q)-1)
    for a in {int(m),int(v)}:
     if not a:continue
     Q0=q.copy();Q0[i]-=a;Q0[-1]+=a;u,kk,LL=prune(P+[p],Q0,np.column_stack([L,l]));score=obj(N,x,Q0);price=(len(wire(theta,kk,u,noise,[]))-W)*8*LOG2;g=score-ll-price
     if g>0 and(best is None or g>best[0]):best=(g,p,i,a,l)
  if best is None:break
  g,p,i,m,l=best;P=P+[p];k=np.r_[k,m];k[i]-=m;L=np.column_stack([L,l]);M,z=stable(L);k,ll=fitmix(M,z,k,deadline);P,k,L=prune(P,k,L);trail.append((repr(p),k.tolist(),ll,g));print('PROGRAM',tied,trail[-1],flush=True)
 return P,k,ll,trail

def optimize(B,tied,budget):
 st=time.perf_counter();D=st+budget;theta=np.zeros((4,9),np.int32);A=[B.role(r,theta[r])for r in range(4)];Cand=programs(B);noise=255;P,k,ll,T=fit_active(B,A,theta,[256],[],Cand,noise,tied,D);trail=[]
 # Coordinate replacement of all tied uses. No label-aware pointer selection.
 while time.perf_counter()<D:
  progress=False
  for r in range(4):
   active=any(p[0]!='L' and (r==p[0] and p[2]!=2 or r==p[1] and p[2]!=1)for p in P)
   if not active:continue
   for j in range(9):
    if time.perf_counter()>=D:break
    best=(ll,int(theta[r,j]),None)
    for v in range(-7,8):
     if v==theta[r,j]or time.perf_counter()>=D:continue
     x=theta[r].copy();x[j]=v;u=B.role(r,x);AA=list(A);AA[r]=u;L=rows(B,AA,P,noise,tied);M,z=stable(L);l=obj(M,z,k)
     if l>best[0]:best=(l,v,u)
    if best[2]is not None:
     theta[r,j]=best[1];A[r]=best[2];ll=best[0];progress=True;trail.append((r,j,int(theta[r,j]),ll));print('ROLE',tied,trail[-1],flush=True)
  if not progress:break
  # Gate grid conditional on incumbent programs and tickets, exact finite proposal.
  for v in range(256):
   if time.perf_counter()>=D:break
   M,z=stable(rows(B,A,P,v,tied));l=obj(M,z,k)
   if l>ll:ll=l;noise=v
  M,z=stable(rows(B,A,P,noise,tied));k,ll=fitmix(M,z,k,D)
 # Drop inactive programs and fit word-dependent priors, both arms same feature ABI.
 F=[];Tlex=[];keep=[j for j,v in enumerate(k)if v or j==0];P=[P[j-1]for j in keep[1:]];k=k[keep]
 if not P:return theta,noise,P,k,F,dict(programs=T,roles=trail,lexical=Tlex,seconds=time.perf_counter()-st)
 # Local lexical candidate scores computed directly on actual mode matrix.
 L=rows(B,A,P,noise,tied);M,z=stable(L);with_err=np.full(len(k),-np.inf);np.log(k,out=with_err,where=k>0);lp=np.tile(with_err,(len(L),1));lex=B.lexg if tied else B.lexw;used=set();R=[(w,I)for w,I in lex.items()if len(I)>8*(len(w.encode())+5)]
 def calc(I):
  x=lp[I];a=np.exp(x-x.max(axis=1,keepdims=True));a/=a.sum(axis=1,keepdims=True);p=a*M[I];p/=p.sum(axis=1,keepdims=True);return a,p
 I=np.arange(len(L));a,p=calc(I)
 while time.perf_counter()<D:
  best=None
  for w,I in R:
   if time.perf_counter()>=D:break
   for s in(-1,1):
    v=2.**s-1.;G=(np.log1p(v*p[I])-np.log1p(v*a[I])).sum(axis=0);cost=8*LOG2*(len(w.encode())+5)
    for j in np.argsort(G)[::-1]:
     g=float(G[j])-cost
     if g<=0:break
     if(w,int(j))not in used and (best is None or g>best[0]):best=(g,w,I,int(j),s)
  if best is None:break
  g,w,I,j,s=best;F.append((w,j,s));used.add((w,j));lp[I,j]+=s*LOG2;a[I],p[I]=calc(I);Tlex.append((w,j,s,g));print('LEX',tied,Tlex[-1],flush=True)
 return theta,noise,P,k,F,dict(programs=T,roles=trail,lexical=Tlex,seconds=time.perf_counter()-st)

def exact_metrics(B,base,model):
 theta,noise,P,k,F=model;C=Counter();qB=RawBase(base.wire());bm=qB.mode();groups=defaultdict(list);nll=0.;joint=0.;J={}
 for i,(q,V,R,C0,H,y,g) in enumerate(B.worlds):
  words=set(terms(q));e=[0]*len(k)
  for w,j,s in F:
   if w in words:e[j]+=s
  m=min(e);a=[int(v)<<(x-m)for x,v in zip(e,k)];z=sum(a);a=[Q(x,z)for x in a];out=defaultdict(Q);b=a[0];b0=qB.p(y);raw=[b0]
  rr=[j//C0 for j in range(R*C0)];cc=[j%C0 for j in range(R*C0)];Z=spans(q,V,rr,cc,H);SS=role_sets(Z,rr,cc,H);roles=[exact_pointer(Z,SS,r,theta[r].tolist(),R,C0)for r in range(4)];cache={}
  def native(p):
   if p in cache:return cache[p]
   r,c,e=p;A=roles[r];B0=roles[c];out=defaultdict(Q)
   if e in (1,2):out.update({str(n).encode():v for n,v in (A if e==1 else B0)[1].items()})
   elif e==3:
    for n,u in A[1].items():
     for m,v in B0[1].items():out[str(n*m).encode()]+=u*v
   else:
    x=A[2]if e==4 else A[3]if e==5 else A[0];z=B0[2]if e==6 else B0[3]if e==7 else B0[0]
    for i0,v in enumerate(V):out[v]+=x[rr[i0]]*z[cc[i0]]
   assert sum(out.values())==1;cache[p]=out;return out

  for j,p in enumerate(P):
   b+=a[j+1]*Q(256-noise,256);w=a[j+1]*Q(noise,256)
   if p[0]=='L':d={p[1]:Q(1)}
   else:d=native(p)
   raw.append(Q(noise,256)*d.get(y,Q(0))+Q(256-noise,256)*b0)
   for x,p0 in d.items():out[x]+=w*p0
  assert sum(out.values())+b==1;out.setdefault(bm,Q(0));ans=max(sorted(out),key=lambda x:out[x]+b*qB.p(x));ok=ans==y;g0=int(B.gidx[i]);groups[g0].append(ok);C['all']+=1;C['exact']+=ok;kind='original'if i==B.goff[g0]else'altered';C[kind+'_all']+=1;C[kind+'_exact']+=ok;prob=out[y]+b*b0;assert prob==sum(w*x for w,x in zip(a,raw));nll-=math.log(prob.numerator)-math.log(prob.denominator)
  if g0 not in J:J[g0]=(a,[Q(1)]*len(a))
  aa,mult=J[g0];assert a==aa
  for j,x in enumerate(raw):mult[j]*=x
 for a,p in J.values():
  z=sum(x*y for x,y in zip(a,p));assert z>0;joint-=math.log(z.numerator)-math.log(z.denominator)
 return dict(counts=dict(C),raw_independent_nll=nll,raw_tied_joint_nll=joint,all_world_queries_correct=sum(all(x)for x in groups.values()),queries=len(groups))

def small_control(path):
 D=read(path);B=Base([(q,'',y,g)for g,q,W in D for raw,y in W]);A=Batch(D,B);theta=np.zeros((4,9),np.int64);role=[A.role(r,theta[r])for r in range(4)];N=0;err=0.
 for p in [z for z in programs(A)if z[0]!='L']:
  v=A.prob(p,role)
  for i,(q,V,R,C,H,y,g)in enumerate(A.worlds):
   x=exact_output(q,V,R,C,H,theta.tolist(),p).get(y,Q(0));z=math.exp(v[i])if math.isfinite(v[i])else 0.;err=max(err,abs(float(x)-z));N+=1
 assert err<1e-12;print(dict(worlds=A.W,queries=A.N,controls=N,max_error=err))
def encodep(p):return ['literal',base64.b64encode(p[1]).decode()]if p[0]=='L'else list(p)
def decodep(p):return ('L',base64.b64decode(p[1]))if p[0]=='literal'else tuple(p)
def fit_file(path,budget,prefix):
 t=time.perf_counter();D=read(path);B=Base([(q,'',y,g)for g,q,W in D for _,y in W]);A=Batch(D,B);base=B.wire();Path(prefix+'_base.bin').write_bytes(base);split=dict(queries=A.N,worlds=A.W,table_content_groups=len({x[0]for x in D}),raw_input_sha=hashlib.sha256(Path(path).read_bytes()).hexdigest(),base_wire=len(base),spans=len(A.F),span_incidence=sum(map(len,A.S)),prep_seconds=time.perf_counter()-t);print('FIT_SOURCE',split,flush=True);arms=[];models=[]
 for tied,name in [(False,'independent'),(True,'tied')]:
  theta,noise,P,k,F,tr=optimize(A,tied,budget);w=wire(theta,k,P,noise,F);Path(prefix+'_'+name+'.bin').write_bytes(w);m=(theta,noise,P,k,F);models.append(m)
  a=dict(name=name,theta=theta.tolist(),noise=noise,programs=[encodep(p)for p in P],k=k.tolist(),features=F,wire=len(w),sha=hashlib.sha256(w).hexdigest(),trace=tr);arms.append(a)
  print('FIT_FROZEN_ARM',name,a['wire'],a['programs'],flush=True)
 freeze=dict(arms=arms,source=split,fit_seconds=time.perf_counter()-t,budget_each=budget,scope='SQUALL evaluator-generated raw TRAIN worlds only; program identities/model not SQL; reserve unopened');Path(prefix+'_freeze.json').write_text(json.dumps(freeze,indent=2));print('BOTH_FROZEN',[(a['name'],a['wire'])for a in arms],flush=True)
 for a,m in zip(arms,models):
  a['fit_exact']=exact_metrics(A,B,m);print('FIT_EXACT',a['name'],a['fit_exact'],flush=True)
 Path(prefix+'_fit_result.json').write_text(json.dumps(dict(freeze=freeze,seconds=time.perf_counter()-t),indent=2))
if __name__=='__main__':
 if len(sys.argv)>2 and sys.argv[1]=='fit':fit_file(sys.argv[2],float(sys.argv[3]),sys.argv[4])
 else:small_control(sys.argv[1])

