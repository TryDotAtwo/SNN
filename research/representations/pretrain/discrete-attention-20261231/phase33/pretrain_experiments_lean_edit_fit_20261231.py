"""FIT-only raw proof-state edit learners and strong raw retrieval control."""
import ctypes as ct,collections,hashlib,math,json,time,struct,sys,copy,resource
from pathlib import Path
from fractions import Fraction as F
import numpy as np
sys.path.insert(0,'/tmp/asta_jointcg.b4c1uA')
import qrnn as Q
sys.path.insert(0,'/tmp/asta_physical.NBqOr58O')
from physical_context import Model
ROOT=Path(__file__).resolve().parent;CAP=9330
D,C,I,R,T,J=range(6)
L=ct.CDLL(str(ROOT/'libedit.so'));P=ct.c_void_p
L.edit_eval.argtypes=[P,P,P,ct.c_int,P,P,P,ct.c_int,ct.c_int,ct.c_int,ct.c_int,P,P,P,P];L.edit_eval.restype=ct.c_int
def ptr(a):return P(a.ctypes.data)
def sha(b):return hashlib.sha256(b).hexdigest()
def ec(row,jump):
 a=[row[k]-1 if row[k]>0 else 0 for k in range(6)]
 assert all(0<=v<=15 for v in a)and (jump or row[J]==0)
 return bytes(a[k]|(a[k+1]<<4)for k in range(0,6,2))
def wire(m):
 g=m['gate']
 if not g:return b''
 # exact code chooses per-symbol vs grouped same-row representation by actual bytes.
 ov=m['overrides'];single=b''.join(bytes([k])+ec(v,m['jump'])for k,v in sorted(ov.items()))
 groups=collections.defaultdict(list)
 for k,v in ov.items():groups[tuple(v)].append(k)
 grouped=b''.join(bytes([len(ks)%256])+ec(row,m['jump'])+bytes(sorted(ks))for row,ks in sorted(groups.items()))
 us=bool(groups and len(grouped)<len(single));body=grouped if us else single
 return b'ETR1'+bytes([g,int(m['jump'])+2*us,int(m['jump'])])+struct.pack('<H',len(groups)if us else len(ov))+ec(m['default'],m['jump'])+bytes([(m['end'][I]-1)|((m['end'][T]-1)<<4)])+body
def full(base,provider):return b'LER1'+struct.pack('<II',len(base),len(provider))+base+provider if provider else base
def copy_score(s):
 r=Q.Score();r.N=s.N;r.S=s.S;r.Z=collections.Counter(s.Z);return r
def factor(s,q):
 assert q>0;s.Z[q.numerator]-=1;s.Z[q.denominator]+=1
def priced(s,n):
 z=copy_score(s);z.S-=8*n;return z
def csign(new,old):
 if Q.cmp(new[0],old[1])>0:return 1
 if Q.cmp(new[1],old[0])<0:return -1
 return 0
def fracscale(m,e):
 if not m:return F(0)
 return F(int(m)<<int(e))if e>=0 else F(int(m),1<<(-int(e)))
def logs(z):
 a,e=z
 return np.array([math.log2(int(m))+int(k)if m else -math.inf for m,k in zip(a,e)],np.float64)*math.log(2)
def bestgate(lr):
 g=np.arange(1,256)/256
 A=np.logaddexp(np.log1p(-g[:,None]),np.log(g[:,None])+lr[None,:]).sum(axis=1)
 i=int(np.argmax(A));return i+1 if A[i]>0 else 0
def rowfit(c,active):
 c=np.asarray(c,np.float64);t=np.zeros(6,np.int64);t[active]=1;best=t.copy();opt=-math.inf
 N=float(c.sum())
 if not N:return t.tolist()
 for _ in range(len(active)*15+1):
  s=int(t.sum());v=sum(float(c[a])*math.log2(t[a]/s)for a in active)
  if v>opt:opt=v;best=t.copy()
  can=[a for a in active if t[a]<16]
  if not can:break
  a=max(can,key=lambda a:(float(c[a])*math.log2((t[a]+1)/t[a]),-a));t[a]+=1
 return best.tolist()
def expected_gain(c,new,old,active):
 s=sum(new);t=sum(old);return sum(float(c[a])*math.log2((new[a]*t)/(old[a]*s))for a in active)
class Data:
 def __init__(self,base):
  self.base=base;self.raw=np.frombuffer((ROOT/'train.bin').read_bytes(),np.uint8)
  self.length=np.array(json.loads((ROOT/'lengths.json').read_text()),np.uint32);self.slen=np.array(json.loads((ROOT/'source_lengths.json').read_text()),np.uint32)
  self.pos=np.frombuffer((ROOT/'positions.bin').read_bytes(),np.uint8);self.off=np.r_[0,np.cumsum(self.length,dtype=np.int64)]
  self.D=[bytes(self.raw[a:b])for a,b in zip(self.off,self.off[1:])];self.targets=[d[int(m)+1:]for d,m in zip(self.D,self.slen)]
  t=time.perf_counter();M=Model(base,1);self.bn,c=M.eval(self.raw,self.pos);M.close()
  z=Q.Score();z.N=int(self.raw.size)*8;z.S=-64*int(self.raw.size);z.Z=collections.Counter({int(i):-int(v)for i,v in enumerate(c)if i and v});self.rawscore=z
  self.B=[];self.logB=[]
  for i,m in enumerate(self.slen):
   a=int(self.off[i])+int(m)+1;b=int(self.off[i+1]);n=math.prod(map(int,self.bn[a:b]));p=F(n,1<<(64*(b-a)));self.B.append(p);self.logB.append(math.log(n)-64*(b-a)*math.log(2))
  self.logB=np.array(self.logB);self.prep_sec=time.perf_counter()-t;self.kernel_calls=collections.Counter()
 def call(self,m,mode,g=None):
  w=[m['default']];rowmap=np.zeros(256,np.uint16)
  for b,r in sorted(m['overrides'].items()):rowmap[b]=len(w);w.append(r)
  end=len(w);w.append(m['end']);a=np.asarray(w,np.uint8);M=np.empty(len(self.length),np.uint64);E=np.empty(len(self.length),np.int64)
  cnt=np.empty((257,6),np.float64) if mode==0 else None;weights=np.empty(self.raw.size,np.float64)if mode==0 else None
  t=time.perf_counter();v=L.edit_eval(ptr(self.raw),ptr(self.length),ptr(self.slen),len(M),ptr(self.bn),ptr(a),ptr(rowmap),len(w),end,m['gate']if g is None else g,mode,ptr(M),ptr(E),ptr(cnt)if cnt is not None else None,ptr(weights)if weights is not None else None)
  self.kernel_calls[str(mode)+'_calls']+=1;self.kernel_calls[str(mode)+'_sec']+=time.perf_counter()-t
  if v:raise RuntimeError('edit kernel status '+str(v))
  return (M,E),cnt,weights
 def bounds(self,m):
  a,*_=self.call(m,-1);b,*_=self.call(m,1)
  for x,y,u,v in zip(*a,*b):
   assert fracscale(x,y)<=fracscale(u,v)
  return a,b
 def pure(self,Z):
  out=[]
  for M,E in Z:
   s=Q.Score();s.N=len(M);s.S=sum(map(int,E))
   if not np.all(M):raise RuntimeError('zero lower pure score unresolved')
   for n in M:s.Z[int(n)]-=1
   out.append(s)
  return tuple(out)
 def fullscore(self,m,Z):
  provider=wire(m);cp=full(self.base,provider);g=F(m['gate'],256)
  result=[];raw=[]
  for M,E in Z:
   z=copy_score(self.rawscore)
   if g:
    for a,b,p in zip(M,E,self.B):factor(z,1-g+g*fracscale(a,b)/p)
   raw.append(z);result.append(priced(z,len(cp)))
  return tuple(result),tuple(raw),cp
 def eval(self,m):
  t=time.perf_counter();Z=self.bounds(m);m=copy.deepcopy(m);m['gate']=bestgate((logs(Z[0])+logs(Z[1]))/2-self.logB)
  s,r,cp=self.fullscore(m,Z);d=self.pure(Z)
  return dict(model=m,bounds=Z,score=s,raw=r,cp=cp,pure=d,sec=time.perf_counter()-t)
def init(jump,seed=None):
 a=[1,1,1,1,1,int(jump)];e=[0,0,1,0,1,0]
 if seed is not None:a=seed['default'][:];a[J]=1 if jump else 0;e=seed['end'][:]
 return dict(jump=jump,gate=0,default=a,end=e,overrides={})
def propose(m,cnt,context=False):
 active=list(range(6 if m['jump']else 5));n=copy.deepcopy(m);n['end']=rowfit(cnt[256],[I,T])
 if not context:
  n['default']=rowfit(cnt[:256].sum(axis=0),active);n['overrides']={};return n
 default=rowfit(cnt[:256].sum(axis=0),active);ov={};rest=[]
 for b,c in enumerate(cnt[:256]):
  r=rowfit(c,active)
  # Candidate row birth surrogate incremental 4-byte code. Exact full observed
  # comparator below is the only authority, not this local expected score.
  if r!=default and expected_gain(c,r,default,active)>32:ov[b]=r
  else:rest.append(c)
 n['default']=rowfit(np.sum(rest,axis=0)if rest else np.zeros(6),active)
 n['overrides']={b:r for b,r in ov.items()if r!=n['default']};return n
def summary(x,label,**kw):
 return dict(kind=label,gate=x['model']['gate'],jump=x['model']['jump'],overrides=len(x['model']['overrides']),wire=len(x['cp']),provider_wire=len(wire(x['model'])),
  paid_lo=x['score'][0].bits(),paid_hi=x['score'][1].bits(),raw_bits=x['raw'][0].bits(),pure_bits=x['pure'][0].bits(),
  sha256=sha(x['cp']),default=x['model']['default'],end=x['model']['end'],**kw)
def train(data,m,seconds,label,context=False):
 t=time.perf_counter();raw=priced(data.rawscore,len(data.base));cur=data.eval(m);ispaid=csign(cur['score'],(raw,raw))>0
 print(json.dumps(summary(cur,'INIT',arm=label,paid=ispaid,wall=time.perf_counter()-t)),flush=True)
 steps=0;accepted=0;paid_commits=0;stop='wall'
 while time.perf_counter()-t<seconds:
  p=time.perf_counter();_,cnt,weights=data.call(cur['model'],0,cur['model']['gate']if ispaid else 256);fb=time.perf_counter()-p
  n=propose(cur['model'],cnt,context)
  if n['default']==cur['model']['default']and n['overrides']==cur['model']['overrides']and n['end']==cur['model']['end']:stop='identical';break
  v=data.eval(n);steps+=1;positive=csign(v['score'],(raw,raw))>0
  sg=csign(v['score'],cur['score'])if ispaid else csign(v['pure'],cur['pure'])
  accept=(sg>0)if ispaid else(positive or sg>0)
  print(json.dumps(summary(v,'STEP',arm=label,step=steps,positive_paid=positive,accept=accept,sign=sg,accept_kind='true full paid'if ispaid else'pure conditional proposal or positive paid',fb_sec=fb,wall=time.perf_counter()-t)),flush=True)
  Q.LOGCACHE.clear()
  if not accept:stop='certified rejection or unresolved';break
  cur=v;accepted+=1;ispaid=ispaid or positive;paid_commits+=int(ispaid)
 # Re-evaluate final wire only with existing bounds and measured exact factors.
 (ROOT/(label+'.provider')).write_bytes(wire(cur['model']))
 (ROOT/(label+'.bin')).write_bytes(cur['cp'])
 (ROOT/(label+'.json')).write_text(json.dumps(cur['model']))
 print(json.dumps(summary(cur,'FIT',arm=label,paid=ispaid,attempted=steps,accepted=accepted,paid_commits=paid_commits,stop=stop,wall=time.perf_counter()-t,
  kernel=dict(data.kernel_calls),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
 return cur
def source_lookup(x,y):
 # Exact suffix automaton end-position successor counts on source+FE.
 x=x+b'\xfe';nxt=[{}];link=[-1];L=[0];occ=[0];last=0
 for c in x:
  u=len(nxt);nxt.append({});link.append(0);L.append(L[last]+1);occ.append(1);p=last
  while p>=0 and c not in nxt[p]:nxt[p][c]=u;p=link[p]
  if p>=0:
   q=nxt[p][c]
   if L[p]+1==L[q]:link[u]=q
   else:
    z=len(nxt);nxt.append(nxt[q].copy());link.append(link[q]);L.append(L[p]+1);occ.append(0)
    while p>=0 and nxt[p].get(c)==q:nxt[p][c]=z;p=link[p]
    link[q]=link[u]=z
  last=u
 for u in sorted(range(1,len(nxt)),key=lambda u:L[u],reverse=True):occ[link[u]]+=occ[u]
 state=0;size=0;out=[]
 for c in y:
  u=state
  while u and not nxt[u]:u=link[u]
  den=sum(occ[v]for v in nxt[u].values());assert den>0
  out.append((occ[nxt[u][c]]if c in nxt[u]else 0,den))
  while state and c not in nxt[state]:state=link[state];size=min(size,L[state])
  if c in nxt[state]:state=nxt[state][c];size+=1
  else:state=0;size=0
 return out
def retrieval(data):
 st=time.perf_counter();ratios=[];L0=[];per=[]
 for d,m,i in zip(data.D,data.slen,range(len(data.D))):
  m=int(m);x=d[:m];y=d[m+1:];a=source_lookup(x,y);p=int(data.off[i])+m+1;lr=[]
  for (h,k),n in zip(a,data.bn[p:p+len(y)]):
   r=F(h*(1<<64),k*int(n));ratios.append(r);lr.append(math.log(r.numerator)-math.log(r.denominator)if r else -math.inf)
  L0.extend(lr);per.append(len(y))
 alpha=bestgate(np.array(L0));g=F(alpha,256);pos=0;R0=[];local_log=[]
 for n in per:
  A=[1-g+g*r for r in ratios[pos:pos+n]];pos+=n
  z=F(math.prod(v.numerator for v in A),math.prod(v.denominator for v in A));R0.append(z);local_log.append(math.log(z.numerator)-math.log(z.denominator))
 local_log=np.array(local_log)
 # One best paid learned whole-literal atom, all candidates actually observed,
 # exact raw score acceptance vs local-only. No preselected terminal string.
 cand=collections.defaultdict(list)
 for i,y in enumerate(data.targets):cand[y].append(i)
 def cpwire(alpha,g,y):
  return b'RLP1'+bytes([alpha,g])+struct.pack('<I',len(y))+y if alpha or g else b''
 def score(alpha,beta,y):
  p=cpwire(alpha,beta,y);cp=full(data.base,p);z=copy_score(data.rawscore);b=F(beta,256)
  for i,r in enumerate(R0):
   u=(1-b)*r
   if beta and data.targets[i]==y:u+=b/data.B[i]
   factor(z,u)
  return priced(z,len(cp)),z,cp
 raw=priced(data.rawscore,len(data.base));s,r,cp=score(alpha,0,b'')
 if Q.cmp(s,raw)<0:alpha=0;s,r,cp=copy_score(raw),copy_score(data.rawscore),data.base;R0=[F(1)]*len(per);local_log=np.zeros(len(per))
 best=None;bestgain=0.
 for y,ix in cand.items():
  l=np.full(len(per),-math.inf);l[ix]=-data.logB[ix]-local_log[ix];beta=bestgate(l)
  if beta:
   v=beta/256;gain=float(np.logaddexp(math.log1p(-v),math.log(v)+l).sum()/math.log(2))-8*(len(cpwire(alpha,beta,y))-len(cpwire(alpha,0,b'')))
   if gain>bestgain:bestgain=gain;best=(y,beta)
 if best is not None:
  z,u,c=score(alpha,best[1],best[0])
  if Q.cmp(z,s)>0:s,r,cp=z,u,c;chosen=(best[1],len(best[0]),len(cand[best[0]]))
  else:chosen=None
 else:chosen=None
 (ROOT/'retrieval.bin').write_bytes(cp)
 print(json.dumps(dict(kind='RETRIEVAL',alpha=alpha,literal_choice=chosen,raw_bits=r.bits(),paid=s.bits(),wire=len(cp),provider_wire=len(cp)-len(data.base)-12if cp!=data.base else 0,
  sha256=sha(cp),wall=time.perf_counter()-st,distinct_candidates=len(cand))),flush=True)
 return s,r,cp
if __name__=='__main__':
 mode=sys.argv[1];data=Data((ROOT/'shared_base/base.bin').read_bytes())
 print(json.dumps(dict(kind='BASE',wire=len(data.base),raw_bits=data.rawscore.bits(),prep=data.prep_sec)),flush=True)
 if mode=='retrieval':retrieval(data)
 elif mode=='mono':train(data,init(False),float(sys.argv[2]),'mono')
 elif mode=='jump':train(data,init(True,json.loads((ROOT/'mono.json').read_text())),float(sys.argv[2]),'jump')
 elif mode=='context':
  n=json.loads((ROOT/(sys.argv[3]+'.json')).read_text());train(data,n,float(sys.argv[2]),'context',True)

