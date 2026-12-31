"""Executable Q-only operation policy with exact tied ternary feature edits.
Training labels are latent acceptable references derived from verified raw traces.
No official GSM8K TEST, no SVAMP results, no hidden problem labels.
"""
import sys,math,json,time,hashlib,gzip,collections,itertools,re,struct
from fractions import Fraction
from collections import defaultdict,Counter
from gsm_question_route import read_docs,split,token,lex_values,learn_features,eval_program,code,mode
from gsm_raw_arithmetic import OPS,apply,uv,field
STOP=10
def newsplit(q):return int.from_bytes(hashlib.sha256(b'QPA1\0'+b' '.join(token(q))).digest(),'big')%5
def K(tag,*p):
 return tag+b''.join(field(x if isinstance(x,bytes) else uv(x) if isinstance(x,int) else str(x).encode()) for x in p)
def flatten(P,qs):
 """Postorder binary program with acceptable reference sets, verified actual values."""
 steps=[];values=[];last={}
 def value(ref):
  tt,v=ref
  return qs[v] if tt=='q' else values[v] if tt=='r' else Fraction(v)
 def remap(rr):
  return tuple((tt,last[v]) if tt=='r' else (tt,v) for tt,v in rr)
 def go(t,rr):
  if isinstance(t,int):return remap(rr[t])
  op,a,b=t;A=go(a,rr);B=go(b,rr)
  av={value(x) for x in A};bv={value(x) for x in B}
  if len(av)!=1 or len(bv)!=1:raise ValueError('nonidentified observed training value')
  val=apply(OPS[op],next(iter(av)),next(iter(bv)))
  if val is None:raise ValueError('invalid training calculation')
  i=len(steps);steps.append((op,A,B,val));values.append(val);return (('r',i),)
 for j,(t,rr) in enumerate(P[1]):
  z=go(t,rr);assert len(z)==1 and z[0][0]=='r';last[j]=z[0][1]
 return steps,(('r',last[len(P[1])-1]),)
class Info:
 def __init__(self,q,phrases):
  self.q=q;self.ts=token(q);self.qs=lex_values(q);self.n=len(self.qs)
  # Global recurring unigrams and exact neighboring pairs, a declared minimal
  # lexical action representation; no known words or output labels.
  self.glob=tuple(sorted(set(K(b'w',x) for x in self.ts if (x,) in phrases)|set(K(b'p',*x) for x in zip(self.ts,self.ts[1:]) if x in phrases)))
  self.anchor=[]
  for i,t in enumerate(self.ts):
   if t!=b'\0':continue
   f=set()
   # All recurrent anchored suffix/prefix expressions; stop after first
   # unsupported prefix by downward closure of recurrence.
   for j in range(i,-1,-1):
    x=self.ts[j:i+1]
    if x not in phrases:break
    f.add(K(b'L',*x))
   for j in range(i+1,len(self.ts)+1):
    x=self.ts[i:j]
    if x not in phrases:break
    f.add(K(b'R',*x))
   self.anchor.append(tuple(sorted(f)))
  assert len(self.anchor)==self.n,(len(self.anchor),self.n)
def feats(head,I,prev,op,role,a):
 n=I.n;t=len(prev);last=prev[-1] if prev else STOP
 if head=='op':
  o=a;z=[K(b'A',o),K(b'B',o,n),K(b'C',o,t),K(b'D',o,last),K(b'E',o,n,t)]
  z.extend(K(b'F',o,w) for w in I.glob)
  return z
 if head=='literal':
  v=str(a)
  z=[K(b'H',op,role,v),K(b'I',role,v),K(b'J',v)]
  z.extend(K(b'K',op,role,v,w) for w in I.glob)
  return z
 tt,i=a;typ=tt.encode()
 z=[K(b'M',op,role,typ),K(b'N',role,typ),K(b'O',op,role,typ,i),K(b'P',role,typ,i),K(b'Q',op,role,n,t,typ)]
 if tt=='q':
  z.extend((K(b'R',op,role,n-1-i),K(b'S',role,n-1-i)))
  z.extend(K(b'T',op,role,w) for w in I.anchor[i]);z.extend(K(b'U',role,w) for w in I.anchor[i])
  z.extend(K(b'V',role,i,w) for w in I.glob)
 elif tt=='r':
  z.extend((K(b'W',op,role,t-1-i),K(b'X',role,t-1-i),K(b'Y',op,role,prev[i]),K(b'Z',role,prev[i])))
 else:z.extend(K(b'j',op,role,typ,w) for w in I.glob)
 return z
def spec(head,I,prev,op,role,A,T):
 assert T and set(T)<=set(A)
 return (head,I,tuple(prev),op,role,tuple(A),frozenset(T))
def refclass(rr,lit):
 return tuple(dict.fromkeys(('C',0) if tt=='c' else (tt,v) for tt,v in rr if tt!='c' or v in lit))
def build(D):
 valid=[];const=Counter();ops=set()
 for ident,q,qs,y,P in D:
  if P is None:continue
  try:S,final=flatten(P,qs)
  except ValueError:continue
  if not S or S[-1][-1]!=Fraction(y):continue
  valid.append((q,qs,y,S,final))
  for op,A,B,_ in S:
   ops.add(op);const.update(v for rr in (A,B) for tt,v in rr if tt=='c')
 # Candidate constants share repeated observed interfaces. Singletons do not
 # establish reusable literal symbols; count exclusions explicitly.
 lit=tuple(sorted(v for v,c in const.items() if c>=2));ls=set(lit);opset=tuple(sorted(ops))+(STOP,)
 kept=[]
 for rec in valid:
  q,qs,y,S,final=rec
  if all(refclass(rr,ls) for o,A,B,v in S for rr in (A,B)):kept.append(rec)
 # Fit lexical phrases only on policy FIT questions.
 phrases=learn_features([token(rec[0]) for rec in kept]);phrases={x for x,n in phrases.items() if n>=2}
 rows={'op':[],'ref':[],'literal':[]};maxsteps=0
 for q,qs,y,S,final in kept:
  I=Info(q,phrases);prev=[];maxsteps=max(maxsteps,len(S))
  for o,A,B,v in S:
   rows['op'].append(spec('op',I,prev,0,0,opset,[o]));avail=tuple(('q',i) for i in range(len(qs)))+tuple(('r',i) for i in range(len(prev)))+((('C',0),) if lit else ())
   for role,rr in enumerate((A,B)):
    tg=refclass(rr,ls);rows['ref'].append(spec('ref',I,prev,o,role,avail,tg))
    # min-byte refs normally make literal class disjoint; if mixed, literal
    # target conditioned on choosing C is separately supervised, explicitly.
    cs=tuple(v for tt,v in rr if tt=='c' and v in ls)
    if cs:rows['literal'].append(spec('literal',I,prev,o,role,lit,cs))
   prev.append(o)
  rows['op'].append(spec('op',I,prev,0,0,opset,[STOP]));av=tuple(('q',i) for i in range(len(qs)))+tuple(('r',i) for i in range(len(prev)))+((('C',0),) if lit else ())
  rows['ref'].append(spec('ref',I,prev,STOP,0,av,final))
 return rows,phrases,opset,lit,maxsteps,{'candidate_docs':len(valid),'kept_docs':len(kept),'all_literals':len(const),'recurrent_literals':len(lit)}
def rowmap(row):
 head,I,prev,op,role,A,T=row;d=defaultdict(list)
 for j,a in enumerate(A):
  for k in set(feats(head,I,prev,op,role,a)):d[k].append(j)
 return {k:tuple(v) for k,v in d.items() if len(v)<len(A)}
def learn_head(rows,name):
 t0=time.perf_counter();counts=Counter();sizes=[len(r[5]) for r in rows];good=[frozenset(i for i,a in enumerate(r[5]) if a in r[6]) for r in rows]
 def cb(k):return len(field(k))+1 # actual key+trit sign wire
 for row in rows:counts.update(rowmap(row).keys())
 # Per-row ±1 change ratio cannot exceed 2 on positive acceptable mass;
 # fewer affected rows than code bits can NEVER pay one nonzero edit.
 pool={k for k,n in counts.items() if n>8*cb(k)}
 print(name,'rows',len(rows),'features',len(counts),'safe_support_pool',len(pool),flush=True)
 posts=defaultdict(list)
 for i,row in enumerate(rows):
  for k,v in rowmap(row).items():
   if k in pool:posts[k].append((i,v))
 T=[[0]*n for n in sizes];base=sum(math.log(len(g)/n) for g,n in zip(good,sizes))
 def gains(L,logits=False):
  plus=minus=0.;parts=[]
  for r,aa in L:
   if logits:
    e=T[r];m=min(e);P=[1<<(x-m) for x in e];Z=sum(P);N=sum(P[i] for i in good[r]);S=sum(P[i] for i in aa);C=sum(P[i] for i in aa if i in good[r])
   else:Z=sizes[r];N=len(good[r]);S=len(aa);C=sum(i in good[r] for i in aa)
   p1=(N+C)*Z;q1=(Z+S)*N;p2=(2*N-C)*Z;q2=(2*Z-S)*N
   plus+=math.log(p1)-math.log(q1);minus+=math.log(p2)-math.log(q2)
   if logits:parts.append((p1,q1,p2,q2))
  return plus,minus,parts
 initial=[]
 for k,L in posts.items():
  a,b,_=gains(L);net=max(a,b)-cb(k)*8*math.log(2)
  if net>0:initial.append((net,k))
 initial.sort(key=lambda z:(-z[0],z[1]));sel={};gross=0.;exactchecks=0;bits=0
 for _,k in initial:
  L=posts[k];p,m,parts=gains(L,True)
  sign=1 if p>=m else -1;raw=max(p,m);cost=cb(k)*8
  if raw<=cost*math.log(2):continue
  # True exact likelihood ratio against actual 2^code bits. Balanced product
  # with gcd cancellation per row; no floating acceptance.
  num=[];den=[]
  for p1,q1,p2,q2 in parts:
   a,b=(p1,q1) if sign==1 else (p2,q2);g=math.gcd(a,b);num.append(a//g);den.append(b//g)
  exactchecks+=1
  a=math.prod(num);b=math.prod(den)
  if a<=b<<cost:continue
  sel[k]=sign;bits+=cost;gross+=raw
  for r,aa in L:
   for j in aa:T[r][j]+=sign
 # All rows independent direct recomputation and code
 end=0.
 for e,g in zip(T,good):
  m=min(e);z=[1<<(a-m) for a in e];end+=math.log(sum(z[i] for i in g))-math.log(sum(z))
 assert abs(end-base-gross)<1e-5,(end-base,gross)
 print(name,'selected',len(sel),'bits',bits,'gain',end-base,'seconds',time.perf_counter()-t0,flush=True)
 return sel,{'rows':len(rows),'raw_features':len(counts),'eligible':len(pool),'proposals':len(initial),'accepted':len(sel),'code_bits':bits,'gain_nats':end-base,'train_ll':end,'base_ll':base,'exactchecks':exactchecks,'seconds':time.perf_counter()-t0}
def learn_literal(rows):
 """Exact context×literal factoring; never materialize all row-action keys."""
 t0=time.perf_counter();A=rows[0][5];K0=len(A);index={v:i for i,v in enumerate(A)}
 G=[];targets=[]
 for row in rows:
  assert row[5]==A and len(row[6])==1
  targets.append(index[next(iter(row[6]))])
 C=defaultdict(list)
 for i,row in enumerate(rows):
  _,I,prev,op,role,_,_=row
  C[(b'H',op,role)].append(i);C[(b'I',role)].append(i);C[(b'J',)].append(i)
  for w in I.glob:C[(b'K',op,role,w)].append(i)
 def key(c,v):
  t,*z=c
  if t==b'K':return K(t,z[0],z[1],str(v),z[2])
  return K(t,*z,str(v))
 def cb(k):return len(field(k))+1
 pool=0;initial=[]
 for c,L in C.items():
  n=len(L);h=Counter(targets[i] for i in L)
  for v,a in enumerate(A):
   k=key(c,a);cost=8*cb(k)
   if n<=cost:continue
   pool+=1;z=h[v]
   # Singleton action and singleton correct literal. Exact initial formula
   # from n rows and z hits, same objective as all action postings.
   p=z*math.log(2)+n*math.log(K0/(K0+1))
   m=-z*math.log(2)+n*math.log((2*K0)/(2*K0-1))
   net=max(p,m)-cost*math.log(2)
   if net>0:initial.append((net,k,c,v))
 initial.sort(key=lambda z:(-z[0],z[1]));print('literal factored contexts',len(C),'raw_features',len(C)*K0,'safe_pool',pool,'proposals',len(initial),flush=True)
 E=[[0]*K0 for _ in rows];base=-len(rows)*math.log(K0);sel={};gross=0.;bits=0;checks=0
 for _,k,c,v in initial:
  L=C[c];rp=rm=0.;parts=[]
  for r in L:
   e=E[r];m=min(e);P=[1<<(z-m) for z in e];Z=sum(P);N=P[targets[r]];S=P[v];C0=S if targets[r]==v else 0
   ap=(N+C0)*Z;bp=(Z+S)*N;am=(2*N-C0)*Z;bm=(2*Z-S)*N
   rp+=math.log(ap)-math.log(bp);rm+=math.log(am)-math.log(bm);parts.append((ap,bp,am,bm))
  sign=1 if rp>=rm else -1;raw=max(rp,rm);cost=8*cb(k)
  if raw<=cost*math.log(2):continue
  num=[];den=[]
  for ap,bp,am,bm in parts:
   a,b=(ap,bp) if sign==1 else (am,bm);g=math.gcd(a,b);num.append(a//g);den.append(b//g)
  checks+=1
  if math.prod(num)<=math.prod(den)<<cost:continue
  sel[k]=sign;bits+=cost;gross+=raw
  for r in L:E[r][v]+=sign
 end=0.
 for r,e in enumerate(E):
  m=min(e);z=[1<<(a-m) for a in e];end+=math.log(z[targets[r]])-math.log(sum(z))
 assert abs(end-base-gross)<1e-5
 out={'rows':len(rows),'contexts':len(C),'raw_features':len(C)*K0,'eligible':pool,'proposals':len(initial),'accepted':len(sel),'code_bits':bits,'gain_nats':end-base,'train_ll':end,'base_ll':base,'exactchecks':checks,'seconds':time.perf_counter()-t0}
 print('literal factored result',out,flush=True);return sel,out
class Policy:
 def __init__(self,phrases,opset,lit,maxsteps,heads):
  self.phrases=phrases;self.opset=opset;self.lit=lit;self.maxsteps=maxsteps;self.heads=heads
 def pick(self,head,I,prev,o,role,A):
  W=self.heads[head]
  return max(A,key=lambda a:sum(W.get(k,0) for k in set(feats(head,I,prev,o,role,a))))
 def predict(self,q):
  I=Info(q,self.phrases);prev=[];v=[]
  def read(role,o,avail):
   r=self.pick('ref',I,prev,o,role,avail);tt,j=r
   if tt=='q':return I.qs[j]
   if tt=='r':return v[j]
   return Fraction(self.pick('literal',I,prev,o,role,self.lit)) if self.lit else None
  for t in range(self.maxsteps+1):
   o=self.pick('op',I,prev,0,0,self.opset);av=tuple(('q',i) for i in range(I.n))+tuple(('r',i) for i in range(len(prev)))+((('C',0),) if self.lit else ())
   if not av:return None
   a=read(0,o,av)
   if o==STOP:return a
   if t==self.maxsteps:return None
   b=read(1,o,av)
   if a is None or b is None:return None
   w=apply(OPS[o],a,b)
   if w is None:return None
   v.append(w);prev.append(o)
  return None
 def pack(self):
  # Full transportable checkpoint. Ternary features physically nonzero sign+key.
  d={'phrases':[[x.hex() for x in p] for p in sorted(self.phrases)],'opset':self.opset,'lit':self.lit,'maxsteps':self.maxsteps,'heads':{h:[[k.hex(),v] for k,v in sorted(W.items())] for h,W in self.heads.items()}}
  return gzip.compress(json.dumps(d,separators=(',',':')).encode(),mtime=0)
 @classmethod
 def unpack(cls,w):
  d=json.loads(gzip.decompress(w));return cls({tuple(bytes.fromhex(x) for x in p) for p in d['phrases']},tuple(d['opset']),tuple(d['lit']),d['maxsteps'],{h:{bytes.fromhex(k):v for k,v in W} for h,W in d['heads'].items()})
def run(trace,raw):
 t=time.perf_counter();D=[d for d in read_docs(trace,raw) if split(d[1])!=0]
 F=[d for d in D if newsplit(d[1])!=0];V=[d for d in D if newsplit(d[1])==0]
 print('new split',len(F),len(V),flush=True)
 rows,p,o,l,m,meta=build(F);print('data',meta,'ops',o,'maxsteps',m,'phrases',len(p),flush=True)
 H={};res={}
 for h,r in rows.items():
  if r:H[h],res[h]=(learn_literal(r) if h=='literal' else learn_head(r,h))
  else:H[h]={};res[h]={'rows':0}
  open('gsm_action_head_'+h+'.json','w').write(json.dumps({'weights':[[k.hex(),v] for k,v in H[h].items()],'result':res[h]},indent=2))
 P=Policy(p,o,l,m,H);w=P.pack();open('gsm_action_policy.bin','wb').write(w);P=Policy.unpack(w)
 print('frozen',len(w),hashlib.sha256(w).hexdigest(),flush=True)
 total=hits=covered=0
 for _,q,qs,y,_ in V:
  z=P.predict(q);total+=1;covered+=z is not None;hits+=z is not None and y is not None and z==Fraction(y)
 out={'fit':len(F),'eval':len(V),'meta':meta,'heads':res,'wire_bytes':len(w),'wire_sha256':hashlib.sha256(w).hexdigest(),'covered':covered,'correct':hits,'seconds':time.perf_counter()-t}
 print(out);open('gsm_action_policy_result.json','w').write(json.dumps(out,indent=2))
if __name__=='__main__':run(*sys.argv[1:])
