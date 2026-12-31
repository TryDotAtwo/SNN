"""Causal native operation learning from raw document bytes.
Data contract numeric lexemes are nonnegative base-ten decimals (minus is raw gap).
No designated calculator marker/operator/boundary; learned from all consecutive
numeric spans and their raw gaps. Native elementary operation library is explicit.
"""
import json,re,math,collections,hashlib,time,sys
from fractions import Fraction
from array import array
from collections import defaultdict,Counter
from raw_rewrite import uv,field
LEX=re.compile(rb'[0-9]+(?:\.[0-9]+)?')
OPS=('add','sub','rsub','mul','div','rdiv','min','max','copy0','copy1')
GATES=tuple(i/256 for i in range(1,256)) # all nonzero 8-bit fractions; off represented by absence
def apply(op,a,b):
 if op=='add':return a+b
 if op=='sub':return a-b
 if op=='rsub':return b-a
 if op=='mul':return a*b
 if op=='div':return a/b if b else None
 if op=='rdiv':return b/a if a else None
 if op=='min':return min(a,b)
 if op=='max':return max(a,b)
 if op=='copy0':return a
 if op=='copy1':return b
 raise ValueError(op)
def render(x):
 if x is None:return None
 n,d=x.numerator,x.denominator
 if d==1:return str(n).encode()
 # exact finite decimal; no rounded prediction or fabricated precision
 a=b=0;q=d
 while q%2==0:q//=2;a+=1
 while q%5==0:q//=5;b+=1
 if q!=1:return None
 k=max(a,b);z=abs(n)*10**k//d;s=str(z).rjust(k+1,'0')
 return (('-' if n<0 else '')+s[:-k]+'.'+s[-k:]).encode()
def docload(filename):
 D=[]
 for raw in open(filename,'rb'):
  j=json.loads(raw);D.append(j['question'].encode()+b'\n'+j['answer'].encode())
 return D
def basefit(D,order):
 C=defaultdict(Counter)
 mask=(1<<(8*order))-1
 for d in D:
  h=0;k=0
  for y in d:
   C[(0,0)][y]+=1
   for m in range(1,k+1):C[(m,h&((1<<(8*m))-1))][y]+=1
   h=((h<<8)|y)&mask;k=min(order,k+1)
 return {key:(sum(c.values()),len(c),c) for key,c in C.items()}
def cumul(d,B,order):
 out=array('d',[0.]);mask=(1<<(8*order))-1;h=0;k=0
 for y in d:
  n,z,c=B[(0,0)];p=(c[y]+.5)/(n+128)
  for m in range(1,k+1):
   v=B.get((m,h&((1<<(8*m))-1)))
   if v:
    n,z,c=v;p=(c[y]+z*p)/(n+z)
  out.append(out[-1]+math.log(p));h=((h<<8)|y)&mask;k=min(order,k+1)
 return out
def extract(D):
 rows=[];by=defaultdict(list);TOK=[]
 for di,d in enumerate(D):
  tt=[(m.start(),m.end(),Fraction(m.group().decode())) for m in LEX.finditer(d)]
  TOK.append(tt)
  for i in range(1,len(tt)):
   sa,ea,a=tt[i-1];sb,eb,b=tt[i]
   after=tt[i+1][0] if i+1<len(tt) else len(d)
   op=d[ea:sb];gap=d[eb:after]
   if not op or not gap:continue
   j=len(rows);rows.append((di,i,op,gap,eb,a,b));by[op].append(j)
 return rows,by,TOK
def proposal(D,R,TOK):
 C=defaultdict(set);hits=defaultdict(int)
 for j,(di,i,op,gap,eb,a,b) in enumerate(R):
  d=D[di];tt=TOK[di]
  if i+1==len(tt):continue
  sc,ec,c=tt[i+1]
  if ec==len(d) or d[ec:ec+1] in b'0123456789.':continue
  for oid,o in enumerate(OPS):
   s=render(apply(o,a,b))
   if s is None:continue
   # complete raw numeric token; if minus is present in rendered output, start before lexeme
   start=ec-len(s)
   if start<eb or d[start:ec]!=s or not start<=sc:continue
   bound=d[eb:start];suffix=d[ec:ec+1]
   # Decimal lexer must be causally finalized when boundary read; dot as first byte
   # could be unresolved decimal extension. No empty boundary trigger.
   if not bound or bound[:1]==b'.':continue
   key=op,bound,suffix,oid
   C[key].add((a,b));hits[key]+=1
 return [(k,v,hits[k]) for k,v in C.items() if len(v)>=2],len(C)
def loss_gain(lp,ok,g):
 return math.log(g+(1-g)*math.exp(lp))-lp if ok else math.log1p(-g)
def score_rows(D,R,L,ids,k,constant=None,retr=None):
 op,B,S,oid=k;events=[]
 for j in ids:
  di,i,_,gap,eb,a,b=R[j]
  if not gap.startswith(B):continue
  val=constant if constant is not None else (retr.get((a,b)) if retr is not None else render(apply(OPS[oid],a,b)))
  if val is None:continue
  pred=val+S;pos=eb+len(B);end=min(pos+len(pred),len(D[di]))
  if end<=pos:continue
  ok=D[di][pos:end]==pred[:end-pos];lp=L[di][end]-L[di][pos]
  events.append((di,pos,end,ok,lp,j))
 return events
def opt(hits,miss):
 # Exact discrete maximization of concave Bernoulli atom-mixture objective.
 # All representable nonzero 8-bit values, monotone adjacent differences.
 def f(i):
  g=GATES[i]
  return math.fsum(loss_gain(lp,True,g) for lp in hits)+miss*math.log1p(-g)
 lo=0;hi=len(GATES)-1
 while lo<hi:
  m=(lo+hi)//2
  if f(m+1)>f(m):lo=m+1
  else:hi=m
 return f(lo),GATES[lo]
def score(E,code):
 if not E:return (-math.inf,0,0)
 hits=[lp for _,_,_,ok,lp,_ in E if ok]
 raw,g=opt(hits,len(E)-len(hits));return raw-code*8*math.log(2),raw,g
def entry(k,g,val=None):
 op,b,s,oid=k
 out=bytes([oid,GATES.index(g)])+field(op)+field(b)+field(s)
 if oid==255:out+=field(val)
 elif oid==254:
  out+=uv(len(val))
  for (a,b),v in sorted(val.items()):out+=field(str(a).encode())+field(str(b).encode())+field(v)
 return out
def replay_rows(sel,docs,rows,logs):
 idx=defaultdict(list)
 for k,g,typ,val in sel:idx[k[0]].append((k,g,typ,val))
 for op in idx:idx[op].sort(key=lambda r:len(r[0][1]))
 total=0;N=0;H=0;prefix_end=0;lastdi=-1;seen=[]
 for di,i,op,gap,eb,a,b in rows:
  if di!=lastdi:lastdi=di;prefix_end=0
  for k,g,typ,val in idx[op]:
   _,bo,s,oid=k;pos=eb+len(bo)
   if not gap.startswith(bo) or pos<prefix_end:continue
   if typ=='native':val=render(apply(OPS[oid],a,b))
   elif typ=='retrieval':val=val.get((a,b))
   if val is None:continue
   pred=val+s;end=min(pos+len(pred),len(docs[di]))
   if end<=pos:continue
   ok=docs[di][pos:end]==pred[:end-pos]
   total+=loss_gain(logs[di][end]-logs[di][pos],ok,g);N+=1;H+=ok;prefix_end=end;seen.append((di,pos,end,ok,oid))
 return total,N,H,seen

def fit(D,order=4):
 t=time.perf_counter();R,by,TOK=extract(D);P,raw_proposals=proposal(D,R,TOK)
 print('docs/bytes/rows/proposals',len(D),sum(map(len,D)),len(R),raw_proposals,len(P),flush=True)
 B=basefit(D,order);L=[cumul(d,B,order) for d in D];base_nll=-sum(x[-1] for x in L);print('base',len(B),base_nll,time.perf_counter()-t,flush=True)
 # candidate discovery uses two distinct raw input pairs; no semantic label/gold delimiter.
 candidates=[];possible=set()
 # Every observed gap prefix activation is indexed once; no target-conditioned trigger.
 want=defaultdict(set)
 for (op,b,s,oid),_,_ in P:want[op].add(b)
 active=defaultdict(list);maxlen={op:max(map(len,bs)) for op,bs in want.items()}
 for j,(_,_,op,gap,*_) in enumerate(R):
  bs=want.get(op)
  if not bs:continue
  for n in range(1,min(len(gap),maxlen[op])+1):
   h=gap[:n]
   if h in bs:active[(op,h)].append(j)
 for k,distinct,count in P:
  op,b,s,oid=k;E=score_rows(D,R,L,active[(op,b)],k)
  code=len(entry(k,GATES[0]));net,raw,g=score(E,code)
  candidates.append((net,raw,g,k,E,code,'native',None));possible.add((op,b,s))
 print('native score',len(candidates), 'positive',sum(x[0]>0 for x in candidates),flush=True)
 # Strong raw controls: same learned trigger and termination, choose constant value based on each
 # actual output spelling. Consider all observed numeric successor values; no target data at serve.
 for op,b,s in sorted(possible):
  H=defaultdict(list);censored=[];N=0
  for j in active[(op,b)]:
   di,i,_,gap,eb,a,z=R[j];pos=eb+len(b);d=D[di]
   if pos>=len(d):continue
   N+=1
   if i+1<len(TOK[di]):
    sc,ec,_=TOK[di][i+1]
    if (pos==sc or (pos+1==sc and d[pos:sc]==b'-')) and d[ec:ec+1]==s:H[d[pos:ec]].append((di,pos,ec+1))
   # A censored event may match a proper prefix of the proposed output.
   # Retain all rows with no following nonnumeric delimiter at document end.
   if i+1==len(TOK[di]) or TOK[di][i+1][1]==len(d):censored.append((di,pos))
  for val,hits in H.items():
   if len(hits)<2:continue
   k=op,b,s,255;pred=val+s
   hh=[L[di][e]-L[di][p] for di,p,e in hits]
   for di,p in censored:
    if len(D[di])-p<len(pred) and pred.startswith(D[di][p:]):hh.append(L[di][-1]-L[di][p])
   code=len(entry(k,GATES[0],val))
   if -math.fsum(hh)<=code*8*math.log(2):continue
   raw,g=opt(hh,N-len(hh));net=raw-code*8*math.log(2)
   if net<=0:continue
   E=score_rows(D,R,L,active[(op,b)],k,constant=val)
   net,raw,g=score(E,code)
   candidates.append((net,raw,g,k,E,code,'constant',val))
  # Exact-input literal memory, same trigger and actual key/value wire.
  # One most economical output per observed input pair. Per-entry gate selection
  # is only a proposal; shared final gate scored on all covered activations.
  patterns=defaultdict(list);raws=defaultdict(Counter)
  for j in active[(op,b)]:
   di,i,_,gap,eb,a,z=R[j];key=(a,z);patterns[key].append(j)
   if i+1==len(TOK[di]):continue
   sc,ec,_=TOK[di][i+1]
   pos=eb+len(b)
   if (pos==sc or (pos+1==sc and D[di][pos:sc]==b'-')) and D[di][ec:ec+1]==s:raws[key][D[di][pos:ec]]+=1
  retr={}
  for key,vals in raws.items():
   best=(-math.inf,None)
   for val,count in vals.items():
    if count<2:continue
    k=op,b,s,254;E=score_rows(D,R,L,patterns[key],k,constant=val)
    c=len(field(str(key[0]).encode())+field(str(key[1]).encode())+field(val))
    net,raw,g=score(E,c)
    if net>best[0]:best=(net,val)
   if best[0]>0:retr[key]=best[1]
  if retr:
   k=op,b,s,254;E=score_rows(D,R,L,active[(op,b)],k,retr=retr)
   code=len(entry(k,GATES[0],retr));net,raw,g=score(E,code)
   candidates.append((net,raw,g,k,E,code,'retrieval',retr))
 print('with constant and tuple controls',len(candidates),flush=True)
 # Full proper raw likelihood across active fixed causally-known emission horizons.
 # Greedy nonoverlapping activation matching; selected candidate per op+b key.
 # During initial score same candidate can overlap; EXACT register selection rescoring below.
 def choose(arm):
  from heapq import merge
  selected=[];chosen=[];keys=set();gross=0;size=0
  def merged(L):
   pending=-1;lastdi=-1;total=0
   for di,p,e,rank,ok,lp,g in merge(*L):
    if di!=lastdi:lastdi=di;pending=-1
    if p<pending:continue
    total+=loss_gain(lp,ok,g);pending=e
   return total
  # Greedy proposal order is heuristic; every accepted change has exact temporal replay
  # and actual serialized size (including module framing once). No global optimum claim.
  for net,r,g,k,E,code,typ,val in sorted(candidates,key=lambda x:x[0],reverse=True):
   if arm=='control' and typ=='native' and k[3]<8:continue
   if arm=='native' and typ!='native':continue
   if k[:2] in keys or net<=0:continue
   rank=len(chosen);ev=[(di,p,e,rank,ok,lp,0.) for di,p,e,ok,lp,j in E]
   pending=-1;lastdi=-1;other=0.;h=[];miss=0
   for di,p,e,rk,ok,lp,gg in merge(*chosen,ev):
    if di!=lastdi:lastdi=di;pending=-1
    if p<pending:continue
    pending=e
    if rk==rank:
     if ok:h.append(lp)
     else:miss+=1
    else:other+=loss_gain(lp,ok,gg)
   if not h and not miss:continue
   raw,g=opt(h,miss);total=other+raw
   prevfull=size+5+len(uv(len(chosen))) if chosen else 0
   newfull=size+code+5+len(uv(len(chosen)+1))
   if total-gross<=(newfull-prevfull)*8*math.log(2):continue
   ev=[(di,p,e,rk,ok,lp,g) for di,p,e,rk,ok,lp,_ in ev]
   gross=total;chosen.append(ev);keys.add(k[:2]);selected.append((k,g,typ,val));size+=code
  return selected,gross,size
 # Candidate-specific greedy used intervals are an approximation to global order:
 # actual deployed temporal replay is authoritative, includes every resulting trigger.
 result=[]
 for arm in ('control','native','joint'):
  selected,approx,sz=choose(arm);gross,N,H,seen=replay_rows(selected,D,R,L)
  # No raw examples are persisted; learned byte grammar itself is code, not document text.
  Dwire=b'GRA1'+bytes([order])+uv(len(selected))+b''.join(entry(k,g,val if typ!='native' else None) for k,g,typ,val in selected)
  rr={'arm':arm,'fit_bytes':sum(map(len,D)),'base_nll':base_nll,'gross_gain':gross,'approx_gain':approx,'wire_bytes':len(Dwire),'wire_sha256':hashlib.sha256(Dwire).hexdigest(),'activations':N,'matches':H,'selected':[(k[0].hex(),k[1].hex(),k[2].hex(),OPS[k[3]] if typ=='native' else typ,g,len(val) if typ=='retrieval' else val.hex() if val is not None else None) for k,g,typ,val in selected],'seconds':time.perf_counter()-t}
  print(json.dumps(rr),flush=True);result.append(rr)
  open('gsm_'+arm+'.candidate','wb').write(Dwire)
  assert abs(gross-approx)<1e-6,(arm,gross,approx)
  open('gsm_'+arm+'.bin','wb').write(Dwire)
 open('gsm_fit_result.json','w').write(json.dumps(result,indent=2))
 return result
if __name__=='__main__':fit(docload(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 4)