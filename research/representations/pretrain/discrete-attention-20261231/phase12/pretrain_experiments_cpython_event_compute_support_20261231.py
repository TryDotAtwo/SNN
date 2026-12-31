"""Raw SymPy numerical/bool primitive support. Uses only TRAIN export; no AST or execution."""
import base64, collections, hashlib, itertools, json, math, re, struct, sys, time
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple
PAT=re.compile(rb'[0-9]+')
TAG=b'arithmetic-native-v1'
DIG=lambda x:48<=x<=57
def digest(docs):
 h=hashlib.sha256()
 for d in docs:h.update(struct.pack('<Q',len(d)));h.update(d)
 return h.hexdigest()
def lines(doc):
 p=doc.split(b'\n');return [x+b'\n' for x in p[:-1]]+([p[-1]] if p[-1] else [])
def parse(x):
 k=[];raw=[];last=0
 for m in PAT.finditer(x):
  k.append(x[last:m.start()]);raw.append(m.group());last=m.end()
 k.append(x[last:])
 return tuple(k),tuple(raw)
# All fixed native primitive definitions, no learned association to raw syntax.
UN=[('copy','n'),('neg','n'),('abs','n'),('inc','n'),('dec','n'),('square','n'),('sign','n'),
 ('zero','b'),('nonzero','b'),('pos','b'),('nonneg','b'),('even','b'),('odd','b')]
BI=[('add','n'),('sub','n'),('mul','n'),('gcd','n'),('lcm','n'),('min','n'),('max','n'),('floordiv','n'),('mod','n'),
 ('div','n'),('pow','n'),('eq','b'),('ne','b'),('lt','b'),('le','b'),('gt','b'),('ge','b'),('divisible','b'),('and','b'),('or','b'),('xor','b')]
OPTYPE=dict(UN+BI)
OPS=[x for x,_ in UN+BI]
def operation(name,args,cap):
 a=args[0]
 if len(args)==1:
  z={'copy':lambda:a,'neg':lambda:-a,'abs':lambda:abs(a),'inc':lambda:a+1,'dec':lambda:a-1,
  'square':lambda:a*a,'sign':lambda:(a>0)-(a<0),'zero':lambda:a==0,'nonzero':lambda:a!=0,
  'pos':lambda:a>0,'nonneg':lambda:a>=0,'even':lambda:a%2==0,'odd':lambda:a%2!=0}[name]()
 else:
  b=args[1]
  if name in ('floordiv','mod','div','divisible') and not b:return None
  if name=='pow':
   if not a and b<0:return None
   m=abs(b)
   if abs(a)>=2 and m*(abs(a).bit_length()-1)>4*cap:return None # exact sufficient size bound, no huge evaluation
   if a in (-1,0,1):
    if a==-1:z=-1 if b%2 else 1
    elif a==1:z=1
    else:z=0 if b else 1
   else:
    v=pow(a,m);z=Fraction(1,v) if b<0 else v
  elif name in ('and','or','xor'):
   if a not in (0,1) or b not in (0,1):return None
   z=bool(a&b) if name=='and' else bool(a|b) if name=='or' else bool(a^b)
  else:
   z={'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'gcd':lambda:math.gcd(a,b),'lcm':lambda:math.lcm(a,b),
    'min':lambda:min(a,b),'max':lambda:max(a,b),'floordiv':lambda:a//b,'mod':lambda:a%b,'div':lambda:Fraction(a,b),
    'eq':lambda:a==b,'ne':lambda:a!=b,'lt':lambda:a<b,'le':lambda:a<=b,'gt':lambda:a>b,'ge':lambda:a>=b,
    'divisible':lambda:a%b==0}[name]()
 if OPTYPE[name]=='b':return int(z)
 if isinstance(z,Fraction):
  r=str(z.numerator).encode() if z.denominator==1 else str(z.numerator).encode()+b'/'+str(z.denominator).encode()
 else:r=str(z).encode()
 return r if len(r)<=cap else None
def selectors(k,rows):
 # Sign interpretation is an independent learned selector; keep a shortest canonical
 # representative when two columns coincide on TRAIN. All-input equivalence not implied.
 sel={}
 for j in range(len(k)-1):
  for signed in (0,1):
   v=tuple((-r.vals[j] if signed and k[j].endswith(b'-') else r.vals[j]) for r in rows)
   if v not in sel:sel[v]=(j,signed)
 return [(s,v) for v,s in sel.items()]
def argvalues(k,raw,selectors):
 ans=[]
 for j,s in selectors:
  v=int(raw[j]);ans.append(-v if s and k[j].endswith(b'-') else v)
 return ans
def formats(y,val):
 start=0
 while True:
  j=y.find(val,start)
  if j<0:return
  k=j+len(val);start=j+1
  if (j==0 or not DIG(y[j-1])) and (k==len(y) or not DIG(y[k])):
   yield y[:j],y[k:]
class Program(NamedTuple):
 op:str
 sels:tuple
 type:str
 vals:tuple
def programs(k,rows,cap):
 columns=selectors(k,rows);seen={}
 def emit(name,typ,ss,cols):
  vv=tuple(operation(name,x,cap) for x in zip(*cols))
  key=(typ,vv)
  if key in seen:return
  seen[key]=(name,ss)
  return Program(name,ss,typ,vv)
 # COPY first ensures indistinguishable numeric candidates are not claimed computation.
 for op,typ in UN:
  for s,v in columns:
   p=emit(op,typ,(s,),(v,))
   if p:yield p
 for op,typ in BI:
  for a,x in columns:
   for b,y in columns:
    p=emit(op,typ,(a,b),(x,y))
    if p:yield p
def hits_numeric(rows,vals):
 # A complete hit generates affixes. Score all active rows, including partial final prefix, later.
 h=collections.defaultdict(list)
 for i,(r,v) in enumerate(zip(rows,vals)):
  if v is None or not r.complete():continue
  for f in formats(r.y,v):h[f].append(i)
 return h
def distinct_support(rows,vals,ids):
 return len({rows[i].vals for i in ids}),len({vals[i] for i in ids}),len({rows[i].y for i in ids}),sum(vals[i] not in rows[i].x for i in ids)
def bool_pairs(rows,vals):
 # Exact-support candidates using arbitrary two distinct raw line literals selected per class.
 by=[collections.defaultdict(list),collections.defaultdict(list)]
 for i,(r,v) in enumerate(zip(rows,vals)):
  if v is not None and r.complete():by[v][r.y].append(i)
 # Maximum count distinct pair: each class only needs its two highest-support candidates to avoid equal surfaces.
 ranked=[sorted(g.items(),key=lambda t:(-len(t[1]),t[0]))[:2] for g in by]
 for (y0,i0),(y1,i1) in itertools.product(*ranked):
  if y0!=y1:
   yield y0,y1,i0+i1
# Independent CPython complete raw files, no code import/execution.
FILES=['test_math.py','test_fractions.py','math.rst','fractions.rst']
TAG=b'math-native-stream-v1'
BLOCK=4096
from pathlib import Path
def blocks(d):
 out=[];cur=bytearray()
 for line in lines(d):
  if cur and len(cur)+len(line)>BLOCK:out.append(bytes(cur));cur.clear()
  cur+=line
  if len(cur)>=BLOCK:out.append(bytes(cur));cur.clear()
 if cur:out.append(bytes(cur))
 assert b''.join(out)==d
 return out
def source(path):
 all_=[]
 for f in FILES:all_+=blocks((Path(path)/f).read_bytes())
 return ([d for d in all_ if hashlib.sha256(TAG+d).digest()[0]>>6!=0],
         [d for d in all_ if hashlib.sha256(TAG+d).digest()[0]>>6==0])
def event_parts(d):
 # (causal input history, true event prefix, is complete, start, end)
 start=0;line0=0;prior=b'';history=b''
 for i,x in enumerate(d):
  if x==10 or (i>start and DIG(d[i-1]) and not DIG(x)):
   yield history,d[start:i+1],True,start,i+1
   if x==10:
    prior=d[line0:i+1];line0=i+1;cur=b''
   else:cur=d[line0:i+1]
   history=cur if PAT.search(cur) else prior
   start=i+1
 if start<len(d):yield history,d[start:],False,start,len(d)
def valid_event(a):
 if not a:return False
 for i,x in enumerate(a):
  if x==10 or (i>0 and DIG(a[i-1]) and not DIG(x)):
   return i==len(a)-1
 return False
@dataclass
class Row:
 doc:int
 line:int # event index minus 1
 x:bytes
 y:bytes
 raw:tuple
 vals:tuple
 closed:bool
 start:int
 end:int
 def complete(self):return self.closed
def prepare(docs):
 groups=collections.defaultdict(list);n=num=cap=0;partial=0
 for ix,d in enumerate(docs):
  count=0
  for e,(x,y,complete,a,b) in enumerate(event_parts(d)):
   count+=len(y);n+=1;cap=max(cap,len(y));partial+=int(not complete)
   k,raw=parse(x)
   if not raw:continue
   num+=1;groups[k].append(Row(ix,e-1,x,y,raw,tuple(map(int,raw)),complete,a,b))
  assert count==len(d)
 elig={k:r for k,r in groups.items() if len({x.vals for x in r})>=2}
 return groups,elig,{'events':n,'partial_final_events':partial,'numeric_history_events':num,'all_keys':len(groups),
  'eligible_keys':len(elig),'eligible_events':sum(map(len,elig.values())),'max_record_bytes':cap}
# Add generic integer counting/combinatorial operations, not a syntactic parser.
old_operation=operation
UN=UN+[('factorial','n'),('isqrt','n'),('bit_length','n'),('popcount','n')]
BI=BI+[('comb','n'),('perm','n')]
OPTYPE=dict(UN+BI);OPS=[a for a,_ in UN+BI]
def operation(name,args,cap):
 if name not in ('factorial','isqrt','bit_length','popcount','comb','perm'):return old_operation(name,args,cap)
 a=args[0]
 if name=='isqrt':
  if a<0:return None
  v=math.isqrt(a)
 elif name=='bit_length':v=abs(a).bit_length()
 elif name=='popcount':v=abs(a).bit_count()
 elif name=='factorial':
  if a<0:return None
  # a! >= 2**floor(a/2) for a>=2; cap in decimal bytes.
  if a//2>4*cap:return None
  v=1
  for i in range(2,a+1):
   v*=i
   if v.bit_length()-1>4*cap:return None
 else:
  b=args[1]
  if a<0 or b<0:return None
  if b>a:v=0
  elif name=='comb':
   k=min(b,a-b)
   # choose one element from each of k disjoint pairs in 2k elements.
   if k>4*cap:return None
   v=1
   for i in range(1,k+1):
    v=v*(a-i+1)//i
    if v.bit_length()-1>4*cap:return None
  else:
   if b//2>4*cap:return None # nPk>=k!
   v=1
   for i in range(b):
    v*=a-i
    if v.bit_length()-1>4*cap:return None
 r=str(v).encode()
 return r if len(r)<=cap else None
def strict_scalar(row,value,doc):
 ms=list(PAT.finditer(row.y))
 if not row.complete() or len(ms)!=1:return False
 m=ms[0];a=m.start();b=m.end()
 if a and row.y[a-1]==45:a-=1
 # Exact canonical signed scalar token, not embedded identifier.
 if row.y[a:b]!=value:return False
 def idchar(x):return DIG(x) or 65<=x<=90 or 97<=x<=122 or x==95
 if a and idchar(row.y[a-1]):return False
 if b<len(row.y) and idchar(row.y[b]):return False
 # Do not count partial decimal/rational where next byte continues a number.
 if b<len(row.y) and row.y[b] in (46,47) and row.end<len(doc) and DIG(doc[row.end]):return False
 # A preceding decimal/slash continuation across event boundary is non-scalar.
 if a==0 and row.start>0 and doc[row.start-1] in (46,47) and row.start>1 and DIG(doc[row.start-2]):return False
 return True
def support_events(fit,deadline):
 sys.set_int_max_str_digits(max(4300,max(map(len,fit))))
 _,eligible,stats=prepare(fit);cap=stats['max_record_bytes'];sys.set_int_max_str_digits(max(4300,8*cap+2))
 nprogram=nrule=ngroup=nsrule=nsgroup=0;union=set();strict_union=set();strict_novel=set();details=[];opcount=collections.Counter();strictop=collections.Counter();processed=0;timed=False
 for k in sorted(eligible,key=lambda k:(-len({r.vals for r in eligible[k]}),len(k),k)):
  if time.monotonic()>=deadline:timed=True;break
  rr=eligible[k];nn=[];ss=[]
  lit=max(collections.Counter(r.y for r in rr if r.complete()).values(),default=0);copy=0
  for pr in programs(k,rr,cap):
   nprogram+=1
   if time.monotonic()>=deadline:timed=True;break
   if pr.type!='n':continue
   for f,ii in hits_numeric(rr,pr.vals).items():
    if pr.op=='copy':copy=max(copy,len(ii));continue
    dt,dv,dy,nc=distinct_support(rr,pr.vals,ii)
    if min(dt,dv,dy)<2 or not nc:continue
    nrule+=1;opcount[pr.op]+=1;nn.append((len(ii),nc,dt,dv,pr.op))
    union.update((rr[i].doc,rr[i].line) for i in ii)
    strict=[i for i in ii if strict_scalar(rr[i],pr.vals[i],fit[rr[i].doc])]
    noncopy=[i for i in strict if pr.vals[i] not in rr[i].x]
    if len({rr[i].vals for i in strict})>=2 and len({pr.vals[i] for i in strict})>=2 and noncopy:
     nsrule+=1;strictop[pr.op]+=1;ss.append((len(strict),len(noncopy),pr.op))
     strict_union.update((rr[i].doc,rr[i].line) for i in strict)
     strict_novel.update((rr[i].doc,rr[i].line) for i in noncopy if pr.vals[i] not in fit[rr[i].doc][:rr[i].start])
  if timed:break
  processed+=1
  if nn:
   ngroup+=1;nsgroup+=int(bool(ss));details.append({'key_sha':hashlib.sha256(b'\0'.join(k)).hexdigest(),'rows':len(rr),
    'input_variation':len({r.vals for r in rr}),'all_numeric_rules':len(nn),'strict_rules':len(ss),
    'best_numeric':max(nn),'best_strict':max(ss,default=None),'literal_best':lit,'copy_best':copy})
 return {**stats,'processed':processed,'timed':timed,'candidate_train_vectors':nprogram,
  'numeric_groups':ngroup,'numeric_rules':nrule,'paired_numeric_hit_union':len(union),
  'strict_scalar_groups':nsgroup,'strict_scalar_rules':nsrule,'strict_hit_union':len(strict_union),'strict_absent_causal_prefix_union':len(strict_novel),
  'numeric_ops':dict(opcount),'strict_ops':dict(strictop),'group_summary':details}
if __name__=='__main__':
 st=time.monotonic();fit,hold=source(sys.argv[1]);print(json.dumps({'fit_docs':len(fit),'fit_bytes':sum(map(len,fit)),'fit_hash':digest(fit),
  'internal_docs':len(hold),'internal_bytes':sum(map(len,hold)),'internal_hash':digest(hold)}),flush=True)
 out=support_events(fit,st+float(sys.argv[2]));
 if len(sys.argv)<4:out.pop('group_summary')
 print(json.dumps({**out,'wall_sec':time.monotonic()-st},sort_keys=True))
