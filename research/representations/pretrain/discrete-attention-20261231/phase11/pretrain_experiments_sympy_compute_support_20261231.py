"""Raw SymPy numerical/bool primitive support. Uses only TRAIN export; no AST or execution."""
import base64, collections, hashlib, itertools, json, math, re, struct, sys, time
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple
PAT=re.compile(rb'[0-9]+')
TAG=b'arithmetic-native-v1'
SOURCE_HASH='ebc2e21a3d9f2abe08ea22b908facd7e386de6d905ec59073f31564a5dacfa5a'
DIG=lambda x:48<=x<=57
def digest(docs):
 h=hashlib.sha256()
 for d in docs:h.update(struct.pack('<Q',len(d)));h.update(d)
 return h.hexdigest()
def source(path):
 docs=[base64.b64decode(s) for s in json.load(open(path,'rb'))['docs_base64']]
 assert digest(docs)==SOURCE_HASH
 fit=[];hold=[]
 for d in docs:
  (hold if hashlib.sha256(TAG+d).digest()[0]>>6==0 else fit).append(d)
 return fit,hold
def lines(doc):
 p=doc.split(b'\n');return [x+b'\n' for x in p[:-1]]+([p[-1]] if p[-1] else [])
def parse(x):
 k=[];raw=[];last=0
 for m in PAT.finditer(x):
  k.append(x[last:m.start()]);raw.append(m.group());last=m.end()
 k.append(x[last:])
 return tuple(k),tuple(raw)
@dataclass
class Row:
 doc:int
 line:int
 x:bytes
 y:bytes
 raw:tuple
 vals:tuple
 def complete(self):return self.y.endswith(b'\n')
def prepare(docs):
 groups=collections.defaultdict(list);n=0;num=0;cap=0
 for ix,d in enumerate(docs):
  ls=lines(d)
  cap=max(cap,max(map(len,ls),default=0))
  for i,(x,y) in enumerate(zip(ls,ls[1:])):
   k,raw=parse(x);n+=1
   if not raw:continue
   num+=1;groups[k].append(Row(ix,i,x,y,raw,tuple(map(int,raw))))
 # Avoid treating numeral formatting differences as multiple numerical examples.
 eligible={k:r for k,r in groups.items() if len({x.vals for x in r})>=2}
 return groups,eligible,{'pairs':n,'numeric_pairs':num,'all_keys':len(groups),'eligible_keys':len(eligible),'eligible_pairs':sum(map(len,eligible.values())),'max_record_bytes':cap}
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
def preflight(fit,deadline):
 sys.set_int_max_str_digits(max(4300,max(map(len,fit),default=1)))
 groups,eligible,stats=prepare(fit);cap=stats['max_record_bytes'];sys.set_int_max_str_digits(max(4300,8*cap+2))
 # Order by input variation and operand arity, canonical tie; no target inspection to choose work.
 keys=sorted(eligible,key=lambda k:(-len({r.vals for r in eligible[k]}),len(k),k))
 nprogram=0; nnumrules=nboolrules=0; n_num_groups=n_bool_groups=0; union_num=set();union_bool=set();group_summary=[]
 numops=collections.Counter();boolops=collections.Counter();copy_pairs=0;lit_pairs=0;processed=0;timed=False
 for k in keys:
  if time.monotonic()>=deadline:timed=True;break
  rr=eligible[k]
  literal=max(collections.Counter(r.y for r in rr if r.complete()).values(),default=0);copy_best=0
  ng=[];bg=[];outnum=set();outbool=set()
  for j in range(len(k)-1):
   for sign in (0,1):
    rawv=tuple((b'-'+r.raw[j] if sign and k[j].endswith(b'-') else r.raw[j]) for r in rr)
    copy_best=max(copy_best,max(map(len,hits_numeric(rr,rawv).values()),default=0))
  cand_num=0;cand_bool=0
  for p in programs(k,rr,cap):
   nprogram+=1
   if time.monotonic()>=deadline:timed=True;break
   if p.type=='n':
    for f,ids in hits_numeric(rr,p.vals).items():
     if p.op=='copy':copy_best=max(copy_best,len(ids));continue
     dt,dv,dy,nc=distinct_support(rr,p.vals,ids)
     if dt>=2 and dv>=2 and dy>=2 and nc:
      cand_num+=1;nnumrules+=1;numops[p.op]+=1;outnum.update(ids)
      ng.append((len(ids),nc,dt,dv,p.op,p.sels))
   else:
    for y0,y1,ids in bool_pairs(rr,p.vals):
     dt=len({rr[i].vals for i in ids});nc=sum(rr[i].y.strip() not in rr[i].x for i in ids)
     if dt>=2 and nc:
      cand_bool+=1;nboolrules+=1;boolops[p.op]+=1;outbool.update(ids)
      bg.append((len(ids),nc,dt,2,p.op,p.sels))
  if timed:break
  processed+=1;copy_pairs+=copy_best;lit_pairs+=literal
  if ng:
   n_num_groups+=1;union_num.update((rr[i].doc,rr[i].line) for i in outnum)
  if bg:
   n_bool_groups+=1;union_bool.update((rr[i].doc,rr[i].line) for i in outbool)
  if ng or bg:
   # Report structural counts only; no raw docstring contents/literal strings.
   group_summary.append({'key_sha256':hashlib.sha256(b'\0'.join(k)).hexdigest(),'rows':len(rr),'operands':len(k)-1,
     'distinct_inputs':len({r.vals for r in rr}),'constant_best_complete_hits':literal,'copy_best_complete_hits':copy_best,
     'numeric_rules':cand_num,'bool_rules_max_count_pairs':cand_bool,'numeric_best':max(ng,default=None),'bool_best':max(bg,default=None)})
 res={**stats,'processed_eligible_groups':processed,'timed_incomplete':timed,'unique_train_operator_output_vectors':nprogram,
  'numeric_distinct_noncopy_groups':n_num_groups,'numerical_rule_support_candidates':nnumrules,'numeric_support_pair_union':len(union_num),
  'boolean_distinct_surface_groups':n_bool_groups,'bool_best_pair_support_candidates':nboolrules,'boolean_support_pair_union':len(union_bool),
  'numeric_ops_support':dict(numops),'bool_ops_support':dict(boolops),'constant_best_summed_hits_processed':lit_pairs,'copy_best_summed_hits_processed':copy_pairs,
  'candidate_group_summary':group_summary}
 return res
if __name__=='__main__':
 st=time.monotonic();fit,hold=source(sys.argv[1]);print(json.dumps({'fit_docs':len(fit),'fit_bytes':sum(map(len,fit)),'fit_hash':digest(fit),
  'internal_docs':len(hold),'internal_bytes':sum(map(len,hold)),'internal_hash':digest(hold)}),flush=True)
 out=preflight(fit,st+float(sys.argv[2]));print(json.dumps({**out,'wall_sec':time.monotonic()-st},sort_keys=True))
