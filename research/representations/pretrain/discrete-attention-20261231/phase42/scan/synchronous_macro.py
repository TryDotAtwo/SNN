"""Generic synchronous free-monoid grammar induction from raw paired tokens.

No task keywords or operator semantics. Teacher dictionary only proposes rules;
deployment sees the paid grammar. Exact unique-output/ambiguity certificate,
actual byte wire and whole-FIT correctness acceptance.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import struct,sys,json,time
from shared_symbol_template import wire as out_wire, read as out_read
AMBIG=object()
# source/output atoms are (0,literal token id) or (1,variable index)
def V(n):
 assert n>=0;o=bytearray()
 while n>=128:o.append((n&127)|128);n>>=7
 o.append(n);return bytes(o)
def seq(a):return V(len(a))+b''.join(V((n<<1)|k)for k,n in a)
def literals(x):return tuple((0,t)for t in x)
@dataclass(frozen=True)
class Rule:
 src:tuple;out:tuple
 def wire(self):return seq(self.src)+out_wire(self.out)
def text_vocab(tokens):
 return V(len(tokens))+b''.join(V(len(t.encode('utf8')))+t.encode('utf8')for t in tokens)
def pack(vocab,lits,rules):
 out=bytearray(b'SGM1')+text_vocab(vocab)+V(len(lits))+V(len(rules))
 for x,y in sorted(lits.items()):out+=seq(literals(x))+seq(literals(y))
 for r in rules:out+=r.wire()
 return bytes(out)
def unpack(data):
 assert data[:4]==b'SGM1';i=4
 def u():
  nonlocal i
  x=0;z=0
  while True:
   b=data[i];i+=1;x|=(b&127)<<z
   if not b&128:return x
   z+=7;assert z<=63
 def ss():
  out=[]
  for _ in range(u()):
   v=u();out.append((v&1,v>>1))
  return tuple(out)
 vocab=[]
 for _ in range(u()):
  n=u();vocab.append(data[i:i+n].decode('utf8'));i+=n
 nl,nr=u(),u();lits={};rules=[]
 for _ in range(nl):
  x,y=ss(),ss();assert all(k==0 and v<len(vocab)for k,v in x+y)
  a=tuple(v for k,v in x);assert a not in lits;lits[a]=tuple(v for k,v in y)
 for _ in range(nr):
  a=ss();start=i;assert data[i:i+3]==b'WT1';i+=3
  while data[i]!=2:
   assert data[i] in (0,1);i+=1;u()
  i+=1;b=out_read(data[start:i]);assert all(k or v<len(vocab)for k,v in a+b);rules.append(Rule(a,b))
 assert i==len(data)and len(set(vocab))==len(vocab)
 G=Grammar(lits,rules);assert pack(vocab,lits,rules)==data;return vocab,G
def match(pattern,x):
 # Source vars distinct and in consecutive order, spans nonempty.
 def walk(i,j,a):
  if i==len(pattern):
   if j==len(x):yield tuple(a)
   return
  k,z=pattern[i];rem=len(pattern)-i-1
  if k==0:
   if j<len(x) and x[j]==z:yield from walk(i+1,j+1,a)
  else:
   assert z==len(a)
   for h in range(j+1,len(x)-rem+1):yield from walk(i+1,h,a+[x[j:h]])
 yield from walk(0,0,[])
class Grammar:
 def __init__(self,lits,rules):
  self.lits=dict(lits);self.rules=tuple(rules);self.cache={}
  for r in self.rules:
   n=[v for k,v in r.src if k];assert n==list(range(len(n)))and len(n)>0
   assert len(r.src)>1 and all(k==0 or v<len(n)for k,v in r.out)
 def derive(self,x):
  if x not in self.cache:self.cache[x]=self._derive(x)
  return self.cache[x]
 def _derive(self,x):
  if x in self.lits:return self.lits[x]
  ans=None
  for r in self.rules:
   for a in match(r.src,x):
    if not a or any(len(v)>=len(x)for v in a):continue
    d=[self.derive(v)for v in a]
    if any(v is None for v in d):continue
    # If a referenced child has >1 possible outputs and all other
    # children have at least one, distinct free-monoid outputs follow:
    # different child lengths give different total lengths; equal
    # lengths differ at the first occurrence with other children fixed.
    if any(k and d[v] is AMBIG for k,v in r.out):return AMBIG
    y=tuple(t for k,v in r.out for t in ((v,)if not k else d[v]))
    if ans is not None and ans!=y:return AMBIG
    ans=y
  return ans
def segmentations(x,teacher):
 n=len(x)
 spans=[[]for _ in x]
 for i in range(n):
  for j in range(i+1,n+1):
   if i==0 and j==n:continue
   q=teacher.get(x[i:j])
   if q is not None:spans[i].append((j,q))
 def walk(i,s,o):
  if i==n:
   if o:yield tuple(s),tuple(o)
   return
  yield from walk(i+1,s+[(0,x[i])],o)
  for j,y in spans[i]:yield from walk(j,s+[(1,len(o))],o+[y])
 # Exact enumeration, no fixed arity. Count via suffix DP for resource planning.
 f=[0]*(n+1);f[n]=1
 for i in reversed(range(n)):f[i]=f[i+1]+sum(f[j]for j,y in spans[i])
 return f[0]-1,walk(0,[],[])
def segmentation_count_by_arity(x,teacher):
 n=len(x);f=[Counter() for _ in range(n+1)];f[n][0]=1
 for i in reversed(range(n)):
  f[i].update(f[i+1])
  for j in range(i+1,n+1):
   if i==0 and j==n:continue
   if x[i:j]in teacher:
    for m,v in f[j].items():f[i][m+1]+=v
 return {m:v for m,v in f[0].items()if m}
def best_template(y,values):
 # Minimum encoded token payload; actual sequence prefix length included
 # by optimizing each possible number of atoms (not just payload).
 n=len(y);best=[{}for _ in range(n+1)];best[n][0]=(0,())
 for i in reversed(range(n)):
  choices=[((0,y[i]),1)]+[((1,j),len(v))for j,v in enumerate(values)if v and y[i:i+len(v)]==v]
  for a,z in choices:
   c=len(V((a[1]<<1)|a[0]))
   for m,(p,t) in best[i+z].items():
    v=(p+c,(a,)+t);k=m+1
    if k not in best[i]or v<best[i][k]:best[i][k]=v
 return min((len(V(m))+c,t)for m,(c,t)in best[0].items())[1]
def arity_plan(teacher):
 counts=Counter()
 for x in teacher:counts.update(segmentation_count_by_arity(x,teacher))
 return dict(sorted(counts.items()))
def segmentations_arity(x,teacher,m):
 n=len(x);spans=[[] for _ in x]
 for i in range(n):
  for j in range(i+1,n+1):
   if i==0 and j==n:continue
   y=teacher.get(x[i:j])
   if y is not None:spans[i].append((j,y))
 def go(i,s,ys):
  if i==n:
   if len(ys)==m:yield tuple(s),tuple(ys)
   return
  if m-len(ys)>n-i:return
  yield from go(i+1,s+[(0,x[i])],ys)
  if len(ys)<m:
   for j,y in spans[i]:yield from go(j,s+[(1,len(ys))],ys+[y])
 yield from go(0,[],[])
def available_memory():
 try:
  return int(next(l.split()[1]for l in open('/proc/meminfo')if l.startswith('MemAvailable:')))*1024
 except (OSError,StopIteration):return None
def group_arity(teacher,m,deadline):
 groups=defaultdict(list);done=0;mem_start=available_memory();max_group_entry=0;complete=True
 for x,y in sorted(teacher.items(),key=lambda t:(len(t[0]),t[0])):
  # Bound immediately preceding allocation from observed exact object sizes.
  # Whole row grouping can only add len(x) sized patterns with <=len(x) vars.
  if deadline and time.perf_counter()>deadline:complete=False;break
  if mem_start is not None and max_group_entry:
   free=available_memory()
   row_count=segmentation_count_by_arity(x,teacher).get(m,0)
   if free is not None and row_count*max_group_entry>free:complete=False;break
  for pat,vals in segmentations_arity(x,teacher,m):
   if len(pat)<2:continue
   groups[pat].append((x,y,vals));done+=1
   max_group_entry=max(max_group_entry,sys.getsizeof(pat)+sum(map(sys.getsizeof,pat))+sys.getsizeof(vals)+sys.getsizeof((x,y,vals))+sys.getsizeof(groups[pat])+sys.getsizeof(groups)//max(1,len(groups)))
 return groups,dict(evaluated=done,complete_source_menu=complete,max_observed_entry_bytes=max_group_entry)
def literal_cost(x,y):return len(seq(literals(x)))+len(seq(literals(y)))
def fit(vocab,teacher,shared_solver,seconds=None):
 st=time.perf_counter();end=None if seconds is None else st+seconds
 lits=dict(teacher);rules=[];base=len(pack(vocab,lits,rules));current=base
 costs={x:literal_cost(x,y)for x,y in teacher.items()}
 plan=arity_plan(teacher);accepted=[];tried=0;allmeta=[];candidates=0
 allgroups={};last_rate=None;max_entry=0
 for arity,count in plan.items():
  if end and time.perf_counter()>end:break
  # Once an actual grouping rate and allocation are seen, do not start
  # a whole later arity estimated to exhaust the remaining resources.
  # This is a resource deferral, explicitly not an impossibility theorem.
  mem=available_memory()
  if max_entry and mem is not None and count*max_entry>mem:break
  if last_rate and end and count*last_rate>=end-time.perf_counter():break
  q=time.perf_counter();groups,meta=group_arity(teacher,arity,end)
  dt=time.perf_counter()-q
  if meta['evaluated']:last_rate=dt/meta['evaluated']
  max_entry=max(max_entry,meta['max_observed_entry_bytes'])
  meta.update(arity=arity,planned=count,source_groups=len(groups));allmeta.append(meta)
  allgroups.update(groups);del groups
  if not meta['complete_source_menu']:break
 # Global proposed savings, not a guarantee of compression or generalization.
 order=sorted(allgroups,key=lambda p:(-sum(costs[x]for x in {x for x,y,v in allgroups[p]}),p))
 completed=unresolved=skipped=0
 for p in order:
  if end and time.perf_counter()>end:break
  rows=allgroups.pop(p)
  proposed=sorted({x for x,y,v in rows if x in lits},key=lambda x:(len(x),x))
  if not proposed:skipped+=1;continue
  mincost=len(seq(p))+4
  possible=sum(costs[x]for x in proposed)+len(V(len(lits)))-len(V(len(lits)-len(proposed)))-len(V(len(rules)+1))+len(V(len(rules)))
  if possible<=mincost:skipped+=1;continue
  result=shared_solver(tuple((y,v)for x,y,v in rows),end)
  if not result['complete']:unresolved+=1;continue
  completed+=1
  if result['template'] is None:continue
  r=Rule(p,tuple(result['template']));candidates+=1
  if r in rules or possible<=len(r.wire()):continue
  newrules=rules+[r];newl=dict(lits)
  for x in proposed:newl.pop(x)
  G=Grammar(newl,newrules)
  for x in proposed:
   if G.derive(x)!=teacher[x]:newl[x]=teacher[x]
  new=current+len(r.wire())-sum(costs[x]for x in proposed if x not in newl)+len(V(len(newl)))-len(V(len(lits)))+len(V(len(newrules)))-len(V(len(rules)))
  tried+=1
  if new>=current:continue
  G=Grammar(newl,newrules)
  if any(G.derive(x)!=y for x,y in teacher.items()):continue
  assert len(pack(vocab,newl,newrules))==new
  lits,rules,current=newl,newrules,new;accepted.append(dict(arity=sum(k for k,v in p),rule_wire=len(r.wire()),remaining_literal=len(lits),wire=new))
 meta=dict(arities=allmeta,output_groups_completed=completed,output_groups_unresolved=unresolved,skipped_by_paid_bound=skipped,unvisited=len(allgroups),complete_output_menu=not allgroups and unresolved==0 and len(allmeta)==len(plan) and all(z['complete_source_menu'] for z in allmeta))
 G=Grammar(lits,rules);assert all(G.derive(x)==y for x,y in teacher.items())
 return G,dict(initial_wire=base,wire=current,generator=meta,arity_plan=plan,distinct_candidates=candidates,proposals_tried=tried,accepted=accepted,remaining_literal=len(lits),rules=len(rules),seconds=time.perf_counter()-st)
def tok(data):
 vocab=sorted(set(t for x,y in data for t in x+y));ids={t:i for i,t in enumerate(vocab)}
 teacher={}
 for x,y in data:
  a=tuple(ids[t]for t in x);b=tuple(ids[t]for t in y)
  if a in teacher and teacher[a]!=b:raise ValueError('nonfunctional observed pair')
  teacher[a]=b
 return vocab,teacher,ids
def test(shared_solver):
 # Opaque names, generic composition; learner not told semantics.
 # Test lengths and nested macro unseen. All raw pairs constructed.
 data=[]
 prim={'ax':['U'],'bz':['V'],'cy':['W']}
 for x,Y in prim.items():data.append(([x],Y))
 for x,Y in prim.items():
  data.append(([x,'m1'],Y+Y));data.append((['m2',x],['Z']+Y+['Z']))
 for x,Y in prim.items():
  for z,Z in prim.items():data.append(([x,'m3',z],Z+Y))
 vocab,T,I=tok(data);G,r=fit(vocab,T,shared_solver);v,G2=unpack(pack(vocab,G.lits,G.rules));assert v==vocab and all(G2.derive(x)==y for x,y in T.items());assert r['wire']<r['initial_wire']
 tests=[(['ax','m1','m1'],['U']*4),(['m2','bz','m1'],['Z','V','V','Z']),(['ax','m3','cy','m1'],['W','W','U'])]
 actual=[]
 for x,y in tests:
  z=G.derive(tuple(I[t]for t in x));actual.append(z==tuple(I[t]for t in y))
 # Ambiguous referenced child vs omitted child exact.
 l={(0,):(1,)};r1=Rule(((0,2),(1,0)),((1,0),));r2=Rule(((0,2),(1,0)),((0,3),))
 H=Grammar(l,[r1,r2]);assert H.derive((2,0))is AMBIG
 print(json.dumps(dict(**r,constructed_unseen=actual,source='opaque constructed grammar; no external data')))
if __name__=='__main__':
 from shared_template_adapter import solve
 test(solve)
