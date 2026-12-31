"""Generic raw adjacent-record synchronous transduction; raw line framing literal LF.
No doctest prompt markers, AST, names, labels or answer offsets in fitting.
One-hole proposal family: shared matching blocks from deterministic sequence aligner,
variable may be repeated in output. Exact scoring of every generated rule over all raw rows.
"""
import json,base64,sys,time,math,collections,difflib,struct
from collections import defaultdict,Counter
def uv(n):
 b=bytearray()
 while n>=128:b.append((n&127)|128);n>>=7
 b.append(n);return bytes(b)
def field(x):return uv(len(x))+x
def rulewire(r,g):
 p,s,parts=r;return bytes([g])+field(p)+field(s)+uv(len(parts))+b''.join(field(x) for x in parts)
def bgtrain(ds):
 C=defaultdict(Counter)
 for d in ds:
  a=b=256
  for y in d:
   for k in [(),(b,),(a,b)]:C[k][y]+=1
   a,b=b,y
 return {k:(sum(c.values()),len(c),c) for k,c in C.items()}
def logs(B,d):
 a=b=256;out=[]
 for y in d:
  n,z,c=B[()];p=(c[y]+.5)/(n+128)
  for k in [(b,),(a,b)]:
   if k in B:n,z,c=B[k];p=(c[y]+z*p)/(n+z)
  out.append(math.log(p));a,b=b,y
 return out
def pairs(ds,B):
 # observed LF boundaries; source is any preceding complete raw line, including empty.
 rows=defaultdict(list);N=0
 for d in ds:
  parts=d.split(b'\n');start=0;lp=logs(B,d);old=None
  for i,r in enumerate(parts):
   complete=i<len(parts)-1
   if not complete and not r:break
   y=r+(b'\n' if complete else b'');p=math.fsum(lp[start:start+len(y)])
   if old is not None:rows[old].append((y,complete,p));N+=1
   if complete:old=r
   start+=len(y)
 return rows,N
def proposals(rows):
 # Literal comparator with recurrence across actual contexts, vs open variable rules.
 # Match each distinct observed complete adjacent pair once; no marker-specific pattern.
 cand={};lits=set();n=0
 for x,ys in rows.items():
  for y,done,p in set(ys):
   if not done:continue
   y=y[:-1];lits.add((x,y))
   if not x or not y:continue
   sm=difflib.SequenceMatcher(None,x,y,autojunk=False)
   for m in sm.get_matching_blocks():
    if not m.size:continue
    z=x[m.a:m.a+m.size]
    r=(x[:m.a],x[m.a+m.size:],tuple(y.split(z)))
    if len(r[2])<=1:continue
    old=cand.get(r)
    if old is None:cand[r]=z
    elif old is not True and old!=z:cand[r]=True
    n+=1
 return [r for r,v in cand.items() if v is True],lits,n,len(cand)
def trie_add(T,a,r):
 q=T
 for b in a:q=q.setdefault(b,{})
 q.setdefault(None,[]).append(r)
def trie_get(T,a):
 q=T;out=list(q.get(None,()))
 for b in a:
  q=q.get(b)
  if q is None:break
  out.extend(q.get(None,()))
 return out
def fit_one(rows,rules,lits):
 # Index by longest literal anchor (left or right). Exact whole generated-rule scores.
 F={};R={}
 for i,r in enumerate(rules):
  p,s,parts=r
  if len(p)>=len(s):trie_add(F,p,i)
  else:trie_add(R,s[::-1],i)
 diag=[dict(hit=[],miss=0,x=set(),n=0) for r in rules]
 lrows=defaultdict(lambda:dict(hit=[],miss=0))
 for x,ys in rows.items():
  for i in trie_get(F,x)+trie_get(R,x[::-1]):
   p,s,parts=rules[i]
   if len(x)<=len(p)+len(s) or not x.startswith(p) or not x.endswith(s):continue
   cap=x[len(p):len(x)-len(s) if s else len(x)]
   out=cap.join(parts)+b'\n';z=diag[i];z['x'].add(x)
   for y,c,lp in ys:
    if (out==y if c else out.startswith(y)):z['hit'].append(lp)
    else:z['miss']+=1
    z['n']+=1
  for target in {y[:-1] for y,c,lp in ys if c}:
   out=target+b'\n';z=lrows[x,target]
   for y,c,lp in ys:
    if (out==y if c else out.startswith(y)):z['hit'].append(lp)
    else:z['miss']+=1
 def choose(z):
  best=(0.,0)
  for j in (1,2,3):
   g=j/4;a=math.log1p(-g);raw=z['miss']*a
   for lp in z['hit']:
    b=math.log(g)-lp;raw+=max(a,b)+math.log1p(math.exp(-abs(a-b)))
   if raw>best[0]:best=raw,j
  return best
 O=[]
 for i,(r,z) in enumerate(zip(rules,diag)):
  raw,j=choose(z);w=rulewire(r,j);net=raw-(len(w)+1)*8*math.log(2)
  if net>0:O.append((net,raw,j,'open',r,w,z['x'],len(z['hit']),z['miss']))
 for (x,y),z in lrows.items():
  # Literal proof-of-memorization control; legal on every identical earlier raw record.
  raw,j=choose(z);w=bytes([j])+field(x)+field(y);net=raw-(len(w)+1)*8*math.log(2)
  if net>0:O.append((net,raw,j,'literal',(x,y),w,{x},len(z['hit']),z['miss']))
 return O
def select(O,kind=None):
 # Learned modules on nonoverlapping activated source rows; exact total additivity on TRAIN.
 # Greedy set packing not global; frozen runtime chooses ordered first match for novel overlaps.
 sel=[];used=set();net=0.;raw=0.
 for x in sorted(O,key=lambda z:(-z[0],z[3],z[5])):
  if kind and x[3]!=kind:continue
  if not used.isdisjoint(x[6]):continue
  sel.append(x);used.update(x[6]);net+=x[0];raw+=x[1]
 return sel,dict(raw_gain=raw,net=net,count=len(sel),active_sources=len(used),code_bytes=sum(len(x[5]) for x in sel),modes=Counter(x[3] for x in sel),matches=sum(x[7] for x in sel),misses=sum(x[8] for x in sel))
def pack(sel):
 # Actual model code prefix-free records; include outer LF framing and tag/count.
 b=bytearray(b'RT1\n'+uv(len(sel)))
 for x in sel:b.append(int(x[3]=='open'));b.extend(x[5])
 return bytes(b)
def main(path):
 t=time.perf_counter();ds=[base64.b64decode(x) for x in json.load(open(path))['docs_base64']];B=bgtrain(ds);rows,N=pairs(ds,B);prep=time.perf_counter()-t
 rules,lits,n,u=proposals(rows);t1=time.perf_counter();print('pairs',N,'unique inputs',len(rows),'raw matches',n,'unique open proposals',u,'variable support',len(rules),'literal',len(lits),file=sys.stderr,flush=True)
 O=fit_one(rows,rules,lits);t2=time.perf_counter();res={}
 for kind in [None,'open','literal']:
  S,q=select(O,kind);w=pack(S);q['actual_total_bytes']=len(w);q['actual_net']=q['raw_gain']-len(w)*8*math.log(2);res[kind or 'joint']=q
  if q['actual_net']<=0: S=[];w=pack(S);q['adopted']=False
  else:q['adopted']=True
  # Literal learned source fragments are not republished; freeze locally for independent evaluation.
  open('raw_rewrite_'+(kind or 'joint')+'.bin','wb').write(w)
 print(json.dumps(dict(train_bytes=sum(map(len,ds)),documents=len(ds),rows=N,unique_input=len(rows),generated_alignments=n,unique_open_rules=u,variable_supported=len(rules),literal_candidates=len(lits),positive_generated_rules=len(O),selection=res,timing=dict(prep=prep,proposal=t1-t-prep,exact_score=t2-t1,total=time.perf_counter()-t),official_test=False),indent=2))
if __name__=='__main__':main(sys.argv[1])

