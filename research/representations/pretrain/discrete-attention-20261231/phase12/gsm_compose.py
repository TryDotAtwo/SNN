"""Learn compositional precedence on top of frozen, learned raw GRA1 operators.
No annotated expression start flags or operator names. Maximal contiguous chain
of observed decimal spans whose raw connecting gaps are known native op aliases.
Parentheses/content outside this declared grammar abstain to binary fallback.
"""
import itertools,sys,json,time,math,hashlib
from collections import defaultdict
from gsm_raw_arithmetic import *
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
def fold(values,ids,ranks,right):
 vals=[values[0]];ops=[]
 def red():
  b=vals.pop();a=vals.pop();i=ops.pop()
  if a is None or b is None:vals.append(None);return
  vals.append(apply(OPS[i],a,b))
 for x,i in zip(values[1:],ids):
  while ops and (ranks[ops[-1]]>ranks[i] or (ranks[ops[-1]]==ranks[i] and not right)):red()
  ops.append(i);vals.append(x)
 while ops:red()
 return vals[0]
def ranks_all(ids):
 # Ordered set partitions: ranks have no unused slots; all relative equality/order.
 ids=tuple(ids)
 def go(parts,j):
  if j==len(ids):
   yield {x:i for i,p in enumerate(parts) for x in p};return
  x=ids[j]
  for i in range(len(parts)):
   q=list(parts);q[i]=q[i]+(x,);yield from go(q,j+1)
  for i in range(len(parts)+1):
   q=list(parts);q.insert(i,(x,));yield from go(q,j+1)
 yield from go([],0)
def compwire(config):
 out=b'GRC1'+uv(len(config))
 for (bo,s),(r,right) in sorted(config.items()):
  out+=field(bo)+field(s)+bytes([right])+uv(len(r))+b''.join(bytes([i,k]) for i,k in sorted(r.items()))
 return out
def prep(D,R,T,rules,L):
 # Build actual causal event candidates, including longer B after earlier horizon.
 # Event records contain no target data in source prediction; only likelihood evaluation.
 by=defaultdict(list);groups=defaultdict(dict)
 for rank,rule in enumerate(rules):
  op,bo,s,oid,g,va=rule;by[op].append((rank,rule))
  if oid<8:groups[(bo,s)][op]=oid
 fixed=[];changed=defaultdict(list)
 for j,(di,i,op,gap,eb,a,b) in enumerate(R):
  d=D[di];tt=T[di]
  for rank,rule in by[op]:
   _,bo,s,oid,g,va=rule
   if not gap.startswith(bo):continue
   p=eb+len(bo)
   if p>=len(d):continue
   v=render(apply(OPS[oid],a,b)) if oid<10 else va.get((a,b)) if oid==254 else va
   old=(v+s) if v is not None else None
   group=(bo,s)
   if oid<8 and group in groups:
    mp=groups[group];k=i-1;ids=[oid]
    while k>0:
     raw=d[tt[k-1][1]:tt[k][0]]
     if raw not in mp:break
     ids.append(mp[raw]);k-=1
    if len(ids)>1:
     x=tuple(tt[z][2] for z in range(k,i+1));ids=tuple(reversed(ids))
     assert len(x)==len(ids)+1
     changed[group].append((di,p,rank,g,old,x,ids));continue
   if old is not None:
    e=min(p+len(old),len(d));ok=d[p:e]==old[:e-p];lp=L[di][e]-L[di][p]
    fixed.append((di,p,e,rank,ok,lp,g))
 fixed.sort()
 return fixed,changed
def events(D,L,records,conf):
 out=[]
 for di,p,rank,g,old,x,ids in records:
  if conf is None:pred=old
  else:
   ranks,right=conf;v=render(fold(x,ids,ranks,right));pred=v
  if pred is None:continue
  if conf is not None:raise AssertionError('suffix supplied separately')
  e=min(p+len(pred),len(D[di]));ok=D[di][p:e]==pred[:e-p];lp=L[di][e]-L[di][p]
  out.append((di,p,e,rank,ok,lp,g))
 return sorted(out)
def comp_events(D,L,rec,k,conf):
 if conf is None:return events(D,L,rec,None)
 ranks,right=conf;bo,s=k;out=[]
 # Identical expression/operator sequence across records evaluated once.
 memo={}
 for di,p,rank,g,old,x,ids in rec:
  key=x,ids
  if key not in memo:memo[key]=render(fold(x,ids,ranks,right))
  v=memo[key]
  if v is None:continue
  pred=v+s;e=min(p+len(pred),len(D[di]));ok=D[di][p:e]==pred[:e-p];lp=L[di][e]-L[di][p]
  out.append((di,p,e,rank,ok,lp,g))
 return sorted(out)
def score_all(*lists):
 from heapq import merge
 last=-1;end=-1;gain=0.;n=h=0
 for di,p,e,rank,ok,lp,g in merge(*lists):
  if di!=last:last=di;end=-1
  if p<end:continue
  end=e;gain+=loss_gain(lp,ok,g);n+=1;h+=ok
 return gain,n,h
def run(filename,basefile,grammarfile):
 t=time.perf_counter();D=docload(filename);B,order=unpackbase(open(basefile,'rb').read())
 _,rules=unpackgrammar(open(grammarfile,'rb').read());R,by,T=extract(D);L=[cumul(d,B,order) for d in D]
 fixed,changed=prep(D,R,T,rules,L)
 old={k:comp_events(D,L,rec,k,None) for k,rec in changed.items()}
 conf={};base=score_all(fixed,*old.values());print('baseline',base,'groups',len(changed),'multi',sum(map(len,changed.values())),flush=True)
 # Scope each candidate rank map to only native op IDs actually co-occurring in raw chains.
 # All possible relative precedence/equality and common associativity evaluated for this scope.
 # Candidate order groups by observed count; greedy across groups, exact global causal score every trial.
 best=base;chosen={};stats=[]
 for k,rec in sorted(changed.items(),key=lambda z:-len(z[1])):
  ids=sorted(set(i for x in rec for i in x[-1]))
  alternatives=0;winner=None;bestnet=0.;winraw=best
  # No arbitrary hard cap: finite number derived from opcode library and observed scope.
  # For large groups repeated native ops and parse signatures reduce work.
  static=[fixed]+[chosen.get(j,old[j]) for j in old if j!=k]
  for ranks in ranks_all(ids):
   for right in (False,True):
    ev=comp_events(D,L,rec,k,(ranks,right));r=score_all(*static,ev);alternatives+=1
    extra=len(compwire({**conf,k:(ranks,right)}))-(len(compwire(conf)) if conf else 0)
    net=r[0]-best[0]-extra*8*math.log(2)
    if net>bestnet:bestnet=net;winner=(ranks,right,ev);winraw=r
  if winner:
   r,rr,ev=winner;conf[k]=(r,rr);chosen[k]=ev;best=winraw
  st={'boundary_hex':k[0].hex(),'suffix_hex':k[1].hex(),'multi_events':len(rec),'opcode_ids':ids,'tested':alternatives,'net_increment':bestnet,'accepted':bool(winner),'ranks':winner[0] if winner else None,'right':winner[1] if winner else None}
  stats.append(st);print(st,flush=True)
 wire=compwire(conf) if conf else b'';open('gsm_compose.bin','wb').write(wire)
 result={'baseline':base,'selected':best,'wire_bytes':len(wire),'wire_sha256':hashlib.sha256(wire).hexdigest(),'groups':stats,'seconds':time.perf_counter()-t}
 open('gsm_compose_result.json','w').write(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run(*sys.argv[1:])