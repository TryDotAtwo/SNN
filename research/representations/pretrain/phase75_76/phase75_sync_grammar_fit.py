"""Source-only generic paired-byte synchronous program acquisition.
Existing learned LF capture ABI is transferred. No known operation names,
semantic labels, token grammar, or dataset-specific primitives in learner.
"""
from phase75_sync_grammar import *
from hashlib import sha256
from heapq import heapify,heappush,heappop
from itertools import chain
import json,math,resource

def h(z):return sha256(z).hexdigest()
def literal_rule(x,y):return Rule((x,),(y,)).wire()
def fee(z):return len(field(z))

def pairs(raw):
 D={};n=0
 for w in raw.split(b'\n\n'):
  if not w:continue
  u=w.split(b'\n');assert len(u)==2 and all(u);x,y=u
  assert x not in D or D[x]==y;D[x]=y;n+=1
 return D,n

def factor_output(y,V):
 n=len(y);cost=[0]*(n+1);step=[None]*n;codes=tuple(vwire(j)for j in range(len(V)))
 for i in range(n-1,-1,-1):
  c=bytes((y[i],));z=lit(c);best=(len(z)+cost[i+1],z,i+1)
  for j,v in enumerate(V):
   if v and y.startswith(v,i):
    u=(len(codes[j])+cost[i+len(v)],codes[j],i+len(v))
    if u<best:best=u
  cost[i]=best[0];step[i]=best[1:]
 z=[];i=0
 while i<n:w,i=step[i];z.append(w)
 r=b''.join(z);P=unpat(r);assert b''.join(x if isinstance(x,bytes)else V[x]for x in P)==y;return P

def decompositions(x,y,D):
 m=[]
 for i in range(len(x)):
  for j in range(i+1,len(x)+1):
   q=x[i:j]
   if q!=x and q in D and D[q] in y:m.append((i,j,q))
 m.sort();A=[]
 def rec(start,last,cur):
  for t in range(start,len(m)):
   i,j,q=m[t]
   if i<last:continue
   u=cur+((i,j,q),);A.append(u);rec(t+1,j,u)
 rec(0,0,());return A,len(m)

def rule_for(x,y,segments,D):
 X=[];V=[];p=0
 for j,(a,b,q)in enumerate(segments):
  if a>p:X.append(x[p:a])
  X.append(j);V.append(D[q]);p=b
 if p<len(x):X.append(x[p:])
 if len(V)==1 and not any(isinstance(z,bytes)for z in X):return None
 Y=factor_output(y,V);r=Rule(tuple(X),Y);w=r.wire();return w,tuple(q for a,b,q in segments)

def proposal(D,source,deadline):
 keys=tuple(sorted(source));S={};metrics=Counter();lat={x:fee(literal_rule(x,y))for x,y in D.items()if x not in source}
 for idx,x in enumerate(keys):
  if perf_counter()>=deadline:break
  y=source[x];m,c=decompositions(x,y,D);metrics['child_occurrences']+=c;metrics['source_rows_started']+=1
  for seg in m:
   metrics['decompositions']+=1;r=rule_for(x,y,seg,D)
   if r is None:continue
   w,v=r;need=tuple(sorted(set(x for x in v if x in lat)));W=S.setdefault(w,{})
   if idx not in W or (sum(lat[x]for x in need),need)<(sum(lat[x]for x in W[idx]),W[idx]):W[idx]=need
  metrics['source_rows_completed']+=1
 return keys,S,lat,dict(metrics,complete=metrics['source_rows_completed']==len(keys),proposed_rules=len(S))

def select(keys,S,lat,D,source):
 f=[fee(literal_rule(x,source[x]))for x in keys];remaining=set(range(len(keys)));chosen=[];latent=set();H=[]
 # Conservative fixed all-support latent dependency price. This is an
 # offered source code-saving ranking, not global grammar optimization.
 U={w:set().union(*map(set,rows.values()))if rows else set()for w,rows in S.items()};price={w:fee(w)+sum(lat[q]for q in U[w])for w in S}
 for w,A in S.items():
  g=sum(f[i]for i in A)-price[w]
  if g>0:H.append((-g,w))
 heapify(H);checks=0
 while H:
  old,w=heappop(H);A=remaining.intersection(S[w]);g=sum(f[i]for i in A)-price[w];checks+=1
  if g<=0:continue
  if -g!=old:heappush(H,(-g,w));continue
  chosen.append(w)
  for i in A:latent.update(S[w][i])
  remaining.difference_update(A)
 R=tuple(sorted(set(chosen)|{literal_rule(keys[i],source[keys[i]])for i in remaining}|{literal_rule(x,D[x])for x in latent}));return R,dict(macros=len(chosen),literal_observed=len(remaining),latent_literals=len(latent),covered=len(keys)-len(remaining),heap_checks=checks,rule_bytes=sum(map(fee,R))),tuple(chosen)

def inverse_unary(x,y,R):
 if R.arity!=1 or 0 not in R.used:return None
 p=R.X[0]if isinstance(R.X[0],bytes)else b'';s=R.X[-1]if isinstance(R.X[-1],bytes)else b''
 if len(x)<=len(p)+len(s)or not x.startswith(p)or not x.endswith(s):return None
 q=x[len(p):len(x)-len(s)if s else len(x)];assert q and len(q)<len(x)
 m=sum(type(v)is int for v in R.Y);L=sum(len(v)for v in R.Y if isinstance(v,bytes));n=len(y)-L
 if n<=0 or n%m:return None
 n//=m;o=0;z=None
 for v in R.Y:
  if isinstance(v,bytes):
   if not y.startswith(v,o):return None
   o+=len(v)
  else:
   u=y[o:o+n];o+=n
   if z is None:z=u
   elif z!=u:return None
 if o!=len(y)or not z:return None
 return q,z

def infer(source,macros,deadline):
 R=[Rule.read(w)for w in macros];R=[r for r in R if r.arity==1 and r.used];C=defaultdict(Counter);n=0;known_match=0;known_conflict=0;complete=True
 for r in R:
  for x,y in source.items():
   if perf_counter()>=deadline:complete=False;break
   n+=1;v=inverse_unary(x,y,r)
   if v is None:continue
   q,z=v
   if q in source:
    if source[q]==z:known_match+=1
    else:known_conflict+=1
   else:C[q][z]+=1
  if not complete:break
 A={q:next(iter(v))for q,v in C.items()if len(v)==1};return A,dict(unary_rules=len(R),attempts=n,known_consistent=known_match,known_conflict=known_conflict,latent_distinct=len(C),latent_unambiguous=len(A),latent_conflict=len(C)-len(A),max_witnesses=max((sum(v.values())for v in C.values()),default=0),complete=complete)

def main():
 t=perf_counter();raw=Path('phase75_scan_fit.raw').read_bytes();assert h(raw)==json.load(open('phase75_scan_fit.raw.meta.json'))['raw_sha'];D,n=pairs(raw);assert n==len(D);mem=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;budget=json.load(open('mixed_frame_phase73_byte_score_result.json'))['native_budget']*len(raw)/Path('mixed_frame_phase73_fit.raw').stat().st_size;end=t+budget
 keys,S,L,p=proposal(D,D,end);R,a,A=select(keys,S,L,D,D);print('initial',p,a,flush=True);Path('phase75_sync_initial_rules.json').write_text(json.dumps([w.hex()for w in R]));lat,inv=infer(D,A,end);D2={**D,**lat};print('inverse',inv,flush=True);keys2,S2,L2,p2=proposal(D2,D,end);R2,b,B=select(keys2,S2,L2,D2,D);print('expanded',p2,b,flush=True);Path('phase75_sync_inverse_rules.json').write_text(json.dumps([w.hex()for w in R2]));Path('phase75_sync_literal_rules.json').write_text(json.dumps([literal_rule(x,y).hex()for x,y in sorted(D.items())]));meta=dict(scope='source only complete offered known-child decomposition, min exact output encoding per chosen child subset; inverse unambiguous latent child candidates, conservative greedy code cover not global; no test',source_sha=h(raw),source_records=n,initial_proposals=p,initial=a,inverse=inv,expanded_proposals=p2,expanded=b,seconds=perf_counter()-t,budget=budget,memory=mem,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase75_sync_acquisition.json').write_text(json.dumps(meta,indent=2));print('complete',meta,flush=True)
if __name__=='__main__':main()
