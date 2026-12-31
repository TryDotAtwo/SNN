"""Train typed name registration and per-attribute memory from unlabeled emitted byte runs.
No separator, word kind, field progression, table name, or timestamp hardcoded. FIT-only.
"""
from tz_front import split,vint,frontwire
from collections import defaultdict,Counter
import numpy as np,math
LOG2=math.log(2)
def records(d,S,offset):
 z=split(d,S);out=[];seen=[]
 for t,(i,w) in enumerate(z):
  # Typed role of a new run can use its first already seen byte and earlier complete span spelling.
  # Distinguish start-of-document from an actual empty spelling without relying on delimiter semantics.
  v=(int(w[0] in S),seen[-offset] if len(seen)>=offset else None)
  out.append((i,w,v));seen.append(w)
 return out
def rw(r):
 b,m=r;return bytes([b])+ (b'\0' if m is None else vint(1+len(m))+m)
def rate(hit,miss):
 a=np.asarray(hit,dtype=np.float64)
 if not len(a):return 0,0.
 # Hit multiplier 1+f*(1/p−1). Miss 1−f. Concavity of the complete proper likelihood.
 d=1/a-1
 def score(k):return float(np.log1p((k/256.)*d).sum()+miss*math.log1p(-k/256.))
 lo,hi=0,255
 while hi-lo>1:
  m=(lo+hi)//2;f=m/256.;s=np.sum(d/(1.+f*d))-miss/(1.-f)
  if s>0:lo=m
  else:hi=m
 return max(((k,score(k)) for k in set((0,lo,hi))),key=lambda v:(v[1],-v[0]))
def offer(d,pos,actual,old,P):
 # All raw choices are causal: first byte of current run is already observed.
 # If true current run ends early, its next opposite-class byte is a charged miss unless EOF.
 if old is None or len(old)<2 or old[0]!=actual[0]:return [],None
 n=min(len(old),len(actual));j=1
 while j<n and old[j]==actual[j]:j+=1
 miss=(pos+j if j<len(old) and pos+j<len(d) else None)
 return list(range(pos+1,pos+j)),miss
def obs(docs,P,allr,a=None,mode='free'):
 H=defaultdict(list);M=Counter();counts=Counter();gaps=defaultdict(list)
 for d,ps,rows in zip(docs,P,allr):
  reg=None;last={};memory={};prior={}
  for t,(pos,w,v) in enumerate(rows):
   if mode=='free':donor=last.get(v);gap=None
   else:
    rec=memory.get((reg,v)) if reg is not None else None
    # Re-entry only: another handle owned the last completed payload of this role and
    # this same handle has an older committed value. Both compared arms get identical wakes.
    live=rec is not None and prior.get(v)!=reg
    donor=(rec[0] if mode=='key' else last[v]) if live else None;gap=t-rec[1] if live else None
   if donor is not None:
    counts[v]+=1
    if gap is not None:gaps[v].append(gap)
    inds,mi=offer(d,pos,w,donor,ps);H[v].extend(float(ps[k]) for k in inds)
    if mi is not None:M[v]+=1
   # At the first byte of the following run this payload has finished, so read/write
   # for this run is charged before any update and its key is exactly the start handle.
   if a is not None and reg is not None:memory[reg,v]=(w,t)
   if a is not None:prior[v]=reg
   last[v]=w
   if a is not None and v==a:reg=w
 return H,M,counts,gaps
def sites(O):
 H,M,C,G=O;S={};changes=[]
 for role,h in H.items():
  n,m=rate(h,M[role]);price=len(rw(role))+1;net=m-price*8*LOG2
  if net>0 and n:
   changes.append((net,role,n,m,price))
 # Header count framed via varint; optimal fixed-cardinality set by sorted independent gains.
 changes.sort(key=lambda v:(-v[0],rw(v[1])))
 best=(0.,0);total=0.
 for j,e in enumerate(changes,1):
  total+=e[0];q=total-8*LOG2*len(vint(j))
  if q>best[0]:best=(q,j)
 kept=changes[:best[1]]
 return {r:n for _,r,n,_,_ in kept},sum(m for _,_,_,m,_ in kept)
def advance(docs,P,R,S):
 out=[]
 for d,ps,rows in zip(docs,P,R):
  prev={};q=ps.copy()
  for i,w,v in rows:
   k=S.get(v,0);z=prev.get(v)
   if k and z is not None:
    h,m=offer(d,i,w,z,ps);f=k/256.
    if h:q[h]=(1-f)*q[h]+f
    if m is not None:q[m]*=1-f
   prev[v]=w
  out.append(q)
 return out
def modelwire(S,offset,ls,a=None,ns=None):
 if not ls and not ns:return b''
 fw=frontwire(S);w=b'TO1'+vint(len(fw))+fw+bytes([offset])+vint(len(ls))
 for v,j in sorted(ls.items(),key=lambda kv:rw(kv[0])):w+=rw(v)+bytes([j])
 if a is None:return w+b'\0'
 w+=b'\1'+rw(a)+vint(len(ns))
 for v,j in sorted(ns.items(),key=lambda kv:rw(kv[0])):w+=rw(v)+bytes([j])
 return w
def learn(docs,P,S):
 N=sum(map(len,docs));record=[];winner=None
 for offset in (1,2):
  R=[records(d,S,offset) for d in docs];K=sum(map(len,R));O=obs(docs,P,R);ls,lg=sites(O);w0=modelwire(S,offset,ls);net0=lg-8*LOG2*len(w0)
  if net0<=0:ls={};lg=0.;w0=b'';net0=0.
  PP=advance(docs,P,R,ls);gain0=math.fsum(float(np.log(q/p).sum()) for q,p in zip(PP,P));assert abs(lg-gain0)<1e-6
  # Count actual reactivation of a previously distinct handle, not one-time spellings or repeated constants.
  C=Counter()
  for rows in R:
   recent={};seen=defaultdict(set)
   for i,w,v in rows:
    if v in recent and recent[v]!=w and w in seen[v]:C[v]+=1
    seen[v].add(w);recent[v]=w
  # Explicit proposal-work allocation: each complete role sweep visits K raw-run events;
  # each arm and offset may scan at most 5 run events per source byte (WB order0..4).
  # Both arms and the two offsets are charged separately; this is a work cap, not semantic pruning.
  budget=(5*N)//max(1,K);A=sorted(C,key=lambda v:(-C[v]/(1+len(rw(v))),rw(v)))[:budget]
  cases=[];bestkey=(net0,lg,w0,None,{},0.);bestdecoy=(net0,lg,w0,None,{},0.)
  for a in A:
   arms=[]
   for tag in ('key','decoy'):
    o=obs(docs,PP,R,a,tag);ns,ng=sites(o);w=modelwire(S,offset,ls,a,ns) if ns else w0;net=lg+ng-8*LOG2*len(w)
    ent=(net,lg+ng,w,a,ns,ng)
    if tag=='key' and net>bestkey[0]:bestkey=ent
    if tag=='decoy' and net>bestdecoy[0]:bestdecoy=ent
    arms.append(dict(raw_nats=ng,net_over_lex=net-net0,sites=len(ns),wakes=sum(o[2].values()),covered_reads=sum(o[2][v] for v in ns),memory_distance_median=float(np.median([k for v in ns for k in o[3][v]])) if ns else None))
   cases.append(dict(role_hex=rw(a).hex(),reentries=C[a],arms=arms))
  def info(z):return dict(net=z[0],raw=z[1],wire=z[2].hex(),selected_native=bool(z[4]),extra_raw=z[5])
  record.append(dict(offset=offset,n_runs=K,handle_roles=len(C),budget=budget,n_tested=len(A),lex_sites=len(ls),lex_raw=lg,lex_wire=w0.hex(),key=info(bestkey),decoy=info(bestdecoy),cases=cases))
 return record
