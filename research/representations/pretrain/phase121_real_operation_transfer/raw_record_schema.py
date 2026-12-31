"""Generic reversible raw repeated-record/field grammar.
Delimiters and common literal skeleton learned from source-only occurrence
statistics and actual physical training corpus code. No JSON parser or field
roles at deployment. All malformed records/documents have literal fallback.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import comb,lgamma,log
from pathlib import Path
from time import perf_counter
from itertools import product
import json,base64,sys,resource
from raw_lexical_odds import put,get

def field(x):return put(len(x))+x
def readfield(z,p):
 n,p=get(z,p);assert p+n<=len(z);return z[p:p+n],p+n
class Schema:
 def __init__(self,head=b'',tail=b'',outer=b'',inner=b'',arity=1):
  self.h=head;self.t=tail;self.s=outer;self.d=inner;self.m=arity
  assert arity>=1 and (arity==1 or inner)
 def pack(self):return b'RSC1'+field(self.h)+field(self.t)+field(self.s)+field(self.d)+put(self.m)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'RSC1';p=4;A=[]
  for _ in range(4):x,p=readfield(z,p);A.append(x)
  m,p=get(z,p);M=cls(*A,m);assert p==len(z)and M.pack()==z;return M
 def split(self,w):
  if len(w)<len(self.h)+len(self.t)or not w.startswith(self.h)or not w.endswith(self.t):return None
  q=w[len(self.h):len(w)-len(self.t)if self.t else len(w)]
  R=q.split(self.s)if self.s else [q];A=[]
  for r in R:
   t=r.split(self.d)if self.d else [r];A.append(tuple(t)if len(t)==self.m else r)
  return A
 def join(self,A):
  return self.h+self.s.join(self.d.join(x)if isinstance(x,tuple)else x for x in A)+self.t
def multinomial(C):
 n=0;m=1
 for c in C:m*=comb(n+c,c);n+=c
 return m
def stream_header(C):
 return put(len(C))+b''.join(field(x)+put(n)for x,n in sorted(C.items()))
def stream_size(X,exact=True):
 C=Counter(X);n=len(X)
 if exact:
  M=multinomial(C.values());q=((M-1).bit_length()+7)//8
 else:q=(lgamma(n+1)-sum(lgamma(c+1)for c in C.values()))/log(2)/8 if n else 0
 return len(stream_header(C))+q
def rank_stream(X):
 C=Counter(X);S=sorted(C);M=multinomial(C.values());size=((M-1).bit_length()+7)//8;n=len(X);r=0
 # Integer exact multiset rank. For training codec validation only.
 for x in X:
  p=sum(C[y]for y in S if y<x);r+=M*p//n;M=M*C[x]//n;C[x]-=1;n-=1
 return stream_header(Counter(X))+r.to_bytes(size,'big')
def decode_stream(z,p):
 m,p=get(z,p);C={}
 for _ in range(m):x,p=readfield(z,p);n,p=get(z,p);assert n>0 and x not in C;C[x]=n
 n=sum(C.values());M=multinomial(C.values());size=((M-1).bit_length()+7)//8;r=int.from_bytes(z[p:p+size],'big');p+=size;assert r<M
 S=sorted(C);X=[]
 for _ in range(n):
  # each nonempty symbol's block M*c/n exact integer
  for x in S:
   q=M*C[x]//n
   if r<q:X.append(x);C[x]-=1;M=q;n-=1;break
   r-=q
  else:raise ValueError('rank')
 return X,p
def payload(M,D):
 # Layout is explicit: 0 fallback document, 1 parsed docs with row count;
 # each parsed row flag chooses literal fallback or m field streams.
 L=bytearray(put(len(D)));S=[[]for _ in range(M.m)];parsed=0;records=0
 for w in D:
  A=M.split(w)
  if A is None:L+=b'\0'+field(w);continue
  assert M.join(A)==w;L+=b'\1'+put(len(A))
  for r in A:
   records+=1
   if isinstance(r,tuple):
    L+=b'\1';parsed+=1
    for T,x in zip(S,r):T.append(x)
   else:L+=b'\0'+field(r)
 return bytes(L),S,parsed,records
def score(M,D,exact=True):
 L,S,p,n=payload(M,D);w=M.pack()
 return len(field(w))+len(field(L))+sum(stream_size(X,exact)for X in S),p,n
def encode(M,D):
 L,S,p,n=payload(M,D);return field(M.pack())+field(L)+b''.join(rank_stream(X)for X in S)
def decode(z):
 w,p=readfield(z,0);M=Schema.read(w);L,p=readfield(z,p);S=[]
 for _ in range(M.m):X,p=decode_stream(z,p);S.append(iter(X))
 assert p==len(z);n,q=get(L,0);D=[]
 for _ in range(n):
  a=L[q];q+=1
  if a==0:x,q=readfield(L,q);D.append(x);continue
  assert a==1;k,q=get(L,q);A=[]
  for _ in range(k):
   a=L[q];q+=1
   if a==0:x,q=readfield(L,q);A.append(x)
   else:assert a==1;A.append(tuple(next(X)for X in S))
  D.append(M.join(A))
 assert q==len(L)
 for X in S:assert next(X,None) is None
 return D

def common(D):
 a=min(D);b=max(D);n=0
 while n<min(len(a),len(b))and a[n]==b[n]:n+=1
 H=a[:n];A=[w[n:][::-1]for w in D];a=min(A);b=max(A);n=0
 while n<min(len(a),len(b))and a[n]==b[n]:n+=1
 return H,a[:n][::-1]
def candidates(D,deadline):
 # Paid byte-pair dictionary, source-only. Accumulate raw substrings by
 # learned merges, no fixed punctuation or JSON knowledge. Every observed
 # byte and bigram plus learned merge strings permitted; actual time cap.
 C=Counter();S=[list(w)for w in D];W=[bytes([i])for i in range(256)]
 for w in D:C.update(bytes([a])for a in w);C.update(w[i:i+2]for i in range(len(w)-1))
 # Greedy merge proposal rank is literal length savings with explicit
 # dictionary fee. Corpus row score below chooses actual schema, not BPE.
 while perf_counter()<deadline:
  P=Counter((a,b)for w in S for a,b in zip(w,w[1:]))
  if not P:break
  k,n=max(P.items(),key=lambda z:(z[1]*(len(W[z[0][0]])+len(W[z[0][1]]))-len(W[z[0][0]])-len(W[z[0][1]]),z[0]))
  a,b=k;x=W[a]+W[b]
  # Actual raw byte replacement code includes the candidate spelling once.
  # One token ID uses ULEB, approximate proposal only. Stop by no literal gross saving.
  if n<=1 or n*(len(x)-1)<=len(field(x)):break
  i=len(W);W.append(x);C[x]+=n
  for j,w in enumerate(S):
   v=[];p=0
   while p<len(w):
    if p+1<len(w)and w[p]==a and w[p+1]==b:v.append(i);p+=2
    else:v.append(w[p]);p+=1
   S[j]=v
 # All observed single/bigrams and learned merge strings. Rank by gross
 # literal frequency saving only; no safe exclusion based on rank.
 return [b for b,n in sorted(C.items(),key=lambda it:(-it[1]*max(1,len(it[0]))+len(field(it[0])),len(it[0]),it[0]))]

def fit(D,seconds):
 t=perf_counter();end=t+seconds;base=Schema();best=base;bestscore=score(base,D);H,T=common(D)
 # Reserve source-only candidate preparation by observed raw bytes and
 # actual caller total; finite menu time-limited. No answer access.
 C=candidates(D,min(end,t+seconds/4));outer=[];checked=0;ranked=0
 for h,z in [(b'',b''),(H,T)]:
  for s in C:
   if perf_counter()>=end:break
   M=Schema(h,z,s);Q=score(M,D,False);outer.append((Q[0],M));ranked+=1
   # exact physical source-only comparator for best apparent raw grammar.
   if Q[0]<bestscore[0]:
    P=score(M,D,True);checked+=1
    if P[0]<bestscore[0]:best=M;bestscore=P
 outer.sort(key=lambda z:z[0])
 # Inner delimiter/arity candidate ranking from actual source records.
 # Every offered outer can be explored; time cap not a no-go.
 for _,M0 in outer:
  if perf_counter()>=end:break
  records=[r[0]for w in D for r in (M0.split(w)or[])if isinstance(r,tuple)]
  if not records:continue
  opts=[]
  for d in C:
   if perf_counter()>=end:break
   if d==M0.s:continue
   K=Counter(len(r.split(d))for r in records)
   # Highest parsed coverage, then slot count; rank only. All actual
   # observed arities>1 remain offered if time admits.
   for m,n in K.items():
    if m>1:opts.append((-n,-m,d,m))
  opts.sort()
  for _,__,d,m in opts:
   if perf_counter()>=end:break
   M=Schema(M0.h,M0.t,M0.s,d,m);P=score(M,D,False)
   if P[0]<bestscore[0]:
    Q=score(M,D,True);checked+=1
    if Q[0]<bestscore[0]:best=M;bestscore=Q
 if Schema.read(best.pack()).pack()!=best.pack():raise AssertionError('wire')
 # Actual full reversible physical code for selected grammar only.
 # Runtime not silently omitted, deadline is soft at final materialization.
 z=encode(best,D);assert len(z)==bestscore[0]and decode(z)==D
 return best,dict(scope='source-only generic record/slot schema; paid actual reversible corpus code',rows=len(D),source_bytes=sum(map(len,D)),base_code=score(base,D)[0],selected_code=len(z),schema_bytes=len(best.pack()),schema_hex=best.pack().hex(),head_bytes=len(best.h),tail_bytes=len(best.t),outer_bytes=len(best.s),inner_bytes=len(best.d),arity=best.m,parsed_records=bestscore[1],records=bestscore[2],delimiter_candidates=len(C),outer_ranked=ranked,exact_compares=checked,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 # constructed exact roundtrip only. No format rules.
 D=[b'abcXfooYbarXbobYcatZ',b'abcXdogYfooZ',b'bad'];M=Schema(b'abc',b'Z',b'X',b'Y',2);z=encode(M,D);assert decode(z)==D and len(z)==score(M,D)[0];print('PASS schema roundtrip')

def relational_fit(D,min_fields,repeated,seconds,prep_seconds):
 """Source-only grammar selected by complete-document coverage first
 (graph role interface must not silently omit records), then actual corpus
 code. min_fields is declared operator arity requirement, not slot roles.
 """
 t=perf_counter();end=t+seconds;H,T=common(D);C=candidates(D,min(end,t+prep_seconds));outer=[];nrank=0;checked=0;best=None
 for h,z in dict.fromkeys([(b'',b''),(H,T)]):
  for s in ([b'']+C if repeated else [b'']):
   if perf_counter()>=end:break
   M=Schema(h,z,s);R=[M.split(w)for w in D];rep=sum(r is not None and len(r)>1 for r in R)
   if repeated and not rep:continue
   Q=score(M,D,False);outer.append((-rep,Q[0],M));nrank+=1
 outer.sort(key=lambda x:x[:2]);proposed=0;ranked=0
 for _,__,M0 in outer:
  if perf_counter()>=end:break
  A=[M0.split(w)for w in D];records=[r[0]for a in A if a is not None for r in a]
  if not records:continue
  opts=[]
  for d in C:
   if perf_counter()>=end:break
   if d==M0.s:continue
   # Determine complete document multiplicity per possible arity from
   # all records; wrong splits remain literal fallback.
   count=Counter();allrows=Counter()
   for a in A:
    if a is None:continue
    k=[len(r[0].split(d))for r in a]
    allrows.update(k)
    if k and len(set(k))==1 and k[0]>=min_fields:count[k[0]]+=1
   for m in allrows:
    if m>=min_fields:opts.append((-count[m],-allrows[m],d,m))
  opts.sort()
  for neg,ar,d,m in opts:
   if perf_counter()>=end:break
   proposed+=1;coverage=-neg
   if not coverage:continue
   if best is not None and coverage<best[0]:continue # declared coverage first, safe
   M=Schema(M0.h,M0.t,M0.s,d,m);P=score(M,D,False);ranked+=1
   Q=score(M,D,True);checked+=1
   if best is None or coverage>best[0]or(coverage==best[0]and Q[0]<best[1]):best=(coverage,Q[0],M,Q)
  # Once complete coverage is achieved, continue price optimization until
  # time cap; no completeness/global optimum claimed.
 if best is None:return None,dict(status='unresolved/no admitted schema',rows=len(D),outer_ranked=nrank,proposed=proposed,seconds=perf_counter()-t)
 coverage,price,M,Q=best;wire=encode(M,D);assert len(wire)==price and decode(wire)==D
 return M,dict(status='valid selected source-only schema; finite search incomplete if deadline',rows=len(D),raw_bytes=sum(map(len,D)),schema_bytes=len(M.pack()),schema_hex=M.pack().hex(),code_bytes=price,base_code=score(Schema(),D)[0],complete_docs=coverage,parsed_records=Q[1],records=Q[2],arity=M.m,delimiter_candidates=len(C),outer_ranked=nrank,nested_proposed=proposed,nested_ranked=ranked,exact_compares=checked,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def relational_fit_probe(D,min_fields,repeated,seconds):
 """Decision-changing schema search: derive structural candidate pairs
 from all substring separators of short raw probes; full exact coverage
 upper permits safe rejection. Unvisited probes/grammars unresolved.
 No answer/grammar-specific delimiter. Complete coverage implies any
 delimiter used in the probe's field structure is a raw probe substring.
 """
 t=perf_counter();end=t+seconds;H,T=common(D);best=None;seen=set();generated=0;replays=0;pruned=0;probes=0
 # Deterministic source-only order cheap first. Preserve distinct literal
 # shapes; no known format or desired field string.
 for w in sorted(set(D),key=lambda x:(len(x),x)):
  if perf_counter()>=end:break
  probes+=1;C=Counter(w[i:j]for i in range(len(w))for j in range(i+1,len(w)+1))
  # Inner grammar with m>=2 must use at least one delimiter occurrence.
  # Candidate all exact spellings, rank by repeated literal gross saving.
  S=sorted(C,key=lambda x:(-len(x)*C[x],len(x),x))
  for h,z in dict.fromkeys([(b'',b''),(H,T)]):
   if not w.startswith(h)or not w.endswith(z)or len(w)<len(h)+len(z):continue
   s0=w[len(h):len(w)-len(z)if z else len(w)]
   for s in (S if repeated else [b'']):
    if perf_counter()>=end:break
    if repeated and s not in s0:continue
    A=s0.split(s)if s else[s0]
    if repeated and len(A)<2:continue
    # A common inner separator must appear in every probe record. This
    # is a structural necessary condition for parsing *this* probe,
    # not a global exclusion across documents.
    d0=min(A,key=len)
    if not d0:continue
    inner=sorted(set(d0[i:j]for i in range(len(d0))for j in range(i+1,len(d0)+1)),key=lambda x:(-len(x)*d0.count(x),len(x),x))
    for d in inner:
     if perf_counter()>=end:break
     if d==s:continue
     ks=[len(a.split(d))for a in A]
     if not ks or ks[0]<min_fields or any(k!=ks[0]for k in ks):continue
     M=Schema(h,z,s,d,ks[0]);z0=M.pack()
     if z0 in seen:continue
     seen.add(z0);generated+=1
     # Exact per-document parse coverage, early upper when cannot beat
     # best. Also ensure actual repeated source records exist.
     c=0;rep=False
     for j,x in enumerate(D):
      R=M.split(x);good=R is not None and all(isinstance(a,tuple)for a in R)
      c+=int(good);rep|=bool(good and len(R)>1)
      if best is not None and c+len(D)-j-1<best[0]:pruned+=1;break
     else:
      if repeated and not rep:continue
      Q=score(M,D,True);replays+=1
      if best is None or c>best[0]or(c==best[0]and Q[0]<best[1]):best=(c,Q[0],M,Q)
  if not repeated and best is not None and best[0]==len(D) and perf_counter()<end:break
 if best is None:return None,dict(status='unresolved/no admitted schema',docs=len(D),probes=probes,generated=generated,seconds=perf_counter()-t)
 c,price,M,Q=best;z=encode(M,D);assert len(z)==price and decode(z)==D
 return M,dict(status='valid source-only probe-derived schema',docs=len(D),raw_bytes=sum(map(len,D)),complete_docs=c,code_bytes=price,base_code=score(Schema(),D)[0],schema_bytes=len(M.pack()),schema_hex=M.pack().hex(),arity=M.m,probes=probes,proposed=generated,exact_replays=replays,safe_coverage_pruned=pruned,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
