"""Raw learned nested expression parser, one arbitrary literal opener/
closer pair, arbitrary lexical separator and learned operation token rank.
Causal earliest-complete token scan, opaque leaves. No format/answer labels."""
from dataclasses import dataclass,field as dcfield
from collections import Counter,defaultdict
from time import perf_counter
from itertools import permutations
from raw_record_schema import field,readfield,put,get,stream_size,rank_stream,decode_stream
from causal_schema_rpr import Meter,Refused,zig,zag

class TimeRefused(Exception):pass
def check(deadline):
 if perf_counter()>=deadline:raise TimeRefused()

class Matcher:
 def __init__(self,p):
  if not p:raise ValueError('nonempty')
  self.p=bytes(p);self.k=0;T=[0]*len(p)
  for i in range(1,len(p)):
   k=T[i-1]
   while k and p[i]!=p[k]:k=T[k-1]
   T[i]=k+(p[i]==p[k])
  self.T=T
 def step(self,c):
  k=self.k;p=self.p;T=self.T
  while k and p[k]!=c:k=T[k-1]
  if p[k]==c:k+=1
  hit=k==len(p)
  self.k=T[-1]if hit else k
  return hit

@dataclass
class Node:
 a:int
 left:int
 parent:int
 depth:int
 right:int=-1
 b:int=-1
 children:list=dcfield(default_factory=list)

class Scanner:
 """Earliest END greedy nonoverlap tokenization. At same end, longest
 eligible occurrence wins. Future earlier-start longer match cannot
 retract a committed token. Different from offline leftmost-longest."""
 def __init__(self,O,C,meter=None):
  if not O or not C or O==C:raise ValueError('distinct nonempty literals')
  self.O=bytes(O);self.C=bytes(C);self.M=(Matcher(O),Matcher(C))
  self.w=bytearray();self.nodes=[];self.stack=[];self.done=[];self.last=0
  self.meter=meter if meter is not None else Meter()
 def step(self,c):
  self.meter.add('scan_bytes');self.w.append(c);end=len(self.w);A=[]
  for k,m in enumerate(self.M):
   if m.step(c):
    a=end-len(m.p)
    if a>=self.last:A.append((a,k))
  if not A:return None
  a,k=min(A);self.last=end;self.meter.add('delimiter_tokens')
  if k==0:
   p=self.stack[-1]if self.stack else -1;n=len(self.nodes)
   self.nodes.append(Node(a,end,p,len(self.stack)));self.meter.add('nodes')
   if p>=0:self.nodes[p].children.append(n)
   self.stack.append(n)
  elif self.stack:
   n=self.stack.pop();z=self.nodes[n];z.right=a;z.b=end;self.done.append(n)
   self.meter.add('complete_nodes');return n
  return None
 def feed(self,w,deadline=float('inf')):
  for i,c in enumerate(w):
   # A whole observed token always committed without reading future.
   if deadline!=float('inf'):check(deadline)
   self.step(c)
  return self

@dataclass(frozen=True)
class Grammar:
 opener:bytes
 closer:bytes
 sep:bytes
 operator:int
 min_operands:int=1
 def __post_init__(self):
  if not self.opener or not self.closer or self.opener==self.closer or self.min_operands<0:raise ValueError('grammar')
 def pack(self):
  return b'NXP1'+field(self.opener)+field(self.closer)+field(self.sep)+put(zig(self.operator))+put(self.min_operands)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NXP1';p=4;O,p=readfield(z,p);C,p=readfield(z,p);D,p=readfield(z,p);i,p=get(z,p);n,p=get(z,p)
  g=cls(O,C,D,zag(i),n);assert p==len(z)and g.pack()==z;return g

@dataclass(frozen=True)
class Parser:
 grammar:Grammar
 suffix:bytes=b''
 mode:int=0 # 0 all completed valid nodes; 1 stack-top-level only
 def __post_init__(self):
  if self.mode not in(0,1):raise ValueError('scope')
 def pack(self):return b'NXO1'+field(self.grammar.pack())+field(self.suffix)+bytes([self.mode])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NXO1';w,p=readfield(z,4);s,p=readfield(z,p);assert p+1==len(z)
  P=cls(Grammar.read(w),s,z[p]);assert P.pack()==z;return P

@dataclass(frozen=True)
class Tree:
 op:bytes
 children:tuple # bytes opaque leaves or Tree

@dataclass(frozen=True)
class Layout:
 elements:tuple # bytes literal atom or integer child node ID
 gaps:tuple # count of literal separator before/between/after

@dataclass(frozen=True)
class Parsed:
 node:int
 layout:Layout
 tree:Tree

def layout(scan,n,D):
 z=scan.nodes[n];assert z.b>=0
 A=[];G=[0];p=z.left
 def atom(v):
  if v:A.append(bytes(v));G.append(0)
 def chunk(v):
  v=bytes(v)
  if not D:atom(v);return
  R=v.split(D)
  for i,x in enumerate(R):
   atom(x)
   if i+1<len(R):G[-1]+=1
 for c in z.children:
  y=scan.nodes[c];assert y.b>=0
  chunk(scan.w[p:y.a]);A.append(c);G.append(0);p=y.b
 chunk(scan.w[p:z.right])
 assert len(G)==len(A)+1
 return Layout(tuple(A),tuple(G))

def layouts(scan,D,deadline=float('inf')):
 A={}
 for n in scan.done:
  check(deadline);A[n]=layout(scan,n,D)
 return A

def interpret(scan,G,L=None,deadline=float('inf')):
 if L is None:L=layouts(scan,G.sep,deadline)
 P={}
 for n in scan.done:
  check(deadline);v=L[n];k=len(v.elements);i=G.operator if G.operator>=0 else k+G.operator
  if not 0<=i<k or k-1<G.min_operands or not isinstance(v.elements[i],bytes):continue
  C=[];ok=True
  for j,x in enumerate(v.elements):
   if j==i:continue
   if isinstance(x,bytes):C.append(x)
   elif x in P:C.append(P[x].tree)
   else:ok=False;break
  if ok:P[n]=Parsed(n,v,Tree(v.elements[i],tuple(C)))
 return P

def roots(scan,P):
 # Maximal VALID complete nodes, for reversible FIT codec only.
 # Runtime mode never tests future ancestors.
 covered=[False]*len(scan.nodes);R=[]
 for i,z in enumerate(scan.nodes):
  p=z.parent;covered[i]=p>=0 and (p in P or covered[p])
  if i in P and not covered[i]:R.append(i)
 return R

def events(raw,parser,deadline=float('inf'),meter=None):
 G=parser.grammar;S=Scanner(G.opener,G.closer,meter).feed(raw,deadline);P=interpret(S,G,deadline=deadline)
 out=[]
 for n in S.done:
  if n not in P or parser.mode and S.nodes[n].depth:continue
  b=S.nodes[n].b;t=b+len(parser.suffix)
  if t<=len(raw)and raw.startswith(parser.suffix,b,t):out.append((t,P[n].tree))
 return tuple(out)

class Live:
 """Actual causal deployment. Retains raw history/nodes/parsed tree DAG;
 no future token disambiguation. Can pin tree handles at launch."""
 def __init__(self,parser,meter=None):
  self.P=parser;G=parser.grammar;self.S=Scanner(G.opener,G.closer,meter);self.valid={};self.ends={}
 def observe(self,c):
  G=self.P.grammar;n=self.S.step(c);t=len(self.S.w)
  if n is not None:
   L=layout(self.S,n,G.sep);k=len(L.elements);i=G.operator if G.operator>=0 else k+G.operator
   if 0<=i<k and k-1>=G.min_operands and isinstance(L.elements[i],bytes):
    A=[];ok=True
    for j,x in enumerate(L.elements):
     if j==i:continue
     if isinstance(x,bytes):A.append(x)
     elif x in self.valid:A.append(self.valid[x])
     else:ok=False;break
    if ok:
     tree=Tree(L.elements[i],tuple(A));self.valid[n]=tree
     if not self.P.mode or not self.S.nodes[n].depth:self.ends[t]=tree
  b=t-len(self.P.suffix);z=self.ends.pop(b,None)
  if z is not None and bytes(self.S.w[b:t])==self.P.suffix:return ((t,z),)
  return ()

def shape_bytes(L):
 n=len(L.elements);B=bytearray((n+7)//8)
 for i,x in enumerate(L.elements):
  if not isinstance(x,bytes):B[i//8]|=1<<(i%8)
 return put(n)+bytes(B)+b''.join(put(g)for g in L.gaps)

def parse_shape(w):
 n,p=get(w,0);k=(n+7)//8;B=w[p:p+k];p+=k;G=[]
 for _ in range(n+1):g,p=get(w,p);G.append(g)
 assert p==len(w)and len(B)==k
 return n,tuple(bool(B[i//8]&(1<<(i%8)))for i in range(n)),tuple(G)

def payload(G,scans,parsed):
 H=[];O=[];L=[];M=bytearray();nroots=nnodes=coverage=0
 for S,P in zip(scans,parsed):
  R=roots(S,P);M+=put(len(R));p=0;nroots+=len(R)
  for n in R:
   z=S.nodes[n];assert p<=z.a;M+=field(bytes(S.w[p:z.a]));p=z.b;coverage+=z.b-z.a
   # Preorder iterative traversal, no recursion depth of raw expression.
   stack=[n]
   while stack:
    v=stack.pop();x=P[v].layout;k=len(x.elements);i=G.operator if G.operator>=0 else k+G.operator
    H.append(shape_bytes(x));nnodes+=1;O.append(x.elements[i]);L.extend(y for j,y in enumerate(x.elements)if j!=i and isinstance(y,bytes))
    stack.extend(y for y in reversed(x.elements)if not isinstance(y,bytes))
  M+=field(bytes(S.w[p:]))
 return bytes(M),H,O,L,dict(roots=nroots,nodes=nnodes,coverage=coverage)

def price(G,scans,parsed):
 M,H,O,L,R=payload(G,scans,parsed)
 return 4+len(field(G.pack()))+len(put(len(scans)))+len(M)+sum(stream_size(x,True)for x in (H,O,L)),R

def encode(G,scans,parsed):
 M,H,O,L,R=payload(G,scans,parsed)
 return b'NXC1'+field(G.pack())+put(len(scans))+M+rank_stream(H)+rank_stream(O)+rank_stream(L)

def decode(w):
 assert w[:4]==b'NXC1';z,p=readfield(w,4);G=Grammar.read(z);n,p=get(w,p);D=[]
 for _ in range(n):
  k,p=get(w,p);R=[]
  for j in range(k+1):x,p=readfield(w,p);R.append(x)
  D.append(R)
 H,p=decode_stream(w,p);O,p=decode_stream(w,p);L,p=decode_stream(w,p);assert p==len(w)
 H=iter(H);O=iter(O);L=iter(L)
 def new():
  n,B,C=parse_shape(next(H));i=G.operator if G.operator>=0 else n+G.operator
  assert 0<=i<n and not B[i]and n-1>=G.min_operands
  op=next(O);A=[None]*n
  for j,b in enumerate(B):
   if j==i:A[j]=op
   elif not b:A[j]=next(L)
  return [A,B,C,0]
 def tree():
  stack=[new()]
  while stack:
   A,B,C,i=stack[-1]
   while i<len(A)and A[i]is not None:i+=1
   stack[-1][3]=i
   if i<len(A):stack.append(new());continue
   raw=G.opener+b''.join(G.sep*C[j]+a for j,a in enumerate(A))+G.sep*C[-1]+G.closer
   stack.pop()
   if not stack:return raw
   A0,B0,C0,j=stack[-1];A0[j]=raw
  raise AssertionError
 out=[]
 for R in D:
  a=bytearray(R[0])
  for b in R[1:]:a+=tree()+b
  out.append(bytes(a))
 for x in (H,O,L):assert next(x,None)is None
 return out

def literal_price(D):return 4+len(put(len(D)))+sum(len(field(w))for w in D)

def literal_counts(w,cap,deadline,meter):
 C=Counter()
 for i in range(len(w)):
  check(deadline)
  for j in range(i+1,min(len(w),i+cap)+1):
   meter.add('probe_substrings');C[w[i:j]]+=1
 return C

def byte_pairs(docs,deadline):
 # Equal total count proposal; prefer exact per-document count profile
 # and actual nonnegative raw prefix balance. Not global optional-parser
 # exclusion, all other equal-total pairs still offered after clean ones.
 C=Counter();D=[]
 for w in docs:check(deadline);c=Counter(w);D.append(c);C.update(c)
 G=defaultdict(list);P=[]
 for x,n in C.items():G[n].append(x)
 for n,V in sorted(G.items(),reverse=True):
  for a,b in permutations(sorted(V),2):
   check(deadline);clean=all(c[a]==c[b]for c in D)
   if clean:
    delete=bytes(x for x in range(256)if x not in(a,b))
    for w in docs:
     q=0
     for x in w.translate(None,delete):
      q+=1 if x==a else -1
      if q<0:clean=False;break
     if not clean:break
   P.append((not clean,-n,a,b))
 for _,__,a,b in sorted(P):
  check(deadline);yield bytes([a]),bytes([b])

def literal_pairs(probe,cap,deadline,meter):
 # All repeated/equal greedy independent counts on a raw probe; actual
 # earliest-complete combined scan may differ for overlapping strings.
 C=literal_counts(probe,cap,deadline,meter);G=defaultdict(list)
 for x,n in C.items():
  k=probe.count(x)
  if k:G[k].append(x)
 for n,V in sorted(G.items(),reverse=True):
  V.sort(key=lambda x:(-len(x),x))
  for O,C in permutations(V,2):
   check(deadline)
   if len(O)+len(C)<=cap:yield O,C

def raw_gaps(S):
 for n in S.done:
  z=S.nodes[n];a=z.left
  for c in z.children:
   q=S.nodes[c];yield bytes(S.w[a:q.a]);a=q.b
  yield bytes(S.w[a:z.right])

@dataclass(frozen=True)
class GrammarOffer:
 grammar:Grammar
 price:int
 roots:int
 nodes:int
 coverage:int
 complete_events:int

def fit(docs,wire_budget,min_operands,deadline,on_offer=None,limits=None):
 """Anytime source-only reversible raw code proposal. No known operand
 syntax, operation token rank, or answer field. Complete only declared
 offered balance-probe/sep/selector menu if budget permits."""
 docs=tuple(map(bytes,docs));meter=Meter(limits);seen=set();offers=[];status='complete offered menu';start=perf_counter()
 mode='byte'
 try:
  def pairs():
   yield from byte_pairs(docs,deadline)
   for w in sorted(set(docs),key=lambda x:(len(x),x)):
    yield from literal_pairs(w,wire_budget,deadline,meter)
  for O,C in pairs():
   check(deadline)
   if (O,C)in seen:continue
   seen.add((O,C));meter.add('pairs')
   # Actual pair scanner, all full raw bytes, no supplied expression side.
   S=[Scanner(O,C,meter).feed(w,deadline)for w in docs]
   if not any(x.done for x in S):continue
   # Discover separator literals inside actual direct gaps. Use shortest
   # complete-node-bearing raw tape probes, iterate unvisited if time.
   gap_counts=Counter(g for x in S for g in raw_gaps(x))
   Dseen=set()
   # Shortest distinct direct gaps first avoids enumerating all
   # substrings of a huge continuous raw document before first offer.
   # Every observed gap substring remains a later proposal.
   for gap,n0 in sorted(gap_counts.items(),key=lambda z:(len(z[0]),-z[1],z[0])):
    check(deadline);V=literal_counts(gap,wire_budget-len(O)-len(C),deadline,meter);V[b'']+=0
    for D,n0 in sorted(V.items(),key=lambda z:(-len(z[0])*z[1],len(z[0]),z[0])):
     if D in Dseen:continue
     Dseen.add(D);check(deadline);meter.add('separators')
     A=[layouts(x,D,deadline)for x in S]
     R=Counter()
     for L in A:
      for v in L.values():
       n=len(v.elements)
       if n-1<min_operands:continue
       for i,z in enumerate(v.elements):
        if isinstance(z,bytes):R[i]+=1;R[i-n]+=1
     for operator,n0 in sorted(R.items(),key=lambda z:(-z[1],len(put(zig(z[0]))),zig(z[0]))):
      check(deadline);G=Grammar(O,C,D,operator,min_operands)
      if len(G.pack())>wire_budget:continue
      P=[interpret(x,G,L,deadline)for x,L in zip(S,A)]
      events0=sum(map(len,P))
      if not events0:continue
      meter.add('grammar_prices')
      z,r=price(G,S,P)
      q=GrammarOffer(G,z,r['roots'],r['nodes'],r['coverage'],events0);offers.append(q)
      if on_offer and on_offer(q):
       status='stopped by caller after actual source code';raise StopIteration
 except StopIteration:pass
 except (TimeRefused,Refused):status='unresolved deadline/resource'
 offers.sort(key=lambda q:(q.price,-q.coverage,-q.complete_events,q.grammar.pack()))
 return offers,dict(status=status,literal_bytes=literal_price(docs),completed=len(offers),seconds=perf_counter()-start,meter=dict(meter.count))

@dataclass(frozen=True)
class Opportunity:
 parser:Parser
 support:tuple # (doc,exclusive onset)
 scaffold:int # proposal rank, NOT raw likelihood

def suffix_offers(G,docs,wire_budget,deadline,exclude=None,on_offer=None,modes=(0,1),limits=None):
 """All observed literal prefixes immediately following every eligible
 completed expression, within actual parser wire cap. No output index or
 supplied suffix; exact causal support, actual code, raw oracle external."""
 docs=tuple(map(bytes,docs));meter=Meter(limits);status='complete offered suffix menu';start=perf_counter();A=[];offers=[]
 try:
  for w in docs:
   S=Scanner(G.opener,G.closer,meter).feed(w,deadline);P=interpret(S,G,deadline=deadline)
   A.append((S,P))
  for mode in modes:
   Q=defaultdict(list);base=len(Parser(G,b'',mode).pack());maxextra=max(0,wire_budget-base)
   if base>wire_budget:continue
   for di,(S,P) in enumerate(A):
    w=docs[di]
    for n in S.done:
     check(deadline)
     if n not in P or mode and S.nodes[n].depth:continue
     b=S.nodes[n].b
     for k in range(min(maxextra,len(w)-b)+1):
      s=w[b:b+k]
      if len(Parser(G,s,mode).pack())>wire_budget:break
      meter.add('suffix_support_records');Q[s].append((di,b+k))
   # Actual support all causal eligible expressions; grammar tree id
   # distinct end per close, hence same suffix maps unique doc,t.
   for s,E in sorted(Q.items(),key=lambda z:(-(len(z[1])*len(z[0])-len(field(z[0]))),-len(z[1]),z[0])):
    check(deadline);P=Parser(G,s,mode);U=tuple(sorted(set(E)));fee=len(P.pack())
    if exclude is not None and exclude(U,fee):continue
    q=Opportunity(P,U,len(U)*len(s)-len(field(s)));offers.append(q)
    if on_offer and on_offer(q):
     status='stopped by caller after actual parser';raise StopIteration
 except StopIteration:pass
 except (TimeRefused,Refused):status='unresolved deadline/resource'
 offers.sort(key=lambda q:(-q.scaffold,-len(q.support),len(q.parser.pack()),q.parser.pack()))
 return offers,dict(status=status,completed=len(offers),seconds=perf_counter()-start,meter=dict(meter.count))

