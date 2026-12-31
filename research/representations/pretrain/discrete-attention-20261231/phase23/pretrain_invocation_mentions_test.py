"""No real TRAIN/DEV/TEST reads: independent regex, direct dense transition enumeration, immutable old cuts."""
import re,itertools,random,types,collections
from fractions import Fraction as F
from mention_index import Mentions
from mention_pointer import typed,prefix,PostingPlan,backward_symbols,context,demand_context,atom
def exact(H,shape,bound,k):
 n=len(H);q,g,h=k;s=F(q,256);r=[s**i for i in range(n)];Z=sum(r);r=[v/Z for v in r]
 u=F(g,256);v=(1-u)*F(h,256);z=1-u-v;T=[]
 for j in range(n):
  row=[z*a for a in r]
  for prob,idx in ((u,j-1),(v,j+1)):
   if 0<=idx<n:row[idx]+=prob
   else:row=[a+prob*b for a,b in zip(row,r)]
  T.append(row)
 law=collections.defaultdict(F);words=collections.defaultdict(F);D=tuple(shape)+(bound,)
 for ix in itertools.product(range(n),repeat=len(D)):
  p=r[ix[0]]
  for a,b in zip(ix,ix[1:]):p*=T[a][b]
  a=tuple(H[j] for j in ix);words[a]+=p;law[b''.join(k+l for k,l in zip(a,D))]+=p
 return law,words
def check():
 L=re.compile(rb'[0-9]+(?:\.[0-9]+)?');checks=old=writes=0;cp=360
 for l in range(6):
  for seq in itertools.product(b'1. ',repeat=l):
   raw=bytearray();I=Mentions(raw,6,255);cuts=[]
   for c in seq:
    raw.append(c);I.observe(c);cuts.append((I.cut(),[m.span() for m in L.finditer(raw)]))
   for s,Y in cuts:
    for i,span in enumerate(Y):
     pre=I.seek_bytes;assert I.select(s,i)==span and I.select(s,len(Y)-1-i,True)==span and I.seek_bytes-pre<=2*I.g
     checks+=1
    assert list(I.stream(s))==Y
    if s.t<len(raw):old+=1
   writes+=len(raw)
 # Live regex alias including final provisional value, duplicate spells, leading zeros and decimal variants.
 raw=bytearray();I=Mentions(raw,15,1000)
 for c in b'$1.0,01;11/1 + 1 =':raw.append(c);I.observe(c)
 s=I.cut();H=[m.group() for m in L.finditer(raw)][::-1];cases=tc=0
 for k in ((1,0,0),(256,255,255),(190,180,150)):
  shapes=[(),(b'1',),(b'',b',')];weights=(F(1,6),F(2,6),F(3,6));mix=collections.defaultdict(F)
  for shape,wt in zip(shapes,weights):
   law,wd=exact(H,shape,b'=',k)
   for v,m in law.items():mix[v]+=wt*m
   for words,m in wd.items():
    a=typed(I,s,words,*k);P=PostingPlan(I,s,words,3);b=typed(I,s,words,*k,P)
    assert a==b==m;tc+=1
  assert sum(mix.values())==1
  P={b'',b'$',b'000','no'.encode(),b'1.2.3'}
  P.update(v[:j] for v in mix for j in range(len(v)+1))
  for x in P:
   assert prefix(I,s,x,list(zip(shapes,weights)),b'=',*k)==sum(v for a,v in mix.items() if a.startswith(x));cases+=1
 # Root shape2 lazy abstraction including literal-equal recency. Full independent regular expression.
 for mode in (0,1,2):
  a=[];last=0;occ={};i=0
  for m in L.finditer(raw):
   v=m.group();a.extend(raw[last:m.start()]);a.append(256+(i-occ[v] if mode==2 and v in occ else 0));last=m.end();occ[v]=i;i+=1
  a.extend(raw[last:]);exp=list(raw) if mode==0 else a
  assert tuple(backward_symbols(I,s,mode))==tuple(reversed(exp))
  edge=tuple(reversed(exp))[:3]
  assert context(({}, {edge[0]:(edge,({'a':1},{}))}),I,s,mode)=={'a':1}
  for k0 in range(len(exp)):
   e=tuple(reversed(exp))[:k0+1];k0=e[0];T=({}, {k0:(e,({'x':1},{}))});assert demand_context(T,I,s,mode)==context(T,I,s,mode)
   for noise in range(256,263):
    f=e[:-1]+(noise,);T=({}, {f[0]:(f,({'x':1},{}))});assert demand_context(T,I,s,mode)==context(T,I,s,mode)
 # Actual checksum-free call contract on synthesized CP-like objects, both deterministic orientations, cyclic wrap.
 for mode in (4,5):
  g=(b'+',)*7;M=types.SimpleNamespace(trigger=b'=',literal=False,shapes=[g],mode=mode,k=(200,20,4),tree=({},{}),bound=b'!')
  a=(H*((len(g)+len(H))//len(H)))[:len(g)+1];a=a[::-1] if mode==4 else a
  expected=b''.join(v+x for v,x in zip(a,g+(M.bound,)))
  for j in range(len(expected)+1):assert atom(M,I,s)(expected[:j])==1
 return dict(regex_selects=checks,old_cut_checks=old,stream_byte_observations=writes,index_bytes=len(I.buf),prefix_mass_checks=cases,typed_alias_marginal_checks=tc,newest_H=len(H))
if __name__=='__main__':print(check())
