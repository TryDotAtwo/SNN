"""General exact causal streaming reference for APR1. No expansion across length alternatives.
Pending all-prefix trajectory stores suffix with one common per-length mass.
The exact model is decoded, no teacher target length or look-ahead."""
from collections import defaultdict
from phase118_prefix_provider import *
class PrefixOnline:
 def __init__(self,cp):
  inc,pn,pd=prefix_read(cp);writer,dn,dd=direct_read(inc);base,wd,programs=provider_read(writer);self.k,wn=next(iter(programs.items()));self.B=ExactFrozen(base);self.dictionary=set(self.B.contexts);self.keys=self.dictionary if self.k else {c[:i] for c in self.dictionary for i in range(len(c)+1)};self.beta=F(wn,wd);self.lam=F(dn,dd);self.theta=F(pn,pd);self.reset()
 def reset(self):self.h=b'';self.last={};self.A=F(1);self.old={};self.spans={};self.ready=None
 def key(self):return next(self.h[-d:] if d else b'' for d in range(min(len(self.h),self.B.D),-1,-1) if (self.h[-d:] if d else b'') in self.keys)
 def word_prob(self,w):
  h=self.h;v=F(1)
  for c in w:v*=self.B.probability(self.B.leaf(h),c);h+=bytes([c])
  return v
 def query(self):
  if self.ready is not None:return self.ready
  key=self.key();j=self.last.get(key);span=self.h[j:] if j is not None else b'';w=max((v for v in self.dictionary if v and span.startswith(v)),key=len,default=b'')
  h=self.beta*self.word_prob(w)+self.lam if w else F(0);den=1+h+(self.theta if span else 0);lit=self.A/den
  old=defaultdict(F,self.old);spans=defaultdict(F,self.spans)
  if w:old[w]+=lit*h
  if span:spans[span]+=lit*self.theta/len(span)
  corr=defaultdict(F)
  for s,m in old.items():corr[s[0]]+=m
  for s,m in spans.items():corr[s[0]]+=len(s)*m
  total=lit+sum(corr.values(),F(0));assert total==self.A+sum(self.old.values(),F(0))+sum(len(s)*m for s,m in self.spans.items())==1
  self.ready=(key,lit,old,spans,corr);return self.ready
 def probability(self,c):
  _,lit,old,spans,corr=self.query();return lit*self.B.probability(self.B.leaf(self.h),c)+corr[c]
 def greedy(self):return max(range(256),key=lambda c:(self.probability(c),-c))
 def observe(self,c):
  key,lit,old,spans,corr=self.query();p=self.probability(c);a=lit*self.B.probability(self.B.leaf(self.h),c);newold=defaultdict(F);newspans=defaultdict(F)
  for s,m in old.items():
   if s[0]!=c:continue
   if len(s)==1:a+=m
   else:newold[s[1:]]+=m
  for s,m in spans.items():
   if s[0]!=c:continue
   a+=m
   if len(s)>1:newspans[s[1:]]+=m
  assert a+sum(newold.values(),F(0))+sum(len(s)*m for s,m in newspans.items())==p
  self.A=a/p;self.old={s:m/p for s,m in newold.items()};self.spans={s:m/p for s,m in newspans.items()};self.last[key]=len(self.h);self.h+=bytes([c]);self.ready=None
  return p
def check():
 from phase88_frozen_context import wire as fw
 from phase89_smoothing import cpwire
 from itertools import product
 base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));inc=direct_wire(provider_wire(base,3,{0:2}),1,5);cp=prefix_wire(inc,2,7);M=PrefixOnline(cp);n=0
 # One input-independent complete short panel; probability law at each history
 # checked on all 256 symbols. Teacher forcing verifies exact offline marginal.
 for raw in (b'',b'ababababa',b'baabaaabab',b'aaaaaaaaaa',b'abaabbabaa'):
  M.reset();p=F(1);pb=F(1)
  for c in raw:
   probs=[M.probability(x)for x in range(256)];assert sum(probs)==1
   pb*=M.B.probability(M.B.leaf(M.h),c);p*=M.observe(c);n+=1
  assert p/pb==exact(inc,2,7,raw,(0,len(raw)))
 M.reset()
 out=[]
 for _ in range(10):c=M.greedy();M.observe(c);out.append(c)
 print('Exact streaming prefix law controls',n,'free generation bytes',len(out))
if __name__=='__main__':check()
