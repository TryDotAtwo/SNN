"""All substring end-position classes, exact paired-document occurrence
support. Source-only, no tokenization/supplied linguistic labels.
"""
from phase75_sync_grammar_fit import pairs,h
from pathlib import Path
from collections import defaultdict,Counter
from time import perf_counter
import json,resource
class DocSAM:
 def __init__(self,words):
  self.t=[{}];self.link=[-1];self.length=[0];self.first=[-1];self.bits=[0];self.raw=bytearray();self.run=[];last=0;r=0
  for i,w in enumerate(words):
   for c in w+b'\n':
    p=len(self.raw);self.raw.append(c);r=0 if c==10 else r+1;self.run.append(r);b=0 if c==10 else 1<<i
    v=len(self.t);self.t.append({});self.link.append(0);self.length.append(self.length[last]+1);self.first.append(p);self.bits.append(b);q=last
    while q>=0 and c not in self.t[q]:self.t[q][c]=v;q=self.link[q]
    if q>=0:
     u=self.t[q][c]
     if self.length[q]+1==self.length[u]:self.link[v]=u
     else:
      z=len(self.t);self.t.append(dict(self.t[u]));self.link.append(self.link[u]);self.length.append(self.length[q]+1);self.first.append(self.first[u]);self.bits.append(0)
      while q>=0 and self.t[q].get(c)==u:self.t[q][c]=z;q=self.link[q]
      self.link[u]=self.link[v]=z
    last=v
  for j in sorted(range(1,len(self.t)),key=self.length.__getitem__,reverse=True):self.bits[self.link[j]]|=self.bits[j]
 def groups(self):
  G=defaultdict(list);C=Counter()
  for j in range(1,len(self.t)):
   lo=self.length[self.link[j]]+1;p=self.first[j];hi=min(self.length[j],self.run[p]);bits=self.bits[j]
   if hi<lo:continue
   C['valid_classes']+=1;C['valid_substrings']+=hi-lo+1
   if bits.bit_count()<2:continue
   C['shared_classes']+=1;C['shared_substrings']+=hi-lo+1
   # Extremal length representatives are an offered finite code/structure
   # menu. Different starts/future laws remain distinct.
   for n in sorted({lo,hi}):G[bits].append(bytes(self.raw[p-n+1:p+1]))
  return G,dict(C,states=len(self.t),transitions=sum(map(len,self.t)),groups=len(G),representatives=sum(map(len,G.values())))
def main():
 t=perf_counter();raw=Path('phase76_geo_fit.raw').read_bytes();D,n=pairs(raw);K=tuple(sorted(D));A,a=DocSAM(K).groups();B,b=DocSAM(tuple(D[x]for x in K)).groups();C=set(A)&set(B);u=dict(scope='all source substring classes and observed doc support; shortest/longest reps only, no latent mapping selected',input=a,output=b,shared_groups=len(C),offered_cross_pairs=sum(len(A[x])*len(B[x])for x in C),max_input_reps=max(map(len,A.values())),max_output_reps=max(map(len,B.values())),seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase76_geo_doc_support.json').write_text(json.dumps(u,indent=2));print(u)
if __name__=='__main__':main()
