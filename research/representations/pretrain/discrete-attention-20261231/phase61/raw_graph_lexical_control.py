"""Actual direct raw lexical controls on same paired input labels, no schema.
Raw byte single/pair count or presence bag, separate query-only exact lookup;
full answer alphabet and feature strings priced."""
from raw_graph_controls import RawBag,RawLookup
from raw_graph_role_fit import offwire,offprob,rawlaw,score
from raw_lexical_odds import put,get,read_frames
from raw_record_schema import field,readfield
from pathlib import Path
from collections import Counter
from time import perf_counter
import json,hashlib,sys,resource
def feats(s,q,mode):
 C=Counter()
 for i,w in enumerate((s,q)):
  for a in w:C[bytes([i,1,a])]+=1
  for j in range(len(w)-1):C[bytes([i,2])+w[j:j+2]]+=1
 if mode==1:return Counter({k:1 for k in C})
 return C
def key(s,q):return field(s)+field(q)
class Lex:
 def __init__(self,z):
  assert z[:4]==b'RLC1';self.mode=z[4];h,p=readfield(z,5);assert p==len(z)
  self.M=RawBag.read(h)if self.mode in (0,1)else RawLookup.read(h);self.Y=self.M.Y;self.N=sum(self.M.P);self.idx={y:j for j,y in enumerate(self.Y)}
 def law(self,s,q):
  if self.mode<2:return self.M.predict(feats(s,q,self.mode))
  return self.M.predict(q if self.mode==2 else key(s,q))
 def prob(self,p,y):return rawlaw(p[self.idx[y]]if y in self.idx else 0,y,self.N)
 def known(self,p):return max(self.Y,key=lambda y:self.prob(p,y))
def main(inp,ans,out,seconds):
 t=perf_counter();end=t+float(seconds);assert hashlib.sha256(Path(inp).read_bytes()).hexdigest()=='e3165fab61cb349f0d5371d557a8282dc12f959b27e208a34c17eb01179bcf61' and hashlib.sha256(Path(ans).read_bytes()).hexdigest()=='0d544db620e36cb5783c6c320ae5347b9265e56f474accea160c59d172392281'
 I,Y=read_frames(inp,ans);A=tuple(sorted(set(Y)));P=[Y.count(y)for y in A];idx={y:j for j,y in enumerate(A)};N=len(Y);O,C=offwire(Y);l,u=score([offprob(C,y,N)for y in Y]);off=(l+8*len(O),u+8*len(O));R=[];best=None
 for mode in range(4):
  if perf_counter()>=end:break
  if mode<2:
   B=[Counter()for _ in A]
   for r,y in zip(I,Y):B[idx[y]].update(feats(r['source'],r['query'],mode))
   M=RawBag(A,P,B)
  else:
   L={}
   for r,y in zip(I,Y):k=r['query']if mode==2 else key(r['source'],r['query']);L.setdefault(k,[0]*len(A))[idx[y]]+=1
   M=RawLookup(A,P,L)
  z=b'RLC1'+bytes([mode])+field(M.wire());F=Lex(z)
  # Safe physical lower: if code alone exceeds best current paid NLL,
  # no raw probability law can overcome it. Keep actual control result
  # explicitly excluded, no claim NLL or quality.
  if 8*len(z)>off[1]:
   R.append(dict(mode=mode,bytes=len(z),excluded_by_code=True));continue
  V=[];cache={}
  for r,y in zip(I,Y):
   if perf_counter()>=end:break
   k=tuple(sorted(feats(r['source'],r['query'],mode).items()))if mode<2 else(r['query']if mode==2 else key(r['source'],r['query']))
   if k not in cache:cache[k]=F.law(r['source'],r['query'])
   V.append(F.prob(cache[k],y))
  if len(V)!=N:R.append(dict(mode=mode,bytes=len(z),unresolved=True));break
  a,b=score(V);g=(a+8*len(z),b+8*len(z));R.append(dict(mode=mode,bytes=len(z),NLL=list(map(float,(a,b))),paid=list(map(float,g))))
  if best is None or g[1]<best[0][0]:best=(g,z,mode)
 if best:Path(out+'.bin').write_bytes(best[1])
 Z=dict(scope='same retained raw paired TRAIN only; no schema/TEST',modes=R,OFF_paid=list(map(float,off)),best_mode=best[2]if best else None,best_paid=list(map(float,best[0]))if best else None,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(Z,indent=2));print(json.dumps(Z))
if __name__=='__main__':main(*sys.argv[1:])
