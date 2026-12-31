
import itertools
docs=[b'abc',b'aaaa',b'bcab',b'']
R,S,n=ranges(docs,time.monotonic()+10,10**7)
z={}
for mask,rr in R.items():
 for a,b,e in rr:
  for t in range(a,b+1):z[b'' if not t else bytes(S[e-t+1:e+1])]=mask
expect=defaultdict(int)
for i,d in enumerate(docs):
 for a in range(len(d)+1):
  for b in range(a,len(d)+1):expect[d[a:b]]|=1<<i
assert z==expect,(z,expect)
P=Params(Tok(),0,(1,1),0,0,cues={(0,b'b'):1,(1,b'b'):1},sigma=F(1,2));d=ActiveDoc(b'aabcbabc',b'aabc')
q=d.prepare(P);l,g=specific(d,P,b'b');assert q.direct()-q.same<=l and q.global_hit()-q.same<=g and q.multi()['hit']-q.same<=l
atoms=[b'a',b'b'];assert min(model_min(atoms,'multi',bytes(k)) for k in range(5))==model_min(atoms,'multi')
print('source controls PASS', model_min(atoms,'multi'),len(z))

