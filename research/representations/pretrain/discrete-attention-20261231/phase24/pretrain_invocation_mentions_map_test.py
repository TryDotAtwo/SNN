from fractions import Fraction as F
import itertools,random
from mention_index import Mentions
from mention_vector import next_masses
from mention_map import map_strings,Budget
def table(p):
 def f(x):
  v=[F(0)]*256;e=p.get(x,F(0))
  for s,z in p.items():
   if s.startswith(x) and len(s)>len(x):v[s[len(x)]]+=z
  return (sum(v)+e,e,v)
 return f
def check():
 rng=random.Random(11);n=0;unknown=0
 for case in range(45):
  words=sorted(set(bytes(rng.randrange(4) for _ in range(rng.randrange(5))) for j in range(25)))
  raw=[rng.randrange(1,8) for _ in words];den=sum(raw);p={w:F(v,den) for w,v in zip(words,raw)};j=min(p,key=lambda k:(-p[k],k));vec=table(p)
  for b in (Budget(),Budget(calls=0),Budget(calls=7),Budget(queue=2),Budget(payload=5),Budget(calls=64,queue=8,payload=22)):
   a=map_strings(vec,words[-1],b);assert a['lower']<=p[j]<=a['upper']
   if a['certified']:assert a['string']==j and a['lower']==p[j]==a['upper']
   else:unknown+=1
   n+=1
 # Strict unique path-vs-output reversal within *the exact IVK1 directional pointer family*.
 # History oldest 4,4, newest7; reset prior q=192/256, one word followed by learned terminator.
 d=bytearray();I=Mentions(d,12,255)
 for c in b'4 4 7 ':d.append(c);I.observe(c)
 cut=I.cut();v=lambda x:next_masses(I,cut,x,[((),F(1))],b'=',192,0,0,12)
 a=map_strings(v,b'7=');assert a['certified'] and a['string']==b'4=' and a['lower']==F(21,37) and v(b'7=')[1]==F(16,37)
 # Greedy bytes need not return the most likely complete spelling.
 p={b'a1':F(30,100),b'a2':F(25,100),b'b':F(45,100)};a=map_strings(table(p));assert a['string']==b'b' and a['certified']
 return dict(finite_oracle_and_resource_cases=n,appropriately_unresolved=unknown,viterbi_unique_spell='7=',viterbi_raw_mass='16/37',
            marginal_mode='4=',marginal_raw_mass='21/37',greedy_bytes='a1',global_example='b')
if __name__=='__main__':print(check())
