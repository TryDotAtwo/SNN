"""Compare all 256 extension masses AND termination against independent explicit full string distribution."""
import itertools,collections
from fractions import Fraction as F
from mention_index import Mentions
from mention_vector import next_masses,QuerySAM
from mention_test import exact
def check():
 f=0
 for n in range(1,5):
  for x0 in itertools.product(b'01',repeat=n):
   x=bytes(x0);M=QuerySAM(x)
   for k in range(1,5):
    for u in itertools.product(b'012',repeat=k):
     w=bytes(u)
     assert M.possible(w,0,k)==(w in x or any(w.startswith(x[j:]) for j in range(n)));f+=1
 raw=bytearray();I=Mentions(raw,12,255)
 for c in b'01!1,11/1.0-2,1':raw.append(c);I.observe(c)
 cut=I.cut();H=[I.literal(span) for span in I.stream(cut)][::-1];shapes=[((),F(1,5)),((b'1',),F(1,5)),((b'',b'+'),F(3,5))];k=(183,155,60);full=collections.defaultdict(F)
 for shape,sw in shapes:
  a,b=exact(H,shape,b'=',k)
  for y,v in a.items():full[y]+=sw*v
 prefixes={b'9',b'.',b'',b'miss',b'1.01.0'}
 prefixes.update(y[:j] for y in full for j in range(len(y)+1));tests=cells=0
 for x in prefixes:
  need=[F(0) for _ in range(256)]
  for y,v in full.items():
   if y.startswith(x) and len(y)>len(x):need[y[len(x)]]+=v
  for budget in (0,6,100):
   total,stop,vec,L=next_masses(I,cut,x,shapes,b'=',*k,buffer_bytes=budget)
   assert stop==full.get(x,0) and vec==need and total==sum(need)+stop and L['packed_bytes']<=budget
   tests+=1;cells+=len(vec)
 return dict(suffix_filter_cases=f,complete_next_vectors=tests,individual_extension_cells=cells,terminal_masses=tests,immutable_source_mentions=len(H))
if __name__=='__main__':print(check())
