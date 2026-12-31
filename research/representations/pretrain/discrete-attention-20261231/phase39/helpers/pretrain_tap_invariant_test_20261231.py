from tap_invariant import *
from itertools import product
from math import factorial
import random,json

def main():
 r=random.Random(20261231);check=Counter()
 # Exhaustive labels/count/rank bijection for complete finite partitions.
 for n in range(8):
  seen=defaultdict(set)
  for lab in product(range(4),repeat=n):
   cnt=tuple(lab.count(i)for i in (1,2,3));p=partition_digits(lab,cnt)
   b,m=mixed_encode(p);assert m==factorial(n)//(factorial(lab.count(0))*factorial(cnt[0])*factorial(cnt[1])*factorial(cnt[2]))
   a,z=mixed_decode(Reader(b),radices(n,cnt));assert z==m and tuple(partition_unrank(n,cnt,a))==lab
   assert b not in seen[cnt];seen[cnt].add(b);check["partition"]+=1
  for c,s in seen.items():assert len(s)==factorial(n)//(factorial(n-sum(c))*factorial(c[0])*factorial(c[1])*factorial(c[2]))
  check["conditional_counts"]+=len(seen)
 for _ in range(120):
  n=r.randrange(1,24);m=r.randrange(1,n+1)
  g=np.asarray([[r.randrange(n)for _ in range(256)]for _ in range(n)],dtype=np.uint16)
  # All normal states reachable; pinned natural labeled chain guarantees.
  for i in range(n-1):g[i,0]=i+1
  o=np.asarray([r.randrange(m)for _ in range(n)],dtype=np.uint32)
  z=np.asarray([[k+1]*255 for k in range(m+1)],dtype=np.uint8)
  a=Machine(g,o,0,z)
  words=[b"a",b"abc", "é".encode()]
  rules={q:(r.randrange(1,256),r.choice(words))for q in range(n+1)if r.randrange(3)}
  inner=b"UAP1synthetic";x=encode(inner,rules,a)
  for w,h in x:
   assert decode(w,inner,a)==rules;check["codec"]+=1
   if h["mode"]==1 and h["extra_profiles"]:check["mixed_profiles"]+=1
  perm=list(range(n));r.shuffle(perm);perm=np.asarray(perm,dtype=np.int64)
  p=np.empty_like(g);p[perm]=perm[g];oo=np.empty_like(o);oo[perm]=o
  b=Machine(p,oo,int(perm[0]),z)
  rr={(int(perm[q])if q<n else q):v for q,v in rules.items()}
  xx=encode(inner,rr,b);assert [w for w,h in xx]==[w for w,h in x]
  for w,h in xx:assert decode(w,inner,b)==rr
  check["renumber"]+=1
  check["BOS_active"]+=n in rules
 print(json.dumps(dict(check),sort_keys=True))
if __name__=="__main__":main()
