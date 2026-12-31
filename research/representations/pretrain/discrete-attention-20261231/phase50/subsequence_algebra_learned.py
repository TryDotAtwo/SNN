"""One constructed downward-closed raw fit; noncommutative signed interaction."""
from signed_relational_mobius import fit,counts
from subsequence_algebra import anchored_polynomial,polynomial_counts,as_exponents
from signed_kernel_positivity import square,mul
from itertools import product
import json,time
def target(x):
 Y=[];a=b=ab=ba=0
 for i,t in enumerate(x):
  if t=='a':ba+=b;a+=1
  elif t=='b':ab+=a;b+=1
  else:
   for _ in range((ab-ba)**2):
    if Y:Y.append(';')
    Y.extend(('fact','p'+str(i)))
 return tuple(Y)
P=[(x,target(x))for n in range(6)for x in product(('a','b','v'),repeat=n)]
t=time.perf_counter();M,r=fit(P,30)
assert M is not None
d,g,K,o=M;H=anchored_polynomial(K)
assert len(H)==1
V,Q=as_exponents(next(iter(H.values())));S=square(Q);assert S is not None and mul(S,S)==Q
compile_seconds=time.perf_counter()-t
x=tuple('aabvabbv'*8)
t=time.perf_counter();A=counts(K,x,g);t0=time.perf_counter()-t
t=time.perf_counter();B,z=polynomial_counts(H,x,g);t1=time.perf_counter()-t
assert A==B and all(c>=0 for c in B.values())
# Check actual known generator formula count without materializing output.
C={};a=b=ab=ba=0
for i,w in enumerate(x):
 if w=='a':ba+=b;a+=1
 elif w=='b':ab+=a;b+=1
 elif ab!=ba:C['fact','p'+str(i)]=(ab-ba)**2
assert A==C
print(json.dumps(dict(train_rows=len(P),wire=r['wire'],fit_compile_seconds=compile_seconds,kernel_terms=sum(map(len,K.values())),lyndon_terms=len(Q),square_terms=len(S),input=len(x),raw_facts=sum(A.values()),direct_count_seconds=t0,compiled_count_seconds=t1,variables=[(i,''.join(w))for i,w in V],**z)))
