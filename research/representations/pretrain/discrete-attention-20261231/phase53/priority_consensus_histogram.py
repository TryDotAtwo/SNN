"""Alternative exact macro consensus by one-hot path histogram in integer arithmetic.
No explicit path enumeration or hash collisions. Counts are packed into fields
large enough for the total number of live paths, derived from the DAG itself.
"""
from priority_consensus_dag import closure,emit
from collections import Counter

def histogram_consensus(n,E,s,t,T,h,max_packed_bytes=None):
 A=closure(n,E,s,t)
 if A is None:return 'empty',None,dict()
 F,R,p=A;Y=emit(T,p);L=len(Y)
 layer=[None]*n;layer[s]=0
 ways=[0]*n;ways[s]=1
 count=Counter(v for k,v in T if k)
 literal=sum(not k for k,v in T)
 lo=[None]*n;hi=[None]*n;lo[s]=hi[s]=0
 for i in range(s,t+1):
  if layer[i] is None:continue
  for e in F[i]:
   k=layer[i]+int(e.hole is not None)
   if e.hole is not None and e.hole!=layer[i]:raise ValueError('hole')
   if layer[e.v] not in (None,k):raise ValueError('layer')
   layer[e.v]=k;ways[e.v]+=ways[i]
   w=0 if e.hole is None else count[e.hole]*len(e.word)
   z=lo[i]+w;q=hi[i]+w
   lo[e.v]=z if lo[e.v] is None else min(lo[e.v],z)
   hi[e.v]=q if hi[e.v] is None else max(hi[e.v],q)
 if layer[t]!=h or any(k not in (0,1) or k and not 0<=v<h for k,v in T):raise ValueError('contract')
 if lo[t]+literal!=L or hi[t]+literal!=L:return 'ambiguous',None,dict(reason='length')
 if not L:return 'singleton',Y,dict(paths=ways[t],field_bits=0)
 S=set(v for k,v in T if not k)
 for row in F:
  for e in row:
   if e.hole is not None and count[e.hole]:S.update(e.word)
 I={v:i for i,v in enumerate(sorted(S,key=repr))}
 d=ways[t].bit_length();stride=d*len(I)
 # This bound is on packed payload of all simultaneous integers; object
 # overhead/multiplication scratch must be reserved separately by caller.
 payload=(2*n+5)*((L*stride+d+7)//8)
 if max_packed_bytes is not None and payload>max_packed_bytes:
  return 'unresolved',None,dict(reason='payload bound',payload_bound=payload)
 def code(x):return sum(1<<(i*stride+I[v]*d)for i,v in enumerate(x))
 C=Counter();lit=0;H=0;edge_terms=0
 def weight(e):return 0 if e.hole is None else C[e.hole]*len(e.word)*stride
 def polynomials():
  f=[0]*n;b=[0]*n;f[s]=b[t]=1
  for i in range(s,t+1):
   for e in F[i]:f[e.v]+=f[i]<<weight(e)
  for i in range(t,s-1,-1):
   for e in R[i]:b[e.u]+=b[i]<<weight(e)
  return f,b
 for k,v in T:
  a,b=polynomials()
  if not k:
   H+=a[t]<<(lit*stride+I[v]*d);lit+=1
  else:
   for i in range(s,t+1):
    for e in F[i]:
     if e.hole==v and e.word:
      H+=(a[i]*b[e.v]*code(e.word))<<(lit*stride+weight(e));edge_terms+=1
   C[v]+=1
 q=H==ways[t]*code(Y)
 return ('singleton',Y,dict(paths=ways[t],field_bits=d,edge_terms=edge_terms,payload_bound=payload))if q else ('ambiguous',None,dict(reason='histogram',paths=ways[t],field_bits=d))
