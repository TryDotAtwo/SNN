"""Exact minimum-cost observationally compatible counter-prediction.
No query target is read: the reference is the incumbent's own prediction.
"""
from nominal_slice import emit,inside,atomcode,bitcode,template_wire,execute
import heapq,time
def witness(instances,query,reference,encoding='gamma',deadline=None,state_cap=None):
 X=tuple((tuple(y),tuple(C))for y,C in instances);query=tuple(query);ref=tuple(reference)
 assert X;K=len(query);assert all(len(C)==K for y,C in X)
 code=bitcode if encoding=='gamma' else atomcode;goal=tuple(len(y)for y,C in X)
 # Quotient only on TRAIN + current INPUT query emission signatures, not extensional.
 # Endpoint saturation at maximum involved string length is exact for this finite event.
 A={};offered=0
 for c in range(K):
  M=max(len(query[c]),*(len(C[c])for y,C in X));endpoints=[(b,k)for b in range(2)for k in range(M+1)]
  for ab,ak in endpoints:
   for bb,bk in endpoints:
    for rev in (0,1):
     if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',offered=offered)
     a=(1,c,rev,ab,ak,bb,bk);offered+=1;E=[];valid=True
     for y,C in X:
      z=emit(a,C)
      if not inside(z,y):valid=False;break
      E.append(z)
     if not valid:continue
     Q=emit(a,query);e=(tuple(E),Q)
     if not any(E) and not Q:continue
     old=A.get(e)
     if old is None or (len(code(a)),code(a))<(len(code(old)),code(old)):A[e]=a
 start=((0,)*len(X),0);H=[(0,start)];D={start:0};P={start:()};blocked=False;expanded=0;compatible=False
 while H:
  d,s=heapq.heappop(H)
  if d!=D[s]:continue
  if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',offered=offered,states=len(D))
  p,j=s
  if p==goal:compatible=True
  # STOP produces counterprediction iff prefix mismatch or premature end.
  if p==goal and j!=len(ref):
   T=P[s];assert all(execute(T,C)==y for y,C in X)and execute(T,query)!=ref
   return dict(status='unresolved' if blocked else 'optimal_witness',template=T,prediction=execute(T,query),payload_units=d,wire_bytes=len(template_wire(T,encoding)),offered=offered,states=len(D),expanded=expanded)
  expanded+=1;ops=list(A.items())
  if all(i<len(y)for i,(y,C)in zip(p,X)):
   q=X[0][0][p[0]]
   if all(y[i]==q for i,(y,C)in zip(p,X)):ops.append(((((q,),)*len(X),(q,)),(0,q)))
  for (E,Q),a in ops:
   if any(y[i:i+len(z)]!=z for i,z,(y,C)in zip(p,E,X)):continue
   v=tuple(i+len(z)for i,z in zip(p,E))
   if j<0:w=-1
   else:w=j+len(Q)if ref[j:j+len(Q)]==Q else -1
   t=(v,w)
   if t==s:continue
   nd=d+len(code(a));path=P[s]+(a,)
   if t not in D and state_cap is not None and len(D)>=state_cap:blocked=True;continue
   if t not in D or (nd,tuple(map(code,path)))<(D[t],tuple(map(code,P[t]))):
    D[t]=nd;P[t]=path;heapq.heappush(H,(nd,t))
 return dict(status='unresolved' if blocked else 'all_compatible_agree' if compatible else 'no_compatible_program',offered=offered,states=len(D),expanded=expanded)

def selftest():
 from nominal_slice import shortest_slices
 X=[(((4,3,2,1,7,8,1),((1,2,3,4),(6,7,8,9)))),(((12,11,10,15,16,17,10),((10,11,12),(14,15,16,17,18))))]
 Q=((21,22,23,24,25),(30,31,32,33,34,35));results={}
 for e in ('bytes','gamma'):
  sol=shortest_slices(X,encoding=e);Y=execute(sol['template'],Q);q=witness(X,Q,Y,e)
  assert q['status']=='optimal_witness' and q['payload_units']>=sol['payload_units']
  results[e]=dict(incumbent_units=sol['payload_units'],incumbent_bytes=sol['bytes'],witness=q)
 # Training equal to query: every compatible template necessarily agrees.
 y,C=X[0];assert witness(X,C,y)['status']=='all_compatible_agree'
 # Atom with zero train progress can be observable on a longer query.
 X0=[((),((7,),))];Q0=((7,8),)
 q=witness(X0,Q0,());assert q['status']=='optimal_witness' and q['prediction']
 results['zero_train_progress']=q
 return results
if __name__=='__main__':print(selftest())
