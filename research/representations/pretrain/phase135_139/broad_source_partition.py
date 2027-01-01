"""Source-induced binary emission code candidate from spectral predictive
structure, not a claim of old-law gain or global subset optimality.
All actual nontrivial normalized adjacency eigenmodes propose ordered
cuts. Compare empirical binary transition likelihood vs iid and actual
literal bitset representation price; exact directed chosen score.
"""
from time import perf_counter
from fractions import Fraction as F
from collections import Counter
from predictive_state_operations import Work,Refused,ticks
from causal_native_package import u
from role_operator_library import mask_wire

def exact_mi(C,bits):
 n=sum(C);A=(C[0]+C[1],C[2]+C[3]);B=(C[0]+C[2],C[1]+C[3]);l=h=0
 if not n:return 0,0
 for z,i,j in ((C[0],0,0),(C[1],0,1),(C[2],1,0),(C[3],1,1)):
  if z:
   a,b=ticks(F(z*n,A[i]*B[j]),bits);l+=z*a;h+=z*b
 return l,h

def learn(raw,O,W,bits,physical):
 import numpy as np
 N=len(raw);t=perf_counter();physical.admit(8*3*N)
 Y=np.frombuffer(raw,dtype=np.uint8);Z=Y[:-1].astype(np.uint16)*256+Y[1:];Z=Z.astype(np.int32)
 ends={b-1 for a,b in zip(O,O[1:])if a<b and b<N}
 if ends:Z[np.fromiter(ends,dtype=np.intp,count=len(ends))]=65536
 C=np.bincount(Z,minlength=65537)[:65536].reshape(256,256).astype(np.int64);del Z
 n=int(C.sum());expected=N-sum(a<b for a,b in zip(O,O[1:]))
 if n!=expected:raise ValueError('actual complete causal transition count')
 D=(C+C.T).sum(axis=1);A=np.flatnonzero(D);K=len(A)
 if K<2:raise Refused('actual observed alphabet has no nontrivial predictive partition')
 B=C[np.ix_(A,A)];d=D[A].astype(np.float64);S=(B+B.T)/np.sqrt(d[:,None]*d[None,:])
 # Remove trivial stationary eigendirection exactly at the algebraic
 # level; orthogonal projection and symmetric eigensolver numerical
 # proposal only, chosen empirical contingency exact.
 v=np.sqrt(d);v/=np.linalg.norm(v);P=np.eye(K)-np.outer(v,v);H=P@S@P
 vals,V=np.linalg.eigh((H+H.T)/2)
 # All nontrivial proposal orderings; no model-specific top-k parameter.
 seen=set();best=None;ranked=0;scale=1<<bits
 row=B.sum(axis=1);col=B.sum(axis=0);full=(1<<256)-1
 def canonical(mask):
  # Complement only changes sign labels, same binary MI. Missing
  # source symbols are assigned by this chosen actual literal code;
  # future transfer remains unresolved.
  a=mask_wire(mask);b=mask_wire(mask^full)
  return (mask,a)if (len(a),a)<=(len(b),b)else(mask^full,b)
 def score(C0):
  c=np.array(C0,dtype=np.float64).reshape(2,2);aa=c.sum(axis=1);bb=c.sum(axis=0);q=aa[:,None]*bb[None,:]/n
  nz=c>0;return float(np.sum(c[nz]*np.log2(c[nz]/q[nz])))
 for j in np.argsort(-np.abs(vals),kind='stable'):
  # Near-zero modes can still supply a candidate; all are offered,
  # no arbitrary eigenvalue tolerance or exclusion.
  q=V[:,j]/np.sqrt(d);order=np.argsort(q,kind='stable');m=0;A0=B0=I0=0;chosen=[]
  for k,i0 in enumerate(order[:-1]):
   i=int(i0);inc=int(B[i,i])+sum(int(B[i,x])+int(B[x,i])for x in chosen)
   I0+=inc;A0+=int(row[i]);B0+=int(col[i]);chosen.append(i);m|=1<<int(A[i])
   if q[order[k]]==q[order[k+1]]:continue
   mask,wire=canonical(m)
   if mask in seen:continue
   seen.add(mask);C0=(I0,A0-I0,B0-I0,n-A0-B0+I0)
   z=score(C0)-8*len(wire);ranked+=1
   if best is None or (z,-len(wire),-mask)>best[:3]:best=(z,-len(wire),-mask,mask,wire,C0,float(vals[j]))
   W.charge(k+1,len(seen)+K,'actual spectral source partition proposal')
 if best is None:raise Refused('actual data-derived partition proposal unavailable')
 _,_,_,mask,wire,C0,eig=best
 # Canonical complement preserves MI but swaps row/col labels.
 lo,hi=exact_mi(C0,bits)
 return mask,wire,dict(transitions=n,observed_alphabet=K,unique_partition_proposals=ranked,selected_code_bytes=len(wire),empirical_markov_gain_lower_ticks=lo,empirical_markov_gain_upper_ticks=hi,empirical_markov_paid_lower_ticks=lo-8*len(wire)*scale,empirical_markov_paid_upper_ticks=hi-8*len(wire)*scale,selected_relaxation_eigenvalue=eig,full_seconds=perf_counter()-t,scope='empirical transition proxy for causal coupling partition, NOT old DGR gain, all arbitrary subsets and alternative operators unresolved')
