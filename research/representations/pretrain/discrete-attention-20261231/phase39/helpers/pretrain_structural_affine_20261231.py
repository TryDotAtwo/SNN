"""Native exact compiler for integer affine path/preimage constraints.

Uses actual finite weight domains, no assumed lowbit family. Produces a
factor chain with unique auxiliary arithmetic state per global assignment;
can be appended to the structural_precision path VE compiler.
"""
from collections import Counter
from math import gcd
from functools import reduce
from structural_precision import Work,Limit,Factor,within,preimage,ceildiv,eliminate

def lattice(S):
 S=tuple(S)
 if not S:raise ValueError("empty")
 a,b=min(S),max(S);g=reduce(gcd,(x-a for x in S),0)
 return a,b,g

def intersect(a,b):
 l=max(x for x in (a[0],b[0])if x is not None)if a[0]is not None or b[0]is not None else None
 u=min(x for x in (a[1],b[1])if x is not None)if a[1]is not None or b[1]is not None else None
 return None if l is not None and u is not None and l>u else(l,u)

def congruent_count(L,U,base,g):
 if L>U:return 0
 if not g:return int(L<=base<=U)
 first=base+ceildiv(L-base,g)*g
 return max(0,(U-first)//g+1)

def necessary_prefix(p,rest,interval):
 """Actual independent suffix min/max plus exact common congruence.
 Every possible final sum lies in this lattice interval; holes may remain.
 """
 if interval is None:return False
 a,b,g=rest
 q=intersect((p+a,p+b),interval)
 return q is not None and congruent_count(q[0],q[1],p+a,g)>0

def merge_support(S,C,rest,interval,work,cap_cells,cap_dense_bytes=None):
 """Exact Minkowski support with necessary target-suffix pruning.
 Select sparse pair expansion or dense bit shifts using explicit logical
 work/memory bounds from actual cardinality and lattice range.
 """
 S=tuple(S);C=tuple(C);work.spend(len(S)+len(C))
 if not S or not C:return (),{"kind":"empty","work":0}
 l,h,g=lattice(S);a,b,j=lattice(C);g=gcd(g,j);base=l+a;top=h+b
 if not g:
  z=(base,)if necessary_prefix(base,rest,interval)else ();work.spend(1)
  if cap_cells is not None and len(z)>cap_cells:raise Limit
  return z,{"kind":"constant","work":1}
 # Possible output prefixes whose suffix range can meet target interval.
 req=(None if interval[0]is None else interval[0]-rest[1],None if interval[1]is None else interval[1]-rest[0])
 box=intersect((base,top),req)
 if box is None:work.spend(1);return (),{"kind":"empty","work":1}
 bound=min(len(S)*len(C),congruent_count(box[0],box[1],base,g))
 if not bound:work.spend(1);return (),{"kind":"empty","work":1}
 # Actual sparse pair attempt bound includes membership/residue work;
 # cap applies to returned logical support cells, not Python RSS.
 sparse=len(S)*len(C)
 width=(top-base)//g+1;bytes_full=(width+7)//8;words=(width+63)//64
 # Dense costs include pack/unpack, all shifts and OR passes, scan of
 # actual clipped lattice. This is an abstract unit model, not CPU cycles.
 dense=len(S)+len(C)*(2*words)+words+width
 cand=[]
 if work.can(sparse):cand.append((sparse,0))
 if (cap_dense_bytes is None or 5*bytes_full<=cap_dense_bytes)and work.can(dense):cand.append((dense,1))
 if not cand:raise Limit
 cost,k=min(cand)
 # Certified upper support count can be larger than actual; refuse ONLY
 # when actual distinct cells exceed cap. Never claim infeasibility on cap.
 work.spend(cost)
 if k==0:
  out=set()
  for s in S:
   for c in C:
    z=s+c
    if not box[0]<=z<=box[1]or not necessary_prefix(z,rest,interval):continue
    if z not in out and cap_cells is not None and len(out)>=cap_cells:raise Limit
    out.add(z)
  return tuple(sorted(out)),{"kind":"sparse","work":cost,"output_bound":bound,"dense_bytes":bytes_full,"dense_working_payload_upper":5*bytes_full}
 # Build seed bitset in canonical common lattice of both support sets.
 seedw=(h-l)//g+1;packed=bytearray((seedw+7)//8)
 for x in S:
  i=(x-l)//g;packed[i//8]|=1<<(i%8)
 z=int.from_bytes(packed,"little");M=0
 for c in C:M|=z<<((c-a)//g)
 # Export fixed buffer and scan only relevant prefix range. Avoid repeated
 # full-width integer right shifts per set bit.
 raw=M.to_bytes(bytes_full,"little");out=[]
 start=max(0,ceildiv(box[0]-base,g));stop=min(width-1,(box[1]-base)//g)
 for i in range(start,stop+1):
  if raw[i//8]>>(i%8)&1:
   p=base+i*g
   if necessary_prefix(p,rest,interval):
    if cap_cells is not None and len(out)>=cap_cells:raise Limit
    out.append(p)
 return tuple(out),{"kind":"bitset","work":cost,"output_bound":bound,"dense_bytes":bytes_full}

def suffix_stat(ids,stats):
 return (sum(stats[i][0]for i in ids),sum(stats[i][1]for i in ids),reduce(gcd,(stats[i][2]for i in ids),0))

def affine_chain(domains,coeff,bias,interval,*,max_units=None,max_logical_cells=None,
                 max_dense_bytes=None,order=None):
 """Exact factorized relation bias+Σ_i coeff_i*w_i in interval.

 Auxiliary sum states are uniquely determined by global weight assignment.
 Caller can append factors from multiple tied constraints on augmented
 domains, then use exact VE; price factors only charge original model
 variables. Resource refusal is distinct from infeasible path relation.
 """
 D=tuple(tuple(d)for d in domains);terms={i:int(c)for i,c in coeff.items()if c}
 if any(not 0<=i<len(D)or not D[i]for i in terms):raise ValueError("coefficient")
 if interval is None:return dict(status="empty",domains=D,factors=(Factor.make((),{}),),stats={})
 W=Work(max_units)
 try:W.spend(sum(len(D[i])+1 for i in terms))
 except Limit:return dict(status="deferred",stats=dict(work=W.used))
 if any(len(set(D[i]))!=len(D[i])for i in terms):raise ValueError("duplicate domain")
 A={i:tuple(sorted({c*x for x in D[i]}))for i,c in terms.items()}
 stat={i:lattice(v)for i,v in A.items()};rem=set(terms)
 if not necessary_prefix(bias,suffix_stat(rem,stat),interval):
  return dict(status="empty",domains=D,factors=(Factor.make((),{}),),stats=dict(logical_cells=0,work=W.used))
 S=[(bias,)];chosen=[];ledger=[];live=1
 if max_logical_cells is not None and live>max_logical_cells:return dict(status="deferred")
 def remaining():return None if max_logical_cells is None else max_logical_cells-live
 try:
  while rem:
   if order is not None:
    i=order[len(chosen)]
    if i not in rem:raise ValueError("order")
   else:
    # Predict exact-safe next support upper and pair attempt count for
    # each variable from actual lattice extents + remaining target range.
    # This is ordering only, not an optimality guarantee or pruning.
    lo,hi,g=lattice(S[-1]);keys=[]
    for i in rem:
     W.spend(len(rem));a,b,j=stat[i];r=suffix_stat(rem-{i},stat)
     box=intersect((lo+a,hi+b),(None if interval[0]is None else interval[0]-r[1],None if interval[1]is None else interval[1]-r[0]))
     ub=0 if box is None else min(len(S[-1])*len(A[i]),congruent_count(box[0],box[1],lo+a,gcd(g,j)))
     keys.append((ub,len(S[-1])*len(A[i]),i))
    i=min(keys)[2]
   rem.remove(i);r=suffix_stat(rem,stat)
   z,m=merge_support(S[-1],A[i],r,interval,W,remaining(),max_dense_bytes)
   ledger.append(m);chosen.append(i)
   if not z:return dict(status="empty",domains=D,factors=(Factor.make((),{}),),stats=dict(logical_cells=live,work=W.used,steps=ledger))
   S.append(z);live+=len(z)
  # Exact backward liveness strips all spurious prefix holes left by
  # necessary range/congruence tests. Every retained edge leads to terminal.
  aux=[None]*len(S);aux[-1]=S[-1];factor_rows=[None]*len(chosen)
  oldlive=live # forward storage charged, not compressed in-place here
  total_edges=0
  for t in range(len(chosen)-1,-1,-1):
   i=chosen[t];c=terms[i];dst=set(aux[t+1]);src=set();rows={}
   W.spend(len(S[t])*len(D[i]))
   for s in S[t]:
    for x in D[i]:
     z=s+c*x
     if z in dst:
      if max_logical_cells is not None and oldlive+2*sum(len(a)for a in aux if a is not None)+2*(total_edges+len(rows)+1)+len(src)+int(s not in src)>max_logical_cells:raise Limit
      rows[(s,x,z)]=1;src.add(s)
   if not rows:return dict(status="empty",domains=D,factors=(Factor.make((),{}),),stats=dict(logical_cells=live,work=W.used))
   aux[t]=tuple(sorted(src));factor_rows[t]=rows;total_edges+=len(rows)
  if not chosen:aux=[(bias,)]
  total=oldlive+2*sum(map(len,aux))+2*total_edges
  if max_logical_cells is not None and total>max_logical_cells:raise Limit
  W.spend(total_edges);off=len(D);F=[]
  for t,i in enumerate(chosen):F.append(Factor.make((off+t,i,off+t+1),factor_rows[t]))
  return dict(status="ok",domains=D+tuple(aux),factors=tuple(F),order=tuple(chosen),
   stats=dict(work=W.used,forward_cells=oldlive,exact_live_cells=sum(map(len,aux)),factor_edges=total_edges,logical_peak_cells=total,steps=ledger))
 except Limit:return dict(status="deferred",stats=dict(work=W.used,forward_cells=live,steps=ledger))
