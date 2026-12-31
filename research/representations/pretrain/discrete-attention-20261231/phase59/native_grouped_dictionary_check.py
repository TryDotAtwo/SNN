"""Constructed BCD shared-law and native FP/strict-exact consumer controls.
No corpus, no GraphLog, no model training quality claim.
"""
from native_grouped_dictionary_io import *
import native_grouped_composition as old
import bcd_codec as bc
from native_grouped_composition_check import fixture
from grouped_composition_learner import inside_outside
from time import perf_counter
import json,resource,sys

def make_bcd(C):
 S=tuple(('s'+str(i)).encode()for i in range(C));B=normalize(tuple(range(1,C+1)))
 k=(C-1).bit_length()+1;t=[1]*C;t[0]+=(1<<k)-C
 q0=bc.row_law(B,bc.DENSE,k,tuple(t))
 q1=bc.row_law(B,bc.SPARSE,4,((2,7),(3,5)))
 q2=bc.row_law(B,bc.SPK,4,(11,9))
 t0=[1]*C;t0[-1]+=(1<<k)-C;q3=bc.row_law(B,bc.DENSE,k,tuple(t0))
 R={}
 for a in range(C//2):
  for b in range(C):R[a*C+b]=0 if b<C//2 else 1
 for a in range(C//2,C):
  for b in range(C):
   if b%3==a%2:R[a*C+b]=2
 # Irregular tiny group: direct pair fallback (no rectangle dominance).
 R[(C-3)*C+C-1]=3;R[(C-1)*C+C-2]=3
 M=bc.Model(S,B,(q0,q1,q2,q3),{},R)
 t[0]-=1;t[1]+=1;q4=bc.row_law(B,bc.DENSE,k,tuple(t))
 X=bc.Model(S,B,(q4,q1,q2,q3),{},R)
 q5=bc.row_law(B,bc.SPARSE,4,((2,7),(4,5)))
 Y=bc.Model(S,B,(q4,q5,q2,q3),{},R)
 return M,X,Y
def pairs(M):return (divmod(i,len(M.symbols))for i in sorted(set(M.inline)|set(M.refs)))
def record(L,M,candidate=False):
 a=perf_counter();ok,s=L.run(M,candidate=candidate);t=perf_counter()-a;assert ok,s
 q=perf_counter();iv,z=L.score(candidate=candidate,relative=candidate);sc=perf_counter()-q;assert iv is not None
 q=perf_counter();P,p=L.laws(candidate);ex=perf_counter()-q
 return P,dict(run=s,run_seconds=t,score=z,score_interval=list(map(str,iv)),score_seconds=sc,export=p,export_seconds=ex,
   exact_map=L.map(candidate))
def fpcheck(L,M,D):
 E,s=L.expected_counts(memory=2<<20);assert E is not None,s
 a=perf_counter();R,p=inside_outside(M,D,float('inf'));ref=perf_counter()-a
 diff=np.abs(E-R);eps=np.finfo(np.float64).eps;total=s['structural_count']
 work=p['inside_splits']*L.C**3+s['processed']['outer_products']*L.C**2+s['processed']['sparse_adjoint_rows']
 diagnostic=eps*work*max(1,total)
 assert np.all(np.isfinite(R)) and np.min(R)>=0 and float(diff.sum())<=diagnostic
 return dict(native=s,dense_reference=p,dense_seconds=ref,l1_diff=float(diff.sum()),max_abs_diff=float(diff.max()),diagnostic_scale=diagnostic)
def run(newlib,oldlib):
 t=perf_counter();lib=IONative(newlib)
 # Exact analytic shared-descriptor FP proposal case.
 A=Model((b'a',b'b'),(F(1,2),F(1,2)),{})
 D0={(((0,1),1),):(3,2),(((0,1),2),):(7,4),(((0,1),1),((1,0),1)):(4,8)}
 C0=IOGrouped(lib,D0,A,common_k=1,memory=1<<20);assert C0.run(A,candidate=False)[0]
 E,z=C0.expected_counts(memory=1<<20,chunk_cap=1);q=np.zeros((2,2,2));q[0,1]=(12,10);q[1,0]=(2,4)
 assert E is not None and np.array_equal(E,q);C0.close()
 M,X,Y=make_bcd(20);D=fixture(20,193,False);fee=max(len(w.wire())for w in (M,X,Y))
 # Same real portable BCD CPs and same constructed descriptors. V1 exact
 # law adapter expands dense pair laws; V2 retains physical shared layouts.
 oad=old.LawAdapter(lambda M:M.wire(),bc.unpack,pairs);nad=LawAdapter(lambda M:M.wire(),bc.unpack,pairs)
 a=perf_counter();O=old.GroupedNative(oldlib,D,M,common_k=8,memory=128<<20,table_memory=1<<18,fee_bound=fee,adapter=oad);op=perf_counter()-a
 a=perf_counter();N=IOGrouped(lib,D,M,common_k=8,memory=128<<20,table_memory=1<<18,fee_bound=fee,adapter=nad);np0=perf_counter()-a
 logs0=[];logs1=[]
 for j,P in enumerate((M,X,Y)):
  p0,r0=record(O,P,j!=0);p1,r1=record(N,P,j!=0);assert p0==p1 and r0['exact_map']==r1['exact_map']
  if j:assert r0['score']['sign']==r1['score']['sign']
  logs0.append(r0);logs1.append(r1)
  g=r1['run']['physical_groups']
  assert g['groups']<g['pairs'] and 0<g['rectangle_groups']<g['groups']and g['products']<g['pairs']
  assert g['sparse_unique']>=1 and g['sparse_payload_bytes']>0
  if j:assert g['delta_groups']<g['delta_pairs'] and g['delta_rectangle_groups']>0
  if j==0:fp=fpcheck(N,M,D)
  if j==1:O.commit();N.commit() # source-control transition, not quality selection
 # Full model-code identity preserved across both execution implementations.
 x=sum(r['run_seconds']+r['score_seconds']for r in logs0)+op;y=sum(r['run_seconds']+r['score_seconds']for r in logs1)+np0
 O.close();N.close()
 return dict(status='PASS',old=dict(prepare_seconds=op,runs=logs0,full_useful_seconds=x),
  new=dict(prepare_seconds=np0,runs=logs1,full_useful_seconds=y),exact_dyadic=z,shared_FP=fp,
  cp_bytes=[len(w.wire())for w in (M,X,Y)],total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1],sys.argv[2]),sort_keys=True,default=str))

