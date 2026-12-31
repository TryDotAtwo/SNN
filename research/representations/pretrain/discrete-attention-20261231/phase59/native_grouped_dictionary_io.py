"""Source-only shared DAG floating expected-use engine.
Reuses exact incumbent chart; no parser, no learner/optimizer duplication.
All float counts are proposals only; actual portable integer score authority.
"""
from native_grouped_dictionary import *
class IOPlan(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('nodes','product_nodes','terms','rows','logical_bytes')]+[(x,C.c_double)for x in ('max_qsum_error','max_weight_error')]
class IORun(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('product_nodes','sum_nodes','zero_product_nodes','terms','outer_products','sparse_adjoint_rows','round_clamps')]
assert C.sizeof(IOPlan)==56 and C.sizeof(IORun)==56
def iostat(q):return {k:getattr(q,k)for k,t in q._fields_}
class IONative(NativeLib):
 def __init__(self,path):
  super().__init__(path);z=C.c_void_p;u=C.c_uint64;i=C.c_int
  for n,ret,arg in (
   ('bca_io_create',z,[z,z,u,u,z,z]),('bca_io_free',None,[z]),
   ('bca_io_next',i,[z,z,z,u,C.c_double,z,z])):
   f=getattr(self.lib,n);f.restype=ret;f.argtypes=arg
def struct_total(D):
 # Model-independent proof from exact same-length word descriptor compiler.
 L=[]
 for kind,T in D.keys:
  if kind==0:L.append(1);continue
  V={L[a] if kind==2 else L[a]+L[b] for a,b,m in T}
  if len(V)!=1:raise ValueError('same-length intrinsic expression')
  L.append(V.pop())
 return sum(n*(L[j]-1)for j,y,n in D.outcomes)
def expected_counts(L,*,memory,deadline=None,chunk_cap=None):
 """Exact algebra, FP computational proposal. Additional logical memory
 cap excludes retained exact chart/descriptor, NumPy/BLAS own allocator
 overhead and process RSS. Caller must not mutate/commit while in call.
 On incomplete work, no partial expected-count proposal is returned.
 """
 if not isinstance(L.N,IONative)or L._base_wire is None:raise ValueError('shared incumbent with IO native lib')
 t=perf_counter();S=L.C;C2=S*S;C3=C2*S;fixed=3*C3*8+C3;per=8*(C2+S)
 if memory<fixed+per or chunk_cap is not None and chunk_cap<1:return None,dict(status='declared proposal payload refusal',required_at_least=fixed+per,available=memory)
 if deadline is not None and perf_counter()>=deadline:return None,dict(status='proposal deadline before preparation')
 K=np.empty((C2,S),dtype=np.float64);P=IOPlan();rc=C.c_int()
 lib=L.N.lib
 h=lib.bca_io_create(L.h,ptr(K),K.size,memory-fixed-per,C.byref(P),C.byref(rc))
 prep=perf_counter()-t
 if not h:return None,dict(status='native proposal preparation unresolved',return_code=rc.value,seconds=prep)
 try:
  q=perf_counter();B=min(max(1,int(P.product_nodes)),(memory-fixed-int(P.logical_bytes))//per)
  if chunk_cap is not None:B=min(B,chunk_cap)
  if B<1:return None,dict(status='declared chunk payload refusal',prepare=iostat(P),seconds=perf_counter()-t)
  H=np.empty((B,C2),dtype=np.float64);A=np.empty((B,S),dtype=np.float64);G=np.zeros((C2,S),dtype=np.float64)
  prep=perf_counter()-t;native_time=gemm_time=0.;chunks=0;nrows=0;stats=IORun();end=False
  while not end:
   if deadline is not None and perf_counter()>=deadline:return None,dict(status='unresolved proposal deadline',chunks=chunks,prepare=iostat(P),processed=iostat(stats),seconds=perf_counter()-t)
   n=C.c_uint64();a=perf_counter();sec=-1.0 if deadline is None else max(0.,deadline-a)
   k=lib.bca_io_next(h,ptr(H),ptr(A),B,sec,C.byref(n),C.byref(stats));native_time+=perf_counter()-a
   if k not in(0,1)or n.value>B:return None,dict(status='incomplete native outside',return_code=k,prepare=iostat(P),processed=iostat(stats),seconds=perf_counter()-t)
   if n.value:
    a=perf_counter();G+=H[:n.value].T@A[:n.value];gemm_time+=perf_counter()-a;chunks+=1;nrows+=int(n.value)
   end=k==0
  if nrows+int(stats.zero_product_nodes)!=int(P.product_nodes):raise ArithmeticError('complete product row count')
  a=perf_counter();G*=K;E=G.reshape(S,S,S);post=perf_counter()-a
  if not np.all(np.isfinite(E))or np.min(E)<0:return None,dict(status='nonfinite/nonpositive FP proposal',seconds=perf_counter()-t)
  exact_struct=struct_total(L.D);got=float(E.sum())
  return E,dict(status='complete shared FP proposal only',structural_count=exact_struct,expected_count=got,fp_count_error=abs(got-exact_struct),
    prepare=iostat(P),processed=iostat(stats),chunks=chunks,chunk_capacity=B,materialized_rows=nrows,
    logical_bytes=fixed+int(P.logical_bytes)+H.nbytes+A.nbytes,kernel_bytes=K.nbytes,
    prepare_seconds=prep,native_reverse_seconds=native_time,gemm_seconds=gemm_time,post_seconds=post,seconds=perf_counter()-t)
 finally:lib.bca_io_free(h)
class IOGrouped(GroupedNative):
 def __init__(self,lib,*a,**k):
  super().__init__(lib if isinstance(lib,IONative)else IONative(lib),*a,**k)
 def expected_counts(self,**k):return expected_counts(self,**k)

class Execution(IOGrouped):
 """Drop-in computational session for root/training learners.
 Actual topology/row proposals stay outside. Initialize current CP once;
 trial every offered full CP with exact counted score and optional strict
 commit. Native refusal means caller chooses exact reference/replan,
 NEVER a negative quality result.
 """
 def trial(self,M,deadline=None,*,commit_if_gain=True):
  t=perf_counter()
  try:ok,run=self.run(M,candidate=True,deadline=deadline)
  except NativeRefusal as e:return None,dict(status='native unresolved; general reference required',reason=str(e),seconds=perf_counter()-t)
  if not ok:return None,dict(status='unresolved candidate replay',run=run,seconds=perf_counter()-t)
  iv,s=self.score(candidate=True,relative=True,deadline=deadline);sign=s.get('sign')
  if sign is None:return None,dict(status='unresolved exact paid score',run=run,score=s,interval=iv,seconds=perf_counter()-t)
  if sign>0 and commit_if_gain:self.commit()
  return sign>0,dict(status='strict improvement'if sign>0 else 'nonimproving exact offer',run=run,score=s,interval=iv,
    committed=bool(sign>0 and commit_if_gain),seconds=perf_counter()-t)

