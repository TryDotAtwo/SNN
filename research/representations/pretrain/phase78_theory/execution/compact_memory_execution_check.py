"""Constructed same-law exact MEM1 candidate execution and full costs."""
from compact_memory_execution import *
from random import Random
import sys,json,resource
from time import perf_counter
lib=sys.argv[1]if len(sys.argv)>1 else './libcompact_memory_execution.so'
def base(h,y):
    return F(2,3)if y==(h[-1] if h else 0)else F(1,3)
def build_ops(s,W):
    I=[Ins(0),Ins(1),Ins(2,1),Ins(2,2),Ins(3,0),Ins(4,0,(2,4)),Ins(4,0,(2,3)),Ins(5,0,(2,)),Ins(5,0,(4,)),Ins(5,0,(5,)),Ins(8)]
    I.extend([Ins(6,0,(7,8,9)),Ins(7,0,(5,11,10)),Ins(6,0,(7,7,7,8)),Ins(6,0,(13,11)),Ins(7,0,(6,14,12))])
    for j in range(2,s):I.append(Ins(3,j))
    # Repeated offers with actual same semantic predecessors and variable arity.
    I.extend([Ins(4,0,(2,4)),Ins(6,0,(7,8,9)),Ins(7,0,(5,11,10)),Ins(6,0,(7,7,7,8)),Ins(6,0,(13,11)),Ins(7,0,(6,14,12))]*3)
    return tuple(I)
def eval_all(A,I):
    V=[]
    for x in I:V.append(A.evaluate(x,V))
    return V
def verify_columns(A,B):
    assert len(A)==len(B)
    for (t,x),(u,y) in zip(A,B):assert t==u and tuple(x)==tuple(y)
t0=perf_counter()
small=((b'\x00\x01\x00\x01\x01',2),(b'\x01\x00\x01\x00',1));gates=((1,1),(3,1))
for W in (8,100):
    R=Architecture(b'x',small,base,2,W,gates);N=CompactArchitecture(b'x',small,base,2,W,gates,lib=lib,native_memory=1<<27,column_memory=1<<20,cache_records=128,cache_bytes=1<<24)
    I=list(build_ops(2,W))
    if W>63:I.append(Ins(6,0,tuple([7]*70))) # actual wide fallback
    A=eval_all(R,I);B=eval_all(N,I);verify_columns(A,B)
    roots=(len(I)-1,2,5)if W>63 else(12,2,5)
    X=tuple(A[i]for i in roots);Y=tuple(B[i]for i in roots)
    for g in gates:
        q=R.raw(X,g);assert N.raw(Y,g)==q
        P=N.program(I,roots,g);assert N.replay(P)==q
    if W>63:assert B[-1][1].dictionary is not None and N.stats["generic_raw_calls"]>0
    N.close()
# One larger same-law complete candidate workload with arbitrary raw bit
# histories, memory states, mixed dependence and repeated actual offers.
rng=Random(713);docs=[]
for j in range(32):
    prefix=bytes([j%2,(j//2)%2])*6
    w=prefix+bytes(rng.randrange(2)for _ in range(36))
    docs.append((w,1+j%2))
docs=tuple(docs);s=3;W=12;I=build_ops(s,W)
t=perf_counter();A=Architecture(b'x',docs,base,s,W,gates);p0=perf_counter()-t
t=perf_counter();B=CompactArchitecture(b'x',docs,base,s,W,gates,lib=lib,native_memory=1<<29,column_memory=1<<24,cache_records=128,cache_bytes=1<<26);p1=perf_counter()-t
t=perf_counter();V=eval_all(A,I);e0=perf_counter()-t
t=perf_counter();Z0=eval_all(B,I);e1=perf_counter()-t
verify_columns(V,Z0)
# Do not compare different objectives or approximate scores.
Q=[(12,2,5,4),(15,5,6,3),(11,2,4,5)]
x=[];t=perf_counter()
for r in Q:
    for g in gates:x.append(A.raw(tuple(V[i]for i in r),g))
r0=perf_counter()-t
y=[];t=perf_counter()
for r in Q:
    for g in gates:y.append(B.raw(tuple(Z0[i]for i in r),g))
r1=perf_counter()-t
assert x==y and len(x)==6
t=perf_counter()
for r,g in ((Q[0],gates[0]),):
    P=B.program(I,r,g);assert B.replay(P)==x[0]
replay_s=perf_counter()-t
payload=sum(c.named_bytes for c in set(z for t,z in Z0));dense=sum(sys.getsizeof(z)for t,z in V)
rep=dict(status="PASS",histories=B.H,states=B.M,environments=len(B.E),instructions=len(I),exact_raw_candidates=len(x),
          prep_reference=p0,prep_compact=p1,eval_reference=e0,eval_compact=e1,raw_reference=r0,raw_compact=r1,
          useful_reference=p0+e0+r0+replay_s,useful_compact=p1+e1+r1+replay_s,replay_s=replay_s,reference_tuple_shells=dense,compact_unique_payload=payload,
          stats=dict(B.stats),native_prep=B.raw_native.stats if B.raw_native else None,total_s=perf_counter()-t0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
B.close();print(json.dumps(rep))
