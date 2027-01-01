"""Same complete source target ledger rebased to verified RSG1 proper law.
Aligned immutable directed columns and physical decoded positive tickets only.
No raw acquisition / old grammar replay.
"""
import ctypes as C,json,hashlib,time,resource,sys
from pathlib import Path
from contextlib import ExitStack
from global_ppm_suffix import Model
from raw_graph_rate_panel import bind_column,mapped,R,U

def main(seconds,out):
    t=time.monotonic();P=json.loads(Path('phase308_natural_target_ledger.private.json').read_text());J=json.loads(Path('phase312_global_suffix.columns.private.json').read_text());F=json.loads(Path('phase312_global_suffix.json').read_text());N=P['events'];assert P['binding']==J['binding']==F['binding'] and P['events']==J['events']==F['events'] and J['complete'] and F['complete']
    z=Path('phase312_global_suffix.initial.private.bin').read_bytes();assert hashlib.sha256(z).hexdigest()==F['initial_sha256'];M=Model.read(z);assert hashlib.sha256(M.old).hexdigest()==P['binding']['old_sha256'];W=[M.prior,*[n for d,n in M.experts]];assert W==F['weights'];D={q['depth']:q for q in J['columns']};Q=tuple(bind_column(D[d],t+seconds)for d,n in M.experts);K=len(Q)
    b=Path(P['columns']['inverse']['path']).read_bytes();y=Path(P['columns']['y']['path']).read_bytes();assert len(b)==32*N and len(y)==2*N and hashlib.sha256(b).hexdigest()==P['columns']['inverse']['sha256'] and hashlib.sha256(y).hexdigest()==P['columns']['y']['sha256']
    old=(C.c_char*len(b)).from_buffer_copy(b);out0=(C.c_char*len(b))();f=C.CDLL('./librelative_inverse_rebase_native.so').relative_inverse_rebase;f.argtypes=[C.c_void_p,C.POINTER(C.c_void_p),C.POINTER(U),U,U,C.c_void_p,C.c_double];f.restype=C.c_int
    with ExitStack()as S:
        mm=[S.enter_context(mapped(q))for q in Q];A=[C.c_char.from_buffer(q)for q in mm]
        try:
            q=(C.c_void_p*K)(*(C.addressof(x)for x in A));w=(U*(K+1))(*W);remain=t+seconds-time.monotonic()
            if f(C.addressof(old),q,w,N,K,C.addressof(out0),remain):raise RuntimeError('actual complete directed rebase unavailable')
        finally:del A
    a=Path(out+'.inverse.private.bin');a.write_bytes(out0);r=dict(path=str(a),bytes=len(out0),sha256=hashlib.sha256(out0).hexdigest());B=dict(P['binding'],old_sha256=F['initial_sha256']);result=dict(scope='actual same complete target-only TRAIN inverse ledger for verified RSG1 law via positive interval mixture, no observer replay',binding=B,prior_old_sha256=P['binding']['old_sha256'],events=N,columns=dict(y=P['columns']['y'],inverse=r),weights=W,depths=M.depths,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.private.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
