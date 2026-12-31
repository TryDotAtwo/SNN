"""Compile frozen CIC1 into exact compact native CTQ probability AC.
Derived runtime sidecar only; original CP identity and source cost kept.
No corpus access, no teacher forced ledger."""
from hashlib import sha256
from pathlib import Path
from struct import pack
from time import perf_counter
import json,sys
from ctw_mdl import vi
from ctw_quant_joint import QModel
from ctw_quant_ac import QCompiled
U=(1<<64)-1
def width(maxv):
    for k in (1,2,4,8):
        if maxv<1<<(8*k):return k
    raise OverflowError('native unsigned width')
def array_wire(values,w):
    return b''.join(int(v).to_bytes(w,'little') for v in values)
def compile_cic(w,expected_sha=None):
    t=perf_counter();w=bytes(w);digest=sha256(w).digest()
    if expected_sha is not None and digest.hex()!=expected_sha:raise ValueError('frozen CIC SHA mismatch')
    if w[:4]!=b'CIC1':raise ValueError('CIC1')
    n,p=vi(w,4);base=w[p:p+n];p+=n;K,p=vi(w,p);a,p=vi(w,p);b,p=vi(w,p)
    if p!=len(w) or not K or not a or a+b>U or K>U:raise ValueError('native positive finite K/gate ABI')
    M=QModel(base);A=QCompiled(M);S=len(A.ch[0]);rows=tuple(sorted(set(A.rows.values())));R=len(rows)
    if S>=(1<<32)or R>=(1<<32):raise OverflowError('runtime state ID')
    if any(min(r)<=0 or sum(r)>U for r in rows):raise OverflowError('positive native weight den')
    pmap={r:k for k,r in enumerate(rows)};orig={j:pmap[r] for j,r in A.rows.items()}
    ws=width(S-1);wr=width(R-1);ww=width(max(max(r)for r in rows))
    h=b'CBA1'+pack('<QQQIIIBBB',K,a,b,S,R,A.state,ws,wr,ww)+digest
    side=h+array_wire(A.ch[0],ws)+array_wire(A.ch[1],ws)+array_wire((orig[j]for j in A.out),wr)+array_wire((v for r in rows for v in r),ww)
    assert len(h)==75
    return side,dict(checkpoint_bytes=len(w),checkpoint_SHA=digest.hex(),derived_bytes=len(side),derived_SHA=sha256(side).hexdigest(),K=K,a=a,b=b,
        states=S,probability_rows=R,state_bytes=ws,row_index_bytes=wr,weight_bytes=ww,max_den=max(map(sum,rows)),compiled_base=A.log,total_seconds=perf_counter()-t)
if __name__=='__main__':
    cp,expected,out=sys.argv[1:];s,m=compile_cic(Path(cp).read_bytes(),expected)
    Path(out).write_bytes(s);print(json.dumps(m,sort_keys=True))

