"""Portable exact trained input-only continuation for both JML1/JMR1.
No pending field, raw training data or answer law needed on restore.
Private state may contain actual learned token atoms; never public state bytes.
"""
from causal_native_package import u,blob,Reader,finish
from role_capture_state import role_state_read,role_state_wire
from jmr_online import PPMConfig,PPM
from role_capture_local import LocalReader
from role_capture_online import RoleReader
from phase194_joint_local import read_jml
from phase182_joint_role import read_jmr

def definition(cp):
    if cp.startswith(b'JML1'):
        p,g,M=read_jml(cp);return p,M.initial_wire(),LocalReader
    if cp.startswith(b'JMR1'):
        p,g,M=read_jmr(cp);return p,M.initial_wire(),RoleReader
    raise ValueError('actual stopped input model tag')

def encode(cp,p,r,fields):
    if type(fields) is not int or fields<0:raise ValueError('actual completed input field count')
    return b'JIS1'+blob(cp)+u(fields)+blob(p)+blob(r)

def decode(w,L):
    R=Reader(w)
    if R.raw(4)!=b'JIS1':raise ValueError('actual trained input continuation tag')
    cp=R.blob();n=R.uint();p=R.blob();r=R.blob();finish(R,encode(cp,p,r,n));old,role,ReaderClass=definition(cp)
    ext=L.resident;L.at(ext+len(w)+len(cp)+len(p)+len(r))
    try:
        P=PPM.read(PPMConfig.read(old),L,p);L.at(L.resident+P.named);M=role_state_read(role,r,L)
        if M.next_field!=n%2 or M.rows[0][1][0]-1!=(n+1)//2 or M.rows[1][1][0]-1!=n//2:
            raise ValueError('actual complete field-boundary continuation')
        assert P.wire()==p and role_state_wire(M,L)==r
        return cp,n,P,M,ReaderClass
    finally:L.at(ext)

if __name__=='__main__':
    from pathlib import Path
    import json,time,sys,resource
    from jmr_online import Limits
    t=time.perf_counter();cp=Path('phase192_natural_local_local.private.bin').read_bytes();p=Path('phase198_natural_ppm_state.private.bin').read_bytes();r=Path('phase196_natural_role_state.private.bin').read_bytes();w=encode(cp,p,r,1122);L=Limits(512*1024**2,2**22,sys.maxsize,60);c,n,P,M,ReaderClass=decode(w,L);assert c==cp and n==1122
    Path('phase202_natural_input_trained.private.bin').write_bytes(w);out=dict(scope='actual natural TRAIN input-only JIS1 continuation, no answer law or heldout',snapshot_bytes=len(w),initial_bytes=len(cp),ppm_state_bytes=len(p),role_state_bytes=len(r),fields=n,canonical_restore=True,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase202_natural_input_trained.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
