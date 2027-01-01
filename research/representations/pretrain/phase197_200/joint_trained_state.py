"""Private full trained continuation at COMPLETE JOINT FRAME boundary.

JXR1 field mixture and current JXL3/JDL1 local mixture use actual
owner model decoders. No pending grammar path at next-source
boundary; only actual adaptive role state + old PPM records/history
and frozen answer CP needed. This is distinct from initial CP price.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code,finish
from jmr_online import PPMConfig,PPM as ExactPPM
from role_capture_state import role_state_wire,role_state_read
from role_capture_ppm import Adaptive
from predictive_state_operations import Refused

@dataclass(frozen=True)
class Definition:
    joint:bytes
    input_cp:bytes
    old_cp:bytes
    role_cp:bytes
    gate:F
    local:bool
    answer:object

def definition(cp):
    """Actual contextual owner decoders, not inferred from file name."""
    if type(cp)is not bytes:raise ValueError("actual joint CP")
    if cp.startswith(b"JXR1"):
        from phase182_joint_role import read
        p,g,M,A=read(cp);a,b=g
        z=b"JMR1"+blob(p)+blob(M.initial_wire())+u(a)+u(b)
        return Definition(cp,z,p,M.initial_wire(),F(a,b),False,A)
    if cp.startswith((b"JXL3",b"JDL1")):
        from phase194_joint_local import read_local,read_jml
        z,A=read_local(cp);p,g,M=read_jml(z);a,b=g
        return Definition(cp,z,p,M.initial_wire(),F(a,b),True,A)
    raise ValueError("actual supported role/local joint CP")

def frames_valid(M,frames):
    if type(frames)is not int or frames<0 or M.next_field!=0:
        raise ValueError("actual complete source/query joint frame boundary")
    # Current deterministic role Adaptive increments each phase STOP
    # ticket once per complete field. Posterior state variant has its
    # own scale/semantics; do not assert identical unit counts.
    if type(M)is Adaptive and any(d[0]-1!=frames for t,d in M.rows):
        raise ValueError("actual completed role field count")

def encode(cp,M,P,frames,L):
    """P exact Python PPM or verified native old object with same
    actual .C/.wire continuation ABI. No pending input/answer field
    must remain (caller actual joint transaction boundary)."""
    D=definition(cp);frames_valid(M,frames)
    if M.initial_wire()!=D.role_cp or P.C.wire()!=D.old_cp:
        raise ValueError("actual trained state same initial CP binding")
    old=L.resident;r=role_state_wire(M,L);L.at(old+len(r))
    try:p=P.wire()
    finally:L.at(old)
    # Complete coexistent component copies + output, named payload.
    a=u(frames);n=4+len(u(len(cp)))+len(cp)+len(a)+len(u(len(p)))+len(p)+len(u(len(r)))+len(r)
    L.check(0,n+len(p)+len(r),"actual portable trained continuation output")
    w=b''.join((b'JXS1',u(len(cp)),cp,a,u(len(p)),p,u(len(r)),r))
    return w,receipt(D,frames,p,r,len(w))

def receipt(D,frames,p,r,n):
    return dict(initial_cp_bytes=len(D.joint),old_state_bytes=len(p),role_state_bytes=len(r),
        trained_snapshot_total_bytes=n,completed_fit_frames=frames,local_mixture=D.local,
        old_semantic_capacity_bytes=12*(PPMConfig.read(D.old_cp).cap//12),
        private_state_contains_learned_raw_atoms=True)

@dataclass
class State:
    definition:Definition
    frames:int
    old:object
    role:object
    receipt:dict

def decode(w,L):
    """Trusted private continuation; structurally validate. Not
    proof external arbitrary state is authentic source history."""
    if type(w)is not bytes:raise ValueError("actual trained checkpoint bytes")
    old_resident=L.resident;L.at(old_resident+len(w))
    try:
        R=Code(w)
        if R.raw(4)!=b"JXS1":raise ValueError("actual role trained continuation tag")
        def part():
            k=R.uint();L.check(0,k,'actual trained checkpoint component copy');return R.raw(k)
        cp=part();D=definition(cp);n=L.integer(R.uint())
        p=part();L.at(old_resident+len(w)+len(cp)+len(p));P=ExactPPM.read(PPMConfig.read(D.old_cp),L,p)
        g=part();L.at(old_resident+len(w)+len(cp)+len(p)+len(g)+P.named)
        M=role_state_read(D.role_cp,g,L);frames_valid(M,n)
        if R.i!=len(w):raise ValueError("actual trained continuation trailing bytes")
        return State(D,n,P,M,receipt(D,n,p,g,len(w)))
    finally:L.at(old_resident)

def restore_input(S,L):
    """Rebuild fresh actual field frontier, no old history replay.
    Current checkpoint has no pending raw or answer generation.
    Actual joint answer model/spec bound by Definition."""
    D=S.definition
    if S.old.L is not L:raise ValueError('restore with same actual decoded resource instance')
    if type(S.role)is not Adaptive:raise Refused('actual posterior role reader requires its own restore ABI')
    A=D.answer[-1]if isinstance(D.answer,tuple)else D.answer
    external=len(D.joint)+len(D.input_cp)+len(D.old_cp)+len(D.role_cp)+sum(8+len(w)for w in getattr(A,'answers',()))
    from role_capture_online import RoleReader
    if D.local:
        from role_capture_local import LocalReader
        X=LocalReader(D.input_cp,L,committed=S.role,ppm=S.old,fields=2*S.frames,external=external)
    else:X=RoleReader(D.input_cp,L,committed=S.role,ppm=S.old,fields=2*S.frames,external=external)
    return X,D.answer

