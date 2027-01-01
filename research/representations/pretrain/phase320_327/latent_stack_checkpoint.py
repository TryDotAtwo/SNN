"""Reset-boundary portable latent checkpoint sharing actual RGT0 state.

LCT0 stores complete LSP/LKP/LCP CP once (its nested old RSG1 CP is
already present), completed field count, old fixed context state and
the SAME exact trained PPM/role payload components as RGT0. At an
actual model reset boundary the latent posterior, public key/code
stack and Feature clock are initial, so no extra mutable state.
No raw source replay. Restore actual GlobalSuffix Reader unchanged
using owner PPM/role decoders, then actual latent Reader. No duplicate
old CP or state in portable checkpoint. Structural validity does not
authenticate outsider-supplied historical snapshots.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code
import latent_stack_language as LSP
import latent_stack_keyed as LK
import latent_stack_content as LCP
import latent_stack_old as OLD
from global_ppm_suffix import Model as Global,Reader as GlobalReader
from phase202_input_trained_state import definition
from role_capture_state import role_state_read,role_state_wire
from role_capture_local import LocalReader
from jmr_online import PPM,PPMConfig
from causal_evidence_training import FixedModel

def decode_model(cp):
    if cp.startswith(b"LCP1"):return LCP.Model.read(cp)
    if cp.startswith(b"LKP1"):return LK.Model.read(cp)
    if cp.startswith(b"LSP1"):return LSP.Model.read(cp)
    raise ValueError("actual portable latent model")

def _uint(R):
    i=R.i;n=R.uint()
    if R.z[i:R.i]!=u(n):raise ValueError("actual canonical checkpoint integer")
    return n

def _blob(R):return R.raw(_uint(R))
def _size(w):return len(u(len(w)))+len(w)

def _extent(M,n,state):
    if type(n)is not int or n<0 or n and(not M.reset or n%M.reset):raise ValueError("actual complete reset-aligned latent field boundary")
    O=Global.read(M.old)
    if O.old==O.jml:
        if state is not None:raise ValueError("actual pure local old state")
    else:
        C=FixedModel.read(O.old).machine
        if type(state)is not int or not 0<=state<len(C.group):raise ValueError("actual fixed old context state")
        possible={C.initial}if not n or C.reset else {C.advance(i,t,True)for i in range(len(C.group))for t in range(3)}
        if state not in possible:raise ValueError("actual old STOP transition image")
    return O

def _parts(O,n,p,r,L,retained):
    """Same actual owner decode/validation as JIS1, but take its
    already parsed payload components directly instead of assembling
    another entire serialized JIS1/RGT0 checkpoint in memory."""
    old,role,which=definition(O.jml)
    if which is not LocalReader:raise ValueError("actual global suffix underlying local JML observer")
    # PPM owner verifies exact array extent/record roles/tree. Check
    # canonical variable header directly; raw array bytes are complete
    # fixed-width little-endian payload and need no duplicate re-encode.
    Q=Code(p);k,N,d,h=_uint(Q),_uint(Q),_uint(Q),_blob(Q)
    if len(p)-Q.i!=12*k:raise ValueError("actual complete canonical PPM payload")
    ext=L.resident
    try:
        L.at(ext+retained);P=PPM.read(PPMConfig.read(old),L,p)
        if (P.used,P.n,P.dropped,P.h)!=(k,N,d,h):raise ArithmeticError("actual PPM restore identity")
        L.at(L.resident+P.named);A=role_state_read(role,r,L)
        # Same owner complete field-boundary count checks. role_state_read
        # already independently verifies exact canonical role wire.
        if A.next_field!=n%2 or A.rows[0][1][0]-1!=(n+1)//2 or A.rows[1][1][0]-1!=n//2:raise ValueError("actual complete old field chronology")
        return P,A
    finally:L.resident=ext

@dataclass(frozen=True)
class Checkpoint:
    cp:bytes
    fields:int
    state:object
    ppm:bytes
    role:bytes
    def __post_init__(self):
        if type(self.cp)is not bytes or type(self.ppm)is not bytes or type(self.role)is not bytes:raise ValueError("actual immutable complete latent/old state")
        _extent(decode_model(self.cp),self.fields,self.state)
    @property
    def size(self):
        return 4+_size(self.cp)+len(u(self.fields))+(0 if self.state is None else len(u(self.state)))+_size(self.ppm)+_size(self.role)
    def wire(self):
        return b"LCT0"+blob(self.cp)+u(self.fields)+(b""if self.state is None else u(self.state))+blob(self.ppm)+blob(self.role)
    @classmethod
    def from_old(cls,cp,old_state,*,owner_certified=False,L=None):
        """Existing actual independently validated RGT0 receipt and
        same chronological source reset. No raw or latent replay needed
        only because reset discards all previous latent/key state."""
        if owner_certified is not True:raise ValueError("actual same source and complete reset-boundary old payload")
        M=decode_model(cp)
        if L is not None:L.check(0,2*len(old_state)+len(cp),"actual parsed latent checkpoint payload")
        R=Code(old_state)
        if R.raw(4)!=b"RGT0":raise ValueError("actual correction-free global old continuation")
        old=_blob(R)
        if old!=M.old:raise ValueError("actual same strongest old CP")
        O=Global.read(old);n=_uint(R);s=None if O.old==O.jml else _uint(R);p,r=_blob(R),_blob(R)
        if R.i!=len(R.z):raise ValueError("actual complete old continuation extent")
        return cls(bytes(cp),n,s,p,r)
    @classmethod
    def read(cls,w,L=None):
        if L is not None:L.check(0,2*len(w),"actual parsed latent reset checkpoint")
        R=Code(w)
        if R.raw(4)!=b"LCT0":raise ValueError("actual reset-only latent checkpoint")
        cp=_blob(R);M=decode_model(cp);O=Global.read(M.old);n=_uint(R);s=None if O.old==O.jml else _uint(R);p,r=_blob(R),_blob(R)
        X=cls(cp,n,s,p,r)
        if R.i!=len(R.z)or X.size!=len(w):raise ValueError("actual complete canonical reset checkpoint")
        return X
    def old_size(self):
        M=decode_model(self.cp);return self.size-_size(self.cp)+_size(M.old)
    def incremental_bytes(self):return self.size-self.old_size()
    def reader(self,old_limits,latent_limits,*,retained_checkpoint=False):
        M=decode_model(self.cp);O=_extent(M,self.fields,self.state)
        # Conservative actual checkpoint blob residency during restore:
        # complete outer wire may still be held by caller, plus parsed
        # payload fields. No duplicate JIS/RGT byte construction.
        retained=self.size+len(self.cp)+len(self.ppm)+len(self.role)
        P,A=_parts(O,self.fields,self.ppm,self.role,old_limits,retained)
        # Actual old component constructors accept external payload
        # admission. Preserve it through their internal L.at(...) calls,
        # not just the preparatory parser's temporary residency.
        ext=len(O.wire())-len(O.old)+retained
        if O.old==O.jml:B=LocalReader(O.jml,old_limits,committed=A,ppm=P,fields=self.fields,external=ext)
        else:B=FixedModel.read(O.old).reader(old_limits,committed=A,ppm=P,fields=self.fields,state=self.state,external=ext)
        G=GlobalReader(O,old_limits,old=B,extension_bound=True)
        R=None
        try:
            if isinstance(M,LCP.Model):R=LCP.reader(self.cp,old_limits,latent_limits,old=G,owner_certified_boundary=True)
            elif isinstance(M,LK.Model):R=LK.reader(self.cp,old_limits,latent_limits,old=G,owner_certified_boundary=True)
            else:R=LSP.Reader(self.cp,old_limits,latent_limits,old=G,owner_certified_boundary=True)
            if not retained_checkpoint:OLD.adjust_external(G,-retained)
            return R
        except BaseException:
            if R is not None:R.close()
            else:G.close()
            raise

def snapshot(R):
    """Actual full causal latent Reader at independently observed
    reset boundary. Verify no hidden/pending stack or public key
    state is discarded. Encode old payload directly once, no duplicate
    RGT0 wrapper reconstruction."""
    if not isinstance(R,LSP.Reader)or not R.valid or not R.E.valid or not R.E.state.valid:raise ValueError("actual complete valid latent reader")
    M=decode_model(R.cp);O=Global.read(M.old)
    if not isinstance(R.old,GlobalReader)or OLD.identity(R.old)!=M.old or R.M.wire()!=R.cp:raise ValueError("actual same strongest old/global model")
    G=R.old;G._check();C=R.E.clock;n=G.B.R.fields
    if G.offset or C.fields!=n or C.offset or C.pos or C.recent or C.buf or C.history or R.phase!=n%2:raise ValueError("actual completed reset-only public clock")
    state=None if O.old==O.jml else G.old.snapshot();_extent(M,n,state)
    S=R.E.state
    if len(S.frames)!=1 or S.frames[0].type!=M.initial:raise ValueError("actual initial latent root after reset")
    f=S.frames[0];z=sum(v for i,v in M.prior.terms);p=tuple((i,(F(v,z),F(v,z)))for i,v in M.prior.terms)
    if f.marginal!=p or getattr(f,"link",None)is not None or R.E.detached_mass!=R.E.A.one:raise ValueError("actual initial reset posterior")
    proxy=getattr(R.E,"proxy",None)
    if isinstance(M,LCP.Model):
        if proxy is None or not proxy.valid or proxy.fields!=n or not proxy.key.valid or not proxy.content.valid or proxy.key.keys!=[None]or proxy.key.lookup or proxy.content.keys!=[0]:raise ValueError("actual reset public content and key metadata")
    elif isinstance(M,LK.Model):
        if proxy is None or proxy.fields!=n or not proxy.S.valid or proxy.S.keys!=[None]or proxy.S.lookup:raise ValueError("actual reset public key metadata")
    P=G.P;L=G.L
    # PPM wire output includes fixed native record array and canonical
    # header. Charge actual transient output bytes before serialization.
    h=len(u(P.used))+len(u(P.n))+len(u(P.dropped))+_size(P.h)+12*P.used
    L.check(1,3*h,"actual latent snapshot PPM payload preadmission");p=P.wire()
    if len(p)!=h:raise ArithmeticError("actual PPM snapshot extent")
    ext=L.resident
    try:
        L.at(ext+len(p));r=role_state_wire(G.B.R.M,L)
    finally:L.resident=ext
    return Checkpoint(R.cp,n,state,p,r)

def restore(w,old_limits,latent_limits,*,retained_checkpoint=False):
    return Checkpoint.read(w,old_limits).reader(old_limits,latent_limits,retained_checkpoint=retained_checkpoint)

