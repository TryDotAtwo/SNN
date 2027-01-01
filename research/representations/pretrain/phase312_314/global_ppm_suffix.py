"""Correction-free empirical suffix-depth mixture sharing actual PPM state.

Distinct from RSP1 local-field byte+STOP counts. Here every active
expert is the empirical byte distribution of an actual stored global
PPM context row, without exclusion or escape; STOP has mass zero.
Empty/unavailable rows return the exact strongest old law. All old
shadows commit once and remain byte-identical to the old checkpoint.
"""
from shared_ppm_suffix import Model as SuffixModel,Reader as SuffixReader
from causal_native_package import u,blob,Reader as Code,finish
from raw_graph_checkpoint import create_old,inner_old
from phase202_input_trained_state import encode as old_encode,decode as old_decode
from role_capture_local import LocalReader
from role_capture_state import role_state_wire
from jmr_online import Refused
from raw_graph_language import STOP

class Model(SuffixModel):
    def wire(self):return b"RSG1"+blob(self.old)+u(self.prior)+u(len(self.experts))+b"".join(u(d)+u(t)for d,t in self.experts)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RSG1":raise ValueError("actual global stored PPM control CP")
        M=cls(R.blob(),R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())))
        finish(R,M.wire());return M

class NoState:
    def __init__(self,M,L):self.M=M;self.L=L;self.named=0
    def before(self,P,offset,y):return ()
    def after(self,P,A,y):pass
    def receipt(self):return dict(extra_state_bytes=0,scope="actual stored global PPM rows shared, no new mutable state")

class Reader(SuffixReader):
    def __init__(self,M,L,*,old=None,extension_bound=False):
        if not isinstance(M,Model):raise ValueError("actual same global stored PPM control")
        super().__init__(M,L,old=old,X=NoState(M,L),extension_bound=extension_bound)
    def _rows(self,y=None):
        self._check();P=self.P;path=P.path();A=[]
        for d,t in self.M.experts:
            if d>=len(path):A.append((t,None,0));continue
            p=path[d];j=P.rec(p)[1];n=h=0;D={}if y is None else None
            # Always sum actual raw count entries: the owner's stored
            # total can wrap and is irrelevant to this exact law.
            while j:
                self.L.check(1,0 if D is None else 24*len(D),"actual empirical global suffix raw count")
                e,c,a=P.rec(j);n+=c
                if D is not None:D[a]=c
                elif a==y:h=c
                j=e
            A.append((t,D if D is not None else h,n))
        self.L.check(0,sum(32+(24*len(x)if isinstance(x,dict)else 0)for t,x,n in A),"actual global suffix row packet")
        return tuple(A)
    def snapshot(self):
        self._check()
        if self.offset:raise ValueError("actual complete STOP boundary")
        n=self.B.R.fields;s=None if isinstance(self.old,LocalReader)else self.old.snapshot()
        return trained_wire(self.M,n,self.P.wire(),role_state_wire(self.B.R.M,self.L),s)
    @classmethod
    def restore(cls,w,L):
        R=Code(w)
        if R.raw(4)!=b"RGT0":raise ValueError("actual trained global suffix state")
        M=Model.read(R.blob());n=R.uint();s=None if M.old==M.jml else R.uint();p,r=R.blob(),R.blob()
        finish(R,trained_wire(M,n,p,r,s));cp,n0,P,A,RC=old_decode(old_encode(M.jml,p,r,n),L)
        if cp!=M.jml or n0!=n or RC is not LocalReader:raise ValueError("actual shared old continuation")
        B=create_old(M,L,committed=A,ppm=P,fields=n,state=s)
        return cls(M,L,old=B,extension_bound=True)

def trained_wire(M,n,p,r,state=None):
    if not isinstance(M,Model)or type(n)is not int or n<0:raise ValueError("actual complete global suffix state")
    if M.old==M.jml:
        if state is not None:raise ValueError("actual pure old context")
        a=b""
    else:a=u(state)
    return b"RGT0"+blob(M.wire())+u(n)+a+blob(p)+blob(r)
