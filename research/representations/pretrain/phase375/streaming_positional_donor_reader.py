"""Same actual LDP1/LPT1 reader with streaming STM execution injected.

Historical positional_donor_reader remains unchanged. Only the
derived old span prefix implementation differs; exact decoded CP,
outer age histogram/direct parity, old state and trained wire same.
Source-only. Root owns one matched actual verification if needed.
"""
from fractions import Fraction as F
from causal_native_package import Reader as Code,finish
from positional_donor_model import Model,Guard
from local_donor_joint_reader import Model as LDJ
from shared_template_span_reader import Model as STM
from positional_donor_reader import Reader as Position
from streaming_template_span_reader import Reader as StreamingSTM

class Reader(Position):
    def __init__(self,M,L,old=None,*,history_mode="auto",cache_bytes=None,stm_route="auto"):
        if not isinstance(M,Model):raise ValueError("actual decoded LDP1")
        if old is None:
            base=LDJ.read(M.old);old=StreamingSTM(STM.read(base.old),L,route=stm_route)
        if not isinstance(old,StreamingSTM):raise ValueError("actual same-law streaming STM injection")
        super().__init__(M,L,old,history_mode=history_mode,cache_bytes=cache_bytes)
    @classmethod
    def restore(cls,w,L,*,history_mode="auto",cache_bytes=None,stm_route="auto"):
        R=Code(w)
        if R.raw(4)!=b"LPT1":raise ValueError("actual LPT1")
        o=R.blob();g=Guard(R.raw(1)[0],R.uint());rate=F(R.uint(),R.uint())
        P=Code(o)
        if P.raw(4)!=b"LJT1":raise ValueError("actual same underlying LJT1")
        s=P.blob();rates=tuple(F(P.uint(),P.uint())for _ in range(2))
        old=StreamingSTM.restore(s,L,route=stm_route);base=LDJ(old.M.wire(),rates);finish(P,base.trained(s))
        M=Model(base.wire(),g,rate);finish(R,M.trained(o))
        return cls(M,L,old,history_mode=history_mode,cache_bytes=cache_bytes,stm_route=stm_route)
    def receipt(self):
        q=super().receipt();q["stm_execution"]=self.old.receipt();return q

