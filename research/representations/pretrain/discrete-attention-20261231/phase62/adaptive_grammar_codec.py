"""AWG1: compact learned type sequence grammar that inherits the exact
conditional raw emission law of any causal base. No histogram tickets."""
from dataclasses import dataclass
from math import gcd
from functools import reduce
from binary_composition_learning import uv,readuv
from weighted_composition_chart import Weighted
from weighted_grammar_codec import RawGrammar,compile_table
@dataclass
class AdaptiveGrammar:
 W:Weighted
 types:tuple
 lengths:dict
 gate:tuple
 def pack(self):
    C=len(self.W.model.symbols);assert len(self.types)==256 and set(self.types)==set(range(C))
    w=self.W.wire();width=(C-1).bit_length();v=sum(x<<(width*i)for i,x in enumerate(self.types))
    a,b=self.gate;g=gcd(a,b);assert a>0 and b>0;h=reduce(gcd,self.lengths.values());assert min(self.lengths)>0 and min(self.lengths.values())>0
    return b'AWG1'+uv(len(w))+w+v.to_bytes((256*width+7)//8,'little')+uv(len(self.lengths))+b''.join(uv(k)+uv(n//h)for k,n in sorted(self.lengths.items()))+uv(a//g)+uv(b//g)
 @classmethod
 def read(cls,z):
    assert z[:4]==b'AWG1';n,p=readuv(z,4);W=Weighted.read(z[p:p+n]);p+=n;C=len(W.model.symbols);width=(C-1).bit_length();n=(256*width+7)//8
    v=int.from_bytes(z[p:p+n],'little');p+=n;T=tuple((v>>(i*width))&((1<<width)-1)for i in range(256));n,p=readuv(z,p);L={}
    for _ in range(n):k,p=readuv(z,p);x,p=readuv(z,p);assert k not in L;L[k]=x
    a,p=readuv(z,p);b,p=readuv(z,p);A=cls(W,T,L,(a,b));assert p==len(z)and A.pack()==z;return A
 def compile(self,cap):
    A=AdaptiveGrammar.read(self.pack());return compile_table(RawGrammar(A.W,A.types,(1,)*256,A.lengths,A.gate),cap)
