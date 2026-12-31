"""PRA1 exact integer deployment against any exact proper native background; trusted byte CP."""
from fractions import Fraction
import random
class PositionHead:
    def __init__(self,bg,packed,page=None):
        self.bg=bg;self.w=unpackpos(packed);self.P=page;self.reset()
    def reset(self):
        self.t=0;self.raw=bytearray();self.bits={};self.bg.reset()
    def prob(self,y):
        b=self.bg.law(y);q=b*(256-sum(self.w.values()))
        for (mode,d),z in self.w.items():
            if mode:
                n,p=divmod(self.t,d);num=self.bits.get((d,p,y),0)
                h=(num+b)/(1<<n)
            else:h=b if self.t<d else int(self.raw[-d]==y)
            q+=z*h
        return q/256
    def observe(self,y):
        for mode,d in self.w:
            if mode:
                n,p=divmod(self.t,d);k=(d,p,y);self.bits[k]=self.bits.get(k,0)|(1<<n)
        self.raw.append(y);self.bg.observe(y);self.t+=1
        if self.P is not None and self.t==self.P:self.reset()
    def sample(self,bg_draw,rand):
        """bg_draw samples CURRENT bg.dist exactly, without advancing it. rand.randrange(n) must be uniform."""
        ticket=rand.randrange(256)
        for (mode,d),n in sorted(self.w.items()):
            if ticket>=n:ticket-=n;continue
            if not mode:return bg_draw() if d>self.t else self.raw[-d]
            age=d
            while age<=self.t:
                if rand.randrange(2)==0:return self.raw[-age]
                age+=d
            return bg_draw()
        return bg_draw()
