from phase100_neutral_lift import *
from phase88_frozen_context import wire as fngwire
from phase89_smoothing import cpwire
from itertools import product
from fractions import Fraction as F
from math import ldexp
def ep(x):m,e=x;return m*F(2)**e
def controls():
 base=cpwire(fngwire({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1))
 M=NativeLift('./libneutral_lift_native.so',base,2**28,60.)
 n=0
 for tickets,den,words,effective in [((0,1),1,{},False),((0,2,3,5),1,{},False),((0,4,0,1),4,{b'aba':2,b'baa':7},False),((0,3,7,1),2,{b'a':1,b'ab':3,b'aba':6,b'baa':8},False),((0,1,0,0),2,{b'ab':3,b'aba':6,b'baa':8},True),((0,3,0,1),4,{b'a':1,b'ab':3,b'aba':6},True)]:
  cp=wire(base,tickets,den,words,effective)
  for k in range(6):
   for seq in product(b'ab',repeat=k):
    raw=bytes(seq)
    for off in {(0,k),(0,k//2,k)}:
     e=exact(cp,raw,off);s=M.score(cp,raw,off,10.);lo,hi=map(ep,s['relative']);assert lo<=e<=hi,(e,s);l,h=map(ep,s['paid']);assert l<=e*F(2)**(-8*(len(cp)-len(base)))<=h;n+=1
     if not words:assert e==1
 M.close();print('neutral lift exact checks',n)
if __name__=='__main__':controls()
