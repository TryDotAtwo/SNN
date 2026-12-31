from semantic_online_generation import *
class OnlineBarrier(OnlineGen):
 def __init__(self,*a,**k):
  super().__init__(*a,**k);f=self.lib.semgen_observe_barrier;f.restype=C.c_int;f.argtypes=[Z,C.c_uint,C.c_int,C.c_int,Z]
 def observe(self,c,hit=False):a=R();self.call('semgen_observe_barrier',c,int(bool(hit)),0,C.byref(a));return a.pair()
