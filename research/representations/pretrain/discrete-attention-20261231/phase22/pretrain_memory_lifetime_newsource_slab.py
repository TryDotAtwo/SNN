"""One physically capped object store; 324 serialized working bytes plus control state. All causal.
Common role/register/parser/last-owner/lexical and byte-probability state are separate, not charged as slab.
For first-lock, refreshing its resident key is permitted. Reservoir never claims a tombstone early.
"""
class Slab:
 def __init__(self,mode,sites,rng):
  assert mode in ('off','renew','ticket','lock','reservoir')
  self.mode=mode;self.sites=dict(sites);self.ids={v:i for i,v in enumerate(sites)}
  if len(sites)>256:raise ValueError('role id')
  self.rng=rng;self.slot=bytearray(324);self.n=self.writes=self.rejected=0
 def __contains__(self,k):
  h,v=k;b=self.slot
  return bool(b[0] and b[1]==self.ids[v] and b[2]==len(h) and h==b[4:4+b[2]])
 def __getitem__(self,k):
  if k not in self:raise KeyError(k)
  b=self.slot;return bytes(b[164:164+b[3]])
 def __setitem__(self,k,x):
  h,v=k;b=self.slot;self.writes+=1;old=(k in self)
  if old:b[0]=0
  if max(len(h),len(x))>160:self.rejected+=1;return
  self.n+=1
  if self.mode=='off':return
  if self.mode=='lock' and b[0]:return
  if self.mode=='ticket' and b[0] and self.sites[v]<self.sites[self.v]:return
  if self.mode=='reservoir' and self.rng.randrange(self.n)!=0:return
  b[0]=1;b[1]=self.ids[v];b[2]=len(h);b[3]=len(x);b[4:4+len(h)]=h;b[164:164+len(x)]=x;self.v=v
