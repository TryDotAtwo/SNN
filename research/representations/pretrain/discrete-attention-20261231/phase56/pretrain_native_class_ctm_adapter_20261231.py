"""Adapter for training agent's frozen static CTM1 exact bit model.
Uses declared snapshot state reconstructed from causal prefix only.
No duplicated base fit or adaptive CTW odds."""
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_class_prefix_base_20261231 as P

class Bits:
    """Immutable MSB-first zero-copy raw bit view."""
    def __init__(self,w):self.raw=bytes(w)
    def __len__(self):return 8*len(self.raw)
    def __getitem__(self,t):
        if isinstance(t,slice):
            a,b,c=t.indices(len(self));return tuple(self[i] for i in range(a,b,c))
        if t<0:t+=len(self)
        if not 0<=t<len(self):raise IndexError(t)
        return self.raw[t//8]>>(7-t%8)&1

class CTM1Mass:
    """Static exact base class probabilities. Existing Model.mask_mass
    is reused rather than reimplementing CTW. Complement covers choose
    fewer mixed-prefix queries; context cache keyed actual (h,n,phase).
    """
    def __init__(self,model,docs,*,mode='byte',cache_records=None):
        if mode not in ('byte','bit'):raise ValueError('raw symbolization')
        if cache_records is not None and (type(cache_records)is not int or cache_records<0):raise ValueError('cache cap')
        self.model=model;self.raw=tuple(map(bytes,docs));self.mode=mode;self.A=tuple(range(256 if mode=='byte' else 2))
        self.docs=self.raw if mode=='byte' else tuple(Bits(w) for w in self.raw);self.D=model.maxdepth;self.mask=(1<<self.D)-1
        self.cap=cache_records;self.cache={};self.plans={};self.requests=0;self.hits=0;self.mass_calls=0;self.snapshot_bytes=0;self.seconds=0
    def snapshot(self,d,t):
        w=self.raw[d];k=t*(8 if self.mode=='byte' else 1)
        if not 0<=k<=8*len(w):raise ValueError('causal position')
        # Bits before k only; final partial byte's unobserved low bits
        # removed before state is returned. No future target condition.
        a=max(0,k-self.D)//8;b=(k+7)//8;s=w[a:b];self.snapshot_bytes+=len(s)
        h=(int.from_bytes(s,'big')>>(8*b-k))&self.mask
        return h,min(self.D+1,k),k%8
    def __call__(self,d,t,mask):
        z=perf_counter();self.requests+=1;A=len(self.A)
        if not 0<=mask<1<<A:raise ValueError('class mask')
        if mask==(1<<A)-1:return F(1)
        if not mask:return F(0)
        k=self.snapshot(d,t);key=k,mask
        if key in self.cache:self.hits+=1;return self.cache[key]
        self.model.restore(k);self.mass_calls+=1
        if self.mode=='bit':
            if mask==1:q=self.model.predict_bit(0)
            elif mask==2:q=self.model.predict_bit(1)
            else:raise ArithmeticError('bit mask')
        else:
            if mask not in self.plans:self.plans[mask]=P.Cover(mask,8)
            p=self.plans[mask]
            if p.complement:q=1-self.model.mask_mass(((1<<256)-1)^mask)
            else:q=self.model.mask_mass(mask)
        if self.cap is None or len(self.cache)<self.cap:self.cache[key]=q
        self.seconds+=perf_counter()-z
        return q
    def report(self):return dict(mode=self.mode,base_depth_bits=self.D,requests=self.requests,context_mask_hits=self.hits,
        actual_base_mass_calls=self.mass_calls,cached_context_masks=len(self.cache),snapshot_source_bytes=self.snapshot_bytes,
        mask_plans=tuple(p.report() for p in self.plans.values()),seconds=self.seconds)
