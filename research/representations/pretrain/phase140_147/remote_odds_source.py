"""Actual source-only adapter on a full independently decoded ROP score.
Only private rate IDs are retained; old q group law comes from previous
proper BOP source, so no repeated old DGR probability observation.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,mmap,os,sys
from predictive_state_operations import Refused,ticks
from phase131_dgr_frozen_ledger import source_identity
from phase134_role_bound import sha
from role_old_law import old_definition
from group_odds_old_law import corrected_mass,ratio_bounds
from remote_odds_native import rate_bank
class Source:
    def __init__(self,S,cp,root):
        D=old_definition(cp);M=D.model
        if D.kind!='rop' or S.old_cp!=M.old or S.definition.base_cp!=D.base_cp or S.mask!=M.mask:raise ValueError('actual nested remote old/source base')
        O=tuple(S.O);raw=S.tape.raw;J=json.loads(Path(root).with_suffix('.json').read_text());R=J['result'];K=R['result'];N=len(raw)
        if not R['complete'] or J['source']!=source_identity(raw,O)or J['cp_sha256']!=sha(cp)or J['cp_bytes']!=len(cp)or K['cp_sha256']!=sha(cp)or K['old_cp_sha256']!=sha(M.old)or R['bits']!=S.bits or R['old_observer_replays']!=0:raise ValueError('actual verified complete source-bound ROP score')
        rates=rate_bank(M);Z=R['native'];width=Z['id_width'];q=J['rate_ids']
        if sys.byteorder!='little'or width not in(1,2,4)or len(rates)!=Z['rate_count']or Z['id_written']!=N or q['bytes']!=width*N or Z['visited']!=N or Z['docs']!=len(O)-1 or Z['requested']!=N:raise ValueError('actual complete canonical rate ID extent')
        self.S=S;self.definition=D;self.old_cp=cp;self.M=D.public;self.tape=S.tape;self.raw=S.raw;self.O=O;self.N=N;self.bits=S.bits;self.scale=1<<self.bits;self.W=S.W;self.phys=S.phys;self.fixed=S.fixed;self.mask=M.mask;self.rates=rates;self.m=None;self.ids=None;self._closed=False
        self.max_extra=0
        for r in rates:
            a,b=ticks(r,self.bits);self.max_extra=max(self.max_extra,b,-a)
        self.raw_upper=S.raw_upper+N*self.max_extra
        try:
            with open(str(root)+'.ids.private.bin','rb')as f:
                if os.fstat(f.fileno()).st_size!=q['bytes']or hashlib.file_digest(f,'sha256').hexdigest()!=q['sha256']:raise ValueError('actual immutable decoded rate ID packet')
                self.m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
            self.ids=memoryview(self.m).cast({1:'B',2:'H',4:'I'}[width]).toreadonly()
            import numpy as np
            X=np.frombuffer(self.ids,dtype={1:'u1',2:'<u2',4:'<u4'}[width])
            if len(X) and int(X.max())>=len(rates):
                del X
                raise ValueError('actual canonical packed rate ID range')
            counts=np.bincount(X,minlength=len(rates));actual=tuple(int(x)for x in counts);del X,counts
            if actual!=tuple(int(x[0])for x in K['rate_counts']) or sum(actual)!=N:raise ValueError('actual canonical rate ID counts')
        except BaseException:self.close();raise
    def check(self):
        if self._closed:raise RuntimeError('actual remote corrected source closed')
    def locate(self,t):self.check();return self.S.locate(t)
    def event(self,t):self.check();return self.S.event(t)
    def rate(self,t):
        self.check()
        if type(t)is not int or not 0<=t<self.N:raise IndexError(t)
        return self.rates[self.ids[t]]
    def group_mass(self,t,mask=None):
        if mask is not None and mask!=self.mask:raise Refused('actual different set needs joint old masses')
        return corrected_mass(self.S.group_mass(t,self.mask),self.rate(t))
    def interval(self,d,i):
        self.check()
        if type(d)is not int or type(i)is not int or not 0<=d<len(self.raw)or not 0<=i<len(self.raw[d]):raise IndexError('actual remote corrected target')
        t=self.O[d]+i;a,b=self.S.interval(d,i);r=self.rate(t)
        if r==1:return a,b
        x,z=ratio_bounds(self.S.group_mass(t,self.mask),r,bool(self.mask>>self.raw[d][i]&1))
        return a*x,min(F(1),b*z)
    def upper(self,d,i,j):
        self.check()
        if not 0<=i<=j<=len(self.raw[d]):raise IndexError('actual remote corrected range')
        return self.S.upper(d,i,j)+(j-i)*self.max_extra
    def close(self):
        if self.ids is not None:self.ids.release();self.ids=None
        if self.m is not None:self.m.close();self.m=None
        self._closed=True
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
