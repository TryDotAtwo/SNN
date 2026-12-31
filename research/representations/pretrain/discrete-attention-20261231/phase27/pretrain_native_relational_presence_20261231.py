"""Exact packed presence quotient for candidate-birth generation.
Same one-latch candidate states as dense column scan, arbitrary feature map.
"""
import time,math
import numpy as np
import pretrain_native_relational_deploy_20261231 as R
class PackedPresence:
    def __init__(self,tape):
        self.tape=tape;self.n=len(tape.mat);self.bytes=(self.n+7)//8;self.full=(1<<self.n)-1
        # Reuse raw-column row incidence already compiled for sparse edits.
        self.masks=[]
        for rows in tape.inc:
            a=np.zeros(self.n,dtype=np.uint8);a[rows]=1
            self.masks.append(int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little'))
    def assignments(self,C):
        _,U,D,x=C;m=[0]*len(U)
        for j,b in enumerate(self.masks):m[int(x[j])]|=b
        return tuple((U[j],v) for j,v in enumerate(m) if v!=0 and v!=self.full)
    def vector(self,b):
        return np.unpackbits(np.frombuffer(b.to_bytes(self.bytes,'little'),dtype=np.uint8),bitorder='little')[:self.n].astype(np.int32)
    def dense(self,C):
        _,U,D,x=C;Q=x[self.tape.mat];z=[]
        for j,u in enumerate(U):
            v=np.any(Q==j,axis=1)
            if np.any(v) and not np.all(v):
                b=int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little');z.append((u,b))
        return tuple(z)
    def work_proxy(self,C):
        U=len(self.masks);V=len(C[1]);n,l=self.tape.mat.shape
        # Exact count dimensions, not claimed wall-time predictor.
        return dict(dense_bool_cells=V*n*l,packed_or_limbs_upper=U*((n+29)//30),raw_symbol_groups=U,feature_symbols=V)
def pool(tapes,candidates,key,packed):
    out={};calls=0;code=0
    for o,k,G in candidates:
        P=tapes[o];C=P.tape.compile(k,G)
        choices=P.assignments(C) if packed else P.dense(C)
        for K,A,v in [(1,{},0)]+[(2,{(0,u):1},x) for u,x in choices]:
            w=R.topowire(key,o,K,A,k,G);q=k,K,v
            if q not in out or len(w)<out[q][0]:out[q]=(len(w),o,G,K,A)
            calls+=1;code+=len(w)
    return out,dict(candidates=calls,generated_code_bytes=code)
