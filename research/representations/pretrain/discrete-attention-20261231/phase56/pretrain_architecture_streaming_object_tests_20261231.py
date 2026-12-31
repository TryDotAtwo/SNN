from pretrain_architecture_streaming_object_20261231 import *

import random,itertools,time
t0=time.perf_counter();K=0
def model(persist,keep=(3,2),C=1,name=(2,1,1),prior=(3,1),pays=((2,2,0),(0,2,2)),nh=2,ph=(1,3)):
    return LRP((0,1),2,C,2,persist,(1,2,1,3),(1,)*C,name,prior,pays,nh,ph,keep)
for m in (model(True),model(False),model(True,keep=(0,4)),model(False,keep=(4,0)),model(True,name=(4,0,0),nh=4,ph=(4,4)),model(False,prior=(0,4),nh=1)):
    assert LRP.unpack(m.pack()).pack()==m.pack()
    for l in range(5):
        for seq in itertools.product(range(2),repeat=l):
            w=bytes(seq);b=[F(1,3) if i%2 else F(1,5) for i in range(l)]
            a=plain(m,w,b,True);z=lazy_one(m,w,b,True)
            assert a["mass"]==z["mass"],(m.persistent,w,a,z)
            assert a.get("moments",{})==z.get("moments",{}),(m.persistent,w,a,z)
            K+=1
print('comparisons',K,'wall',time.perf_counter()-t0)

from pretrain_architecture_streaming_object_tensor_20261231 import *

import itertools,time
t0=time.perf_counter();K=0;merges=0
def model(persist,C,keep=(3,2),name=(2,1,1),prior=(3,1),pays=((2,2,0),(0,2,2)),nh=2,ph=(1,3)):
    return LRP((0,1),2,C,2,persist,(1,2,1,3),(1,)*C,name,prior,pays,nh,ph,keep)
for m in (model(True,0),model(True,1),model(False,1),model(True,2),model(False,2),model(True,3),model(True,2,keep=(0,4)),model(False,2,keep=(4,0)),model(True,2,name=(4,0,0),nh=4,ph=(4,4)),model(False,2,prior=(0,4),nh=1)):
    for l in range(5):
        for seq in itertools.product(range(2),repeat=l):
            w=bytes(seq);b=[F(1,3) if i%2 else F(1,5) for i in range(l)]
            a=plain(m,w,b,True);z=factored(m,w,b,True)
            assert a["mass"]==z["mass"],(m.persistent,m.C,w,a,z)
            assert a.get("moments",{})==z.get("moments",{}),(m.persistent,m.C,w,a,z)
            K+=1;merges+=z.get('merges',0)
print('comparisons',K,'merges',merges,'wall',time.perf_counter()-t0)

from pretrain_architecture_streaming_object_index_20261231 import build_index

from itertools import product
m=LRP((0,1),2,2,2,True,(1,2,1,3),(1,1),(2,2,0),(1,3),((3,1,0),(1,3,0)),2,(1,3),(3,2))
for n in range(5):
    z=F(0)
    for seq in product(range(2),repeat=n):
        w=bytes(seq);base=[F(1,3) if x==0 else F(2,3) for x in w]
        z+=factored(m,w,base,index=build_index(w) if n else None)['mass']
    assert z==1,(n,z)
m.C=1;m.address=(1,)
w=b'\0\1\0\1\0'
idx=build_index(w)
a=lazy_one(m,w,moments=True,index=idx)
q=factored(m,w,moments=True,index=idx)
assert a['mass']==q['mass'] and a['moments']==q['moments']
assert lazy_one(m,w,index=idx,max_incidence=0)['status']=='unresolved_cap'
assert lazy_one(m,w,index=idx,max_cells=0)['status']=='unresolved_cap'
assert factored(m,w,index=idx,max_work=0)['status']=='unresolved_cap'
print("5 length normalization + production adapter/moments + 3 caps PASS")
