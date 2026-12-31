from pretrain_architecture_csf_precision_20261231 import *
from pathlib import Path
from json import dumps
cp=Path('causal_squared_source_model.bin').read_bytes();G=csf_graph(cp);q=G['q'];P=tuple([0,1,2,3,4,4,2,1,5,6,6]);T=quotient(G['F'],P);E=envelope(G['p'],P)
# Select a model width budget of 64 actual bytes as a resource example,
# from the already measured full Pareto frontier. No old raw eval.
C=[]
for tag,V,layout in emission_layouts(E):
    X=[row_options(a,64)[0]for a in V];C.extend((z,d,w,D,layout)for z,d,w,D in threshold_front(X,64,header(T,q)+tag))
z,d,w,D,layout=min(C,key=lambda x:(-x[1],x[0],x[2]))
assert z==64 and d==F(99441,99584)
r=dict(wire=w,partition=P,d=d,bits=3);E=effect_cover(G,r)
domain=tuple(sorted(set(s[0]for s in G['S'])));A=[]
for h,p in (('435131060701020001020304040002010506062301050094e30185020270c464ca0187060225770c58cc018a0412e4d4d04301a38b01c8aee18343ded92e018a040016442e0f',tuple([0,1,2,3,4,4,2,1,5,6,6])),('43513106090102000102030405000201060708008701060025395c0185020270c464ca0187060225770c58cc018a0412e4d4d043018601171413af018501163decac018a040016442e0f',tuple([0,1,2,3,4,5,2,1,6,7,8])),(w.hex(),P)):
    b=bytes.fromhex(h);lab=public_read_map(p,tuple(s[0]for s in G['S']));assert lab is not None
    c=pack_public_observer(b,lab,domain);F0,Q,u=decode_public_observer(c,domain)
    assert all(u[p[s]]==v[0]for s,v in enumerate(G['S']))
    A.append(dict(bytes=len(c),base_bytes=len(b),wire=c.hex(),label_map=u))
def js(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,bytes):return x.hex()
    raise TypeError(type(x))
print(dumps(dict(mixed64=dict(bytes=z,d=d,wire=w.hex(),denominators=D,layout=layout,effect=E),public_read_checkpoints=A),default=js))
