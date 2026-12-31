"""Reconstruct selected source-only CP without repeating feature search/evaluation."""
import json,pathlib,hashlib,time
from causal_squared_features import *
from causal_feature_state import State
from itertools import product
r=json.loads(pathlib.Path('causal_squared_features_result.json').read_text())
D=[x+(3,4+(x.count(1)&1))for n in range(8)for x in product((1,2),repeat=n)]
M=base_fit(events(D),6,r['base_order']);W={}
for z in r['rounds']:
 u,h,m=z['f'];f=(tuple(u),tuple(h),m);y=z['y'];w=z['w']
 if w:W[f,y]=w
 else:W.pop((f,y),None)
G=M,6,W;b=wire(*G);assert len(b)==r['wire'];H=read(b);assert wire(*H)==b
p=likelihood(*H,events(D));assert abs((-math.log2(p.numerator)+math.log2(p.denominator))-r['train_nll'])<1e-9
pathlib.Path('causal_squared_source_model.bin').write_bytes(b)
# Exact STOP lower from selected bounded feature representation and finite base.
assert all(f[2]in(1,2,3)for f,y in W)
q0=min(F(C.get(0,0)+1,sum(C.values())+6)for C in [*M[1].values(),M[2]])
bounds={i:sum(abs(w)for (f,y),w in W.items()if y==i)for i in range(6)}
Smax=sum(b*b for b in bounds.values())
# Complementary observed gates are disjoint semantically, check exact max S=1.
assert set(W)=={(((1,),(3,),1),5),(((1,),(3,),3),4)}
floor=q0/2
# Separate source-only implementation check, no labels/heldout score.
x=tuple((1,2,1,3,2,1,2,3)*256);s=State(H);t=time.perf_counter();C=[]
for a in x:C.append(s.probs());s.push(a)
C.append(s.probs());tc=time.perf_counter()-t
t=time.perf_counter();Z=[predict(H,x[:i])for i in range(len(x)+1)];tf=time.perf_counter()-t
assert C==Z
print(json.dumps(dict(checkpoint_bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),logical_state=s.logical_bits(),base_stop_min=str(q0),stop_floor=str(floor),expected_length_upper=str(1/floor),comparisons=len(C),compiled_seconds=tc,direct_recompute_seconds=tf,features=[(f,y,w)for (f,y),w in W.items()],scope='source-only frozen model and implementation check, no repeated heldout scoring')))
