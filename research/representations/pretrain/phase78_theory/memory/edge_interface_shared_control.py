"""Code-price-only delta: shared A/B row pool competes in ordinary
neutral compile. Exact numeric relation verified, no raw replay."""
from fractions import Fraction as F
from time import perf_counter
import json
from hashlib import sha256
from phase75_sync_grammar import Rule,Model
from phase75_sync_inside import WeightedModel
from phase75_root_type_guard import GuardedModel
from edge_interface_kernel import slot_order,relation_from_guard
from edge_interface_deploy import compile_guard
from edge_interface_train import SharedEdgeModel
def run():
    t=perf_counter();R=tuple(sorted((Rule((b"x",),(b"a",)),Rule((b"x",),(b"b",)),Rule((b"xx",),(b"c",)),
       Rule((b"(",0,b")"),(0,0)),Rule((b"[",0,1,2,b"]"),(2,b"|",0,1,2)),Rule((b"{",*range(7),b"}"),(6,b".",0,3,6))),key=Rule.wire))
    n=len(R);M=WeightedModel(Model(b'UNIFORM257',b'\n',tuple(r.wire()for r in R),(1,1)),tuple(1+(j%2)for j in range(n)))
    S=slot_order(tuple(r.arity for r in R));D={s:tuple(j for j in range(n)if j%3==1-(i%2))for i,s in enumerate(S)};G=GuardedModel(M,D)
    Z,w,stats=compile_guard(G,max_entries=len(S)*n)
    assert isinstance(Z,SharedEdgeModel)and w==Z.wire()
    A=SharedEdgeModel.read(w);assert A.wire()==w
    A.factor().net.check(relation_from_guard(G))
    print(json.dumps(dict(selected=stats['selected'],bytes=len(w),sha256=sha256(w).hexdigest(),latent_lanes=A.S.k+1,groups=A.S.groups,
      full_legacy_bytes=len(G.wire()),compiler=stats,checks=3,seconds=perf_counter()-t),default=str))
if __name__=='__main__':run()
