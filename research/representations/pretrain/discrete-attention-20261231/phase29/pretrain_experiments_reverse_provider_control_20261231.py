"""Independent bounded-fallback and forward-direction reference checks."""
import sys,json,dataclasses
from pathlib import Path
from fractions import Fraction as F
import reverse_provider as R
p=Path('/tmp/asta_jointcg.b4c1uA');sys.path.insert(0,str(p));import joint_native as J
_,v=J.unpack((p/'joint.bin').read_bytes());M=J.Offers(v,J.ROOT).M;N=M.F
a,b=b'12.5',b'4';S=[b'',b'1',b'23',b'.0',b'X']
manager=R.Manager(1);key=('direct',N.wire_sha256,a,b)
for x in S:
 z=manager.call(key,'direct',lambda cap:R.direct(N,a,b,cap),lambda x:N.atom_prefix(a,b,x),x)
 assert z==N.atom_prefix(a,b,x)
assert not manager.G and len(manager.blocked)==1 and manager.stats['fallback_calls']==len(S)-1
# Same learned probabilities, forward direction control only, not an altered
# checkpoint experiment/fit. Actual frozen model has reversal orientation.
Fwd=dataclasses.replace(N,orientation=N.orientation&~4)
g=R.direct(Fwd,a,b,492293);n=R.check_atom(g,lambda x:Fwd.atom_prefix(a,b,x),S)
print(json.dumps(dict(fallback_observations=len(S),fallback_nonempty_calls=manager.stats['fallback_calls'],rejected=manager.result(),forward_exact_checks=n)))
