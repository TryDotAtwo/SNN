from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import json
from learned_quantile_encoding import learn
J=json.load(open('learned_constraint_phase66_result.json'));assert J['status']=='complete fixed point';R=json.load(open('learned_constraint_phase66_private.json'));rows=[(tuple(q),y)for q,y in R['profiles']];C=len(R['coordinate']);t=perf_counter();M,j=learn(C,rows,t+83.846);j['best']=[dict(bytes=len(m.wire()),p1=str(m.a.p),upper1=m.a.upper,p2=str(m.b.p),upper2=m.b.upper,w=str(m.w),bias=str(m.bias),cp=m.wire().hex())for m in M[:8]];Path('learned_quantile_phase66_result.json').write_text(json.dumps(j,indent=2));print(j,flush=True)
if M:Path('learned_quantile_phase66_best.bin').write_bytes(M[0].wire())
