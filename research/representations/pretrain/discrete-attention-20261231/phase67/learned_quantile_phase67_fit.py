from pathlib import Path
import json
from learned_quantile_shared import share
from learned_quantile_encoding import Model
m=Model.read(Path('learned_quantile_phase66_best.bin').read_bytes());r=json.load(open('learned_constraint_phase66_private.json'));R=[(tuple(q),y)for q,y in r['profiles']];S,j=share(m,R);j['old_bytes']=len(m.wire());j['profiles']=len(R);assert S and len(S[0].wire())<len(m.wire());j['chosen']=dict(p=str(S[0].p),upper_a=S[0].upper_a,upper_b=S[0].upper_b,w=str(S[0].w),bias=str(S[0].bias),bytes=len(S[0].wire()));Path('learned_quantile_phase67.bin').write_bytes(S[0].wire());Path('learned_quantile_phase67_result.json').write_text(json.dumps(j,indent=2));print(j)
