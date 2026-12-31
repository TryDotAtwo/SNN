"""One actual manufactured source-ABI preflight group, exact frozen wire control."""
from multiworld_role_learner import read
from multiworld_role_deploy import load,pack
from fractions import Fraction as Q
from pathlib import Path
import sys,json,time,hashlib
if __name__=='__main__':
 t=time.perf_counter();D=read(sys.argv[1]);prefix=sys.argv[2];base=Path(prefix+'_base.bin').read_bytes();g,q,W=D[0];R=[]
 for arm in sys.argv[3:]:
  module=Path(prefix+'_'+arm+'.bin').read_bytes();cp=pack(base,module);M=load(cp);Path(prefix+'_'+arm+'_full.bin').write_bytes(cp);checks=0
  for T,y in W[:1]:
   P,b=M.distribution(q,T);assert sum(P.values())+b==1;pred=M.predict(q,T);assert M.probability(q,T,pred)>0
   # Check full 257 conditional probabilities at empty prefix and actual first
   # raw output prefix; valid complete law even for unknown strings.
   for x in {b'',y[:1]}:
    z=M.prefix(q,T,x);v=M.next(q,T,x);assert sum(v)==1;assert v[256]*z==M.probability(q,T,x)
    for c in range(256):assert v[c]*z==M.prefix(q,T,x+bytes([c]));checks+=1
  J=M.joint_probability(q,W);assert 0<J<=1;R.append(dict(arm=arm,cp_len=len(cp),cp_sha=hashlib.sha256(cp).hexdigest(),exact_branch_checks=checks,positive_joint=True))
 out=dict(scope='one previously authorized small FIT preflight group, no reserved data or fitted accuracy claim',arms=R,seconds=time.perf_counter()-t);Path(prefix+'_deploy_check.json').write_text(json.dumps(out,indent=2));print(out)
