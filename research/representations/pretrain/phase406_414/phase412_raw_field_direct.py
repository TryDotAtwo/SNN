"""Strong raw whole-field donor control without sentence grammar or
semantic output alphabet. Physical field clock from actual raw source,
proper old byte+STOP reserve, prior complete raw fields only. Unit
adaptive count row per actual phase; old b=0 control, full learned
state tariff. Exact directed full source field probability tape for
subsequent learned recurrent operator models.
"""
from pathlib import Path
from phase402_raw_observer_panel import fields,blob
from recovered_source_base import u,dy
from directed_source_score import ticks
from fractions import Fraction as F
from collections import Counter
import json,time,struct,pickle,hashlib,resource

def frontrow(C):
 a=sorted(C);b=u(len(a));old=b''
 for w in a:
  k=0
  for x,y in zip(old,w):
   if x!=y:break
   k+=1
  b+=u(k)+blob(w[k:])+u(C[w]);old=w
 return b

def main():
 t=time.monotonic();I=fields();K=max(map(len,I));oldcp=Path('phase411_ppm_cp.private.bin').read_bytes();meta=json.loads(Path('phase411_raw_sequence_ppm.json').read_text());h=tuple(F(*x)for x in meta['stop_hazards']);B=Path('phase411_ppm_byte.private.bin').read_bytes();pos=12;Y=[[]for _ in h];C=[Counter()for _ in h];N=[0]*K;S=1<<24;oldN=[[0,0]for _ in h];delta=[[0,0]for _ in h];tape=[]
 for f in I:
  for j,w in enumerate(f):
   p=q=h[j]
   for y in w:
    m,e,n,d=struct.unpack_from('<QqQq',B,pos);pos+=32;p*= (1-h[j])/dy(n,d);q*=min(F(1),(1-h[j])/dy(m,e))
   assert 0<p<=q<=1;lo,hi=p,q;H=C[j][w];n=N[j];v0=(lo+H)/(n+1);v1=(hi+H)/(n+1);a,b=ticks(v0/hi,24);delta[j][0]+=a;a,b=ticks(v1/lo,24);delta[j][1]+=b;a,b=ticks(hi,24);oldN[j][0]-=b;a,b=ticks(lo,24);oldN[j][1]-=a;Y[j].append((lo,hi,v0,v1));tape.append((j,lo,hi,v0,v1));C[j][w]+=1;N[j]+=1
 assert pos==len(B);chosen=[];rows=[];wire=b'JFD1'+blob(oldcp)+u(K);states=[]
 for j in range(K):
  # Per-phase actual one-bit active flag and whole learned state. Old
  # fallback has no row state. Unit gate specified by codec, no sweep.
  state=frontrow(C[j]);fee=8*(1+len(state));paid=[x/S-fee for x in delta[j]];use=paid[0]>0;chosen.append(use);wire+=bytes((int(use),));states.append(state if use else b'');rows.append(dict(phase=j,fields=N[j],distinct=len(C[j]),old_full_NLL_bits=[x/S for x in oldN[j]],unit_raw_gain_bits=[x/S for x in delta[j]],state_bytes=len(state),incremental_paid=[x/S-fee for x in delta[j]],active=use))
 # Common base code counted once; inactive rows no learned dictionary.
 q=[(j,a,b,c if chosen[j]else a,d if chosen[j]else b)for j,a,b,c,d in tape];z=pickle.dumps(q,protocol=5);Path('phase412_raw_field_tape.private.bin').write_bytes(z);Path('phase412_direct_cp.private.bin').write_bytes(wire);st=b'JFS1'+u(K)+b''.join(blob(x)for x in states);Path('phase412_direct_state.private.bin').write_bytes(st);R=dict(scope='actual fresh TRAIN ordered raw fields, proper full PPM+STOP and unit prior complete same-phase raw donor, full actual incremental state charge, no grammar or semantic output names',frames=len(I),arity=K,fields=len(tape),old_cp_bytes=len(oldcp),direct_cp_bytes=len(wire),state_container_bytes=len(st),phases=rows,selected_active=chosen,field_tape_sha256=hashlib.sha256(z).hexdigest(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase412_raw_field_direct.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
