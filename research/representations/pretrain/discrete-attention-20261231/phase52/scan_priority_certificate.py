"""Post-freeze structural certificate, no heldout file or scoring.
Specification: Lake & Baroni, ICML 2018, SCAN grammar and semantics.
https://proceedings.mlr.press/v80/lake18a.html
The certificates below compare the learned schema and primitive atoms, not
the individual 20,910 commands. See proof in README.
"""
from observed_priority_grammar import read
from pathlib import Path
import hashlib,json
def certify(b):
 m=read(b);V=m.V
 L={tuple(V[t]for t in x):tuple(V[t]for t in y)for x,y in m.L.items()}
 R=[(tuple(V[a[1]]if a[0]==0 else '*'for a in p),tuple(V[a[1]]if a[0]==0 else a[1]for a in t))for p,t in m.R]
 required=[((' *'.strip(),'after','*'),(1,0)),(('*','and','*'),(0,1)),(('*','twice'),(0,0)),(('*','thrice'),(0,0,0))]
 for mod,n in [('around',4),('opposite',2),('',1)]:
  for d in ('left','right'):
   t='I_TURN_'+d.upper()
   required.append((('*',)+((mod,)if mod else ())+ (d,),((t,0)*4 if mod=='around' else (t,)*n+(0,))))
 atoms={(v,):('I_'+v.upper(),)for v in ('jump','look','run','walk')}
 for d in ('left','right'):
  t='I_TURN_'+d.upper()
  for mod,n in [('',1),('opposite',2),('around',4)]:atoms[('turn',)+((mod,)if mod else ())+ (d,)]=(t,)*n
 assert L==atoms and R==required
 # grammar combinatorics only, not any generated test rows
 V_count=4*7+6
 S_count=V_count*3
 C_count=S_count+2*S_count*S_count
 assert C_count==20910
 return dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),atom_count=len(L),ordered_rules=len(R),grammar_V=V_count,grammar_S=S_count,grammar_C=C_count,certificate='structural schema matches; proof uses unique outer operator, atom precedence')
if __name__=='__main__':
 print(json.dumps(certify(Path('scan_priority_train_model.bin').read_bytes()),indent=2))
