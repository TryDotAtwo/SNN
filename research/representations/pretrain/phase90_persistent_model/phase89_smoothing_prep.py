from pathlib import Path
import json,re,struct,subprocess,time,numpy as np
from phase88_frozen_context import read
def run():
 t=time.monotonic();rows=read(Path('phase88_frozen_context_selected.bin').read_bytes());keys=list(rows);m=json.load(open('phase88_pretrain_corpus.json'));names=[]
 for d in m['files']:
  z=re.search(r'pg(\d+)',d['file']);assert z;names.append(z.group(1))
 groups=sorted(set(names));G=len(groups);f=Path('phase89_context_keys.bin')
 f.write_bytes(struct.pack('<I',len(keys))+b''.join(struct.pack('<I',len(c))+c for c in keys))
 cmd=['./phase89_count_contexts',str(f),str(G),'phase89_all_counts.bin','phase89_leaf_counts.bin']
 for d,g in zip(m['files'],names):cmd.extend((str(groups.index(g)),d['file']))
 s=subprocess.check_output(cmd,text=True);print(s,flush=True)
 shape=(G,len(keys),256);A=np.memmap('phase89_all_counts.bin',mode='r',dtype='<u4',shape=shape);L=np.memmap('phase89_leaf_counts.bin',mode='r',dtype='<u4',shape=shape)
 C=A.sum(axis=0);assert int(L.sum())==m['bytes'];gs=[]
 for j,c in enumerate(keys):
  u=np.zeros(256,np.uint64)
  for y,w in rows[c]:u[y]=w
  g=1
  while not np.array_equal(C[j]//g,u):
   g*=2
   if g>C[j].max():raise RuntimeError(('source weights mismatch',j,len(c)))
  gs.append(g)
 out={'scope':'FIT-only exact all context counts and deepest selected row counts by prior book; fixed source-developed context structure/quantization, leave-book-out calibration not fresh evaluation','groups':groups,'rows':len(keys),'bytes':int(L.sum()),'total_matches':int(A.sum()),'quantization_factors':gs,'seconds':time.monotonic()-t,'native':s.strip()}
 Path('phase89_smoothing_prep.json').write_text(json.dumps(out,indent=2));print('all weights reconcile',len(keys),'seconds',out['seconds'])
if __name__=='__main__':run()
