"""Read-only heldout evaluator metadata, no training/refit."""
from pathlib import Path
from scan_protocol import read_pairs,eval_main
from synchronous_macro import unpack
from collections import Counter
import sys,json,subprocess
p=Path(sys.argv[1]);out=Path(sys.argv[2])
subprocess.run(['sha256sum','-c',str(out/'FROZEN.sha256')],check=True)
v,L=unpack((out/'literal.sgm').read_bytes());I={t:i for i,t in enumerate(v)}
D=read_pairs(p);X={x for x,y in D};A=set((tuple(v[i]for i in x)for x in L.lits))
counts=dict(rows=len(D),unique_input=len(X),duplicate_input_rows=len(D)-len(X),train_input_overlap=len(X&A),oov_input_rows=sum(any(t not in I for t in x)for x,y in D),oov_output_rows=sum(any(t not in I for t in y)for x,y in D))
(out/'test_metadata.json').write_text(json.dumps(counts,indent=2));print(counts,flush=True)
eval_main(p,out)
subprocess.run(['sha256sum','-c',str(out/'FROZEN.sha256')],check=True)
